#include "mindvision.hpp"

#include <libusb-1.0/libusb.h>

#include <algorithm>
#include <cmath>
#include <stdexcept>

#include "tools/logger.hpp"

using namespace std::chrono_literals;

namespace io
{
MindVision::MindVision(
  double exposure_ms, double gamma, const std::string & vid_pid, double analog_gain,
  int frame_speed)
: exposure_ms_(exposure_ms),
  gamma_(gamma),
  analog_gain_(analog_gain),
  frame_speed_(frame_speed),
  handle_(-1),
  quit_(false),
  ok_(false),
  queue_(1),
  vid_(-1),
  pid_(-1)
{
  set_vid_pid(vid_pid);
  if (libusb_init(NULL)) tools::logger()->warn("Unable to init libusb!");

  try_open();

  // 守护线程
  daemon_thread_ = std::thread{[this] {
    while (!quit_.load(std::memory_order_acquire)) {
      std::this_thread::sleep_for(100ms);
      if (quit_.load(std::memory_order_acquire)) break;

      if (ok_.load(std::memory_order_acquire)) continue;

      if (capture_thread_.joinable()) capture_thread_.join();

      close();
      if (quit_.load(std::memory_order_acquire)) break;
      reset_usb();
      // 给 Linux USB 重枚举预留 ~500ms（可被 quit_ 及时打断），避免刚 reset 就 try_open 失败陷入反复重置死循环
      for (int i = 0; i < 10 && !quit_.load(std::memory_order_acquire); ++i) {
        std::this_thread::sleep_for(50ms);
      }
      if (quit_.load(std::memory_order_acquire)) break;
      try_open();
    }
  }};
}

void MindVision::stop()
{
  quit_.store(true, std::memory_order_release);
  queue_.close();
}

MindVision::~MindVision()
{
  stop();
  if (daemon_thread_.joinable()) daemon_thread_.join();
  if (capture_thread_.joinable()) capture_thread_.join();
  close();
  tools::logger()->info("Mindvision destructed.");
}

void MindVision::read(cv::Mat & img, std::chrono::steady_clock::time_point & timestamp)
{
  CameraData data;
  queue_.pop(data);

  img = data.img;
  timestamp = data.timestamp;
}

void MindVision::open()
{
  int camera_num = 1;
  tSdkCameraDevInfo camera_info_list;
  tSdkCameraCapbility camera_capbility;
  CameraSdkInit(1);
  CameraEnumerateDevice(&camera_info_list, &camera_num);

  if (camera_num == 0) throw std::runtime_error("Not found camera!");

  if (CameraInit(&camera_info_list, -1, -1, &handle_) != CAMERA_STATUS_SUCCESS)
    throw std::runtime_error("Failed to init camera!");

  CameraGetCapability(handle_, &camera_capbility);
  width_ = camera_capbility.sResolutionRange.iWidthMax;
  height_ = camera_capbility.sResolutionRange.iHeightMax;

  CameraSetAeState(handle_, FALSE);                        // 关闭自动曝光
  CameraSetExposureTime(handle_, exposure_ms_ * 1e3);      // 设置曝光
  if (analog_gain_ > 0.0 && camera_capbility.sExposeDesc.fAnalogGainStep > 1e-6f) {
    const int raw_gain = static_cast<int>(
      std::lround(analog_gain_ / static_cast<double>(camera_capbility.sExposeDesc.fAnalogGainStep)));
    const int clamped_gain = std::clamp(
      raw_gain, static_cast<int>(camera_capbility.sExposeDesc.uiAnalogGainMin),
      static_cast<int>(camera_capbility.sExposeDesc.uiAnalogGainMax));
    CameraSetAnalogGain(handle_, clamped_gain);
  }
  CameraSetGamma(handle_, gamma_ * 1e2);                   // 设置伽马
  CameraSetIspOutFormat(handle_, CAMERA_MEDIA_TYPE_BGR8);  // 设置输出格式为BGR
  CameraSetTriggerMode(handle_, 0);                        // 设置为连续采集模式
  const int max_speed_idx = std::max(0, camera_capbility.iFrameSpeedDesc - 1);
  const int speed_idx = std::clamp(frame_speed_, 0, max_speed_idx);
  CameraSetFrameSpeed(handle_, speed_idx);                 // 设置帧率读出模式（越高读出越快）

  CameraPlay(handle_);

  // 在启动取图线程前置 ok_=true，避免守护线程先醒来看到 ok_=false 直接 join() 导致启动死锁
  ok_.store(true, std::memory_order_release);

  // 取图线程
  capture_thread_ = std::thread{[this] {
    tSdkFrameHead head;
    BYTE * raw;
    int timeout_streak = 0;

    while (!quit_.load(std::memory_order_acquire)) {
      auto status = CameraGetImageBuffer(handle_, &head, &raw, 100);
      auto timestamp = std::chrono::steady_clock::now();

      if (status == CAMERA_STATUS_TIME_OUT) {
        if (++timeout_streak < 5) continue;
        tools::logger()->warn("Camera timed out repeatedly, resetting!");
        ok_.store(false, std::memory_order_release);
        break;
      }
      if (status != CAMERA_STATUS_SUCCESS) {
        tools::logger()->warn("Camera dropped!");
        ok_.store(false, std::memory_order_release);
        break;
      }
      timeout_streak = 0;

      auto img = cv::Mat(height_, width_, CV_8UC3);
      CameraImageProcess(handle_, raw, img.data, &head);
      CameraReleaseImageBuffer(handle_, raw);

      queue_.push(CameraData{std::move(img), timestamp});
    }
  }};

  INT actual_gain_raw = 0;
  CameraGetAnalogGain(handle_, &actual_gain_raw);
  const double actual_gain_x =
    actual_gain_raw * static_cast<double>(camera_capbility.sExposeDesc.fAnalogGainStep);
  tools::logger()->info(
    "Mindvision opened. (exp={:.2f}ms, gain={:.2f}x, frame_speed={}/{})", exposure_ms_,
    actual_gain_x, speed_idx, max_speed_idx);
}

void MindVision::try_open()
{
  try {
    open();
  } catch (const std::exception & e) {
    tools::logger()->warn("{}", e.what());
  }
}

void MindVision::close()
{
  if (handle_ == -1) return;
  CameraUnInit(handle_);
  handle_ = -1;
}

void MindVision::set_vid_pid(const std::string & vid_pid)
{
  auto index = vid_pid.find(':');
  if (index == std::string::npos) {
    tools::logger()->warn("Invalid vid_pid: \"{}\"", vid_pid);
    return;
  }

  auto vid_str = vid_pid.substr(0, index);
  auto pid_str = vid_pid.substr(index + 1);

  try {
    vid_ = std::stoi(vid_str, 0, 16);
    pid_ = std::stoi(pid_str, 0, 16);
  } catch (const std::exception &) {
    tools::logger()->warn("Invalid vid_pid: \"{}\"", vid_pid);
  }
}

void MindVision::reset_usb() const
{
  if (vid_ == -1 || pid_ == -1) return;

  // https://github.com/ralight/usb-reset/blob/master/usb-reset.c
  auto handle = libusb_open_device_with_vid_pid(NULL, vid_, pid_);
  if (!handle) {
    tools::logger()->warn("Unable to open usb!");
    return;
  }

  if (libusb_reset_device(handle))
    tools::logger()->warn("Unable to reset usb!");
  else
    tools::logger()->info("Reset usb successfully :)");

  libusb_close(handle);
}

}  // namespace io
