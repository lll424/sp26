#ifndef IO__MINDVISION_HPP
#define IO__MINDVISION_HPP

#include <atomic>
#include <chrono>
#include <opencv2/opencv.hpp>
#include <thread>

#include "CameraApi.h"
#include "io/camera.hpp"
#include "tools/thread_safe_queue.hpp"

namespace io
{
class MindVision : public CameraBase
{
public:
  MindVision(
    double exposure_ms, double gamma, const std::string & vid_pid, double analog_gain = 0.0,
    int frame_speed = 1);
  ~MindVision() override;
  void read(cv::Mat & img, std::chrono::steady_clock::time_point & timestamp) override;
  void stop() override;

private:
  struct CameraData
  {
    cv::Mat img;
    std::chrono::steady_clock::time_point timestamp;
  };

  double exposure_ms_, gamma_, analog_gain_;
  int frame_speed_;
  CameraHandle handle_;
  int height_, width_;
  std::atomic<bool> quit_{false}, ok_{false};
  std::thread capture_thread_;
  std::thread daemon_thread_;
  // PopWhenFull=true：消费慢于相机帧率时丢最旧、始终保留最新帧，消除 15~40ms 旧帧滞后
  tools::ThreadSafeQueue<CameraData, true> queue_;
  int vid_, pid_;

  void open();
  void try_open();
  void close();
  void set_vid_pid(const std::string & vid_pid);
  void reset_usb() const;
};

}  // namespace io

#endif  // IO__MINDVISION_HPP