#include "mt_detector.hpp"

#include <yaml-cpp/yaml.h>

#include <algorithm>
#include <optional>
#include <utility>

namespace auto_aim
{
namespace multithread
{

MultiThreadDetector::MultiThreadDetector(const std::string & config_path, bool debug)
: yolo_(config_path, debug, /*init_model=*/false)
{
  auto yaml = YAML::LoadFile(config_path);
  auto yolo_name = yaml["yolo_name"].as<std::string>();
  auto model_path = yaml[yolo_name + "_model_path"].as<std::string>();
  device_ = yaml["device"].as<std::string>();

  auto model = core_.read_model(model_path);
  ov::preprocess::PrePostProcessor ppp(model);
  auto & input = ppp.input();

  input.tensor()
    .set_element_type(ov::element::u8)
    .set_shape({1, 640, 640, 3})
    .set_layout("NHWC")
    .set_color_format(ov::preprocess::ColorFormat::BGR);

  input.model().set_layout("NCHW");

  input.preprocess()
    .convert_element_type(ov::element::f32)
    .convert_color(ov::preprocess::ColorFormat::RGB)
    .scale(255.0);

  model = ppp.build();
  // GPU / MULTI / AUTO 启用内核编译缓存，避免每次重启程序重复花 ~8s 编译 OpenCL 内核
  if (
    device_.find("GPU") != std::string::npos || device_.find("AUTO") != std::string::npos ||
    device_.find("MULTI") != std::string::npos) {
    core_.set_property(ov::cache_dir("build/ov_cache"));
  }
  // 异步多请求流水线应使用 THROUGHPUT（多流并行）：
  // 实测本机 6 核 CPU 上 THROUGHPUT 双流比 LATENCY 单流吞吐高 +17% 且多请求队列延迟更低
  compiled_model_ = core_.compile_model(
    model, device_, ov::hint::performance_mode(ov::hint::PerformanceMode::THROUGHPUT));

  free_requests_.reserve(kPoolSize);
  for (size_t i = 0; i < kPoolSize; ++i) {
    free_requests_.push_back(compiled_model_.create_infer_request());
  }

  tools::logger()->info(
    "[MultiThreadDetector] initialized ! (pool={}, max_queue={}, device={})", kPoolSize, kMaxQueue,
    device_);
}

MultiThreadDetector::~MultiThreadDetector()
{
  stop();
  std::deque<QueueItem> remaining;
  {
    std::lock_guard<std::mutex> lk(mtx_);
    remaining.swap(queue_);
  }
  for (auto & item : remaining) {
    std::get<2>(item).wait();
  }
}

bool MultiThreadDetector::wait_for_slot() const
{
  std::unique_lock<std::mutex> lk(mtx_);
  free_cv_.wait(lk, [this] { return stopped_ || !free_requests_.empty(); });
  return !stopped_;
}

void MultiThreadDetector::stop()
{
  {
    std::lock_guard<std::mutex> lk(mtx_);
    stopped_ = true;
  }
  free_cv_.notify_all();
  pop_cv_.notify_all();
}

void MultiThreadDetector::flush()
{
  std::deque<QueueItem> drained;
  {
    std::lock_guard<std::mutex> lk(mtx_);
    drained.swap(queue_);
  }
  for (auto & item : drained) {
    std::get<2>(item).wait();
  }
  if (!drained.empty()) {
    {
      std::lock_guard<std::mutex> lk(mtx_);
      for (auto & item : drained) {
        free_requests_.push_back(std::move(std::get<2>(item)));
      }
    }
    free_cv_.notify_all();
  }
}

void MultiThreadDetector::push(cv::Mat img, std::chrono::steady_clock::time_point t)
{
  if (img.empty() || img.type() != CV_8UC3) return;

  ov::InferRequest infer_request;
  {
    std::unique_lock<std::mutex> lk(mtx_);
    free_cv_.wait(lk, [this] { return stopped_ || !free_requests_.empty(); });
    if (stopped_) return;
    infer_request = std::move(free_requests_.back());
    free_requests_.pop_back();
  }

  try {
    const double scale = std::min(640.0 / img.rows, 640.0 / img.cols);
    const int h = std::clamp(static_cast<int>(img.rows * scale), 1, 640);
    const int w = std::clamp(static_cast<int>(img.cols * scale), 1, 640);

    // 直接将缩放后的图像写入 OpenVINO 自己持有的 input_tensor 缓冲区：
    // 彻底修复原先包装局部 cv::Mat 裸指针在 start_async() 后立即析构导致的 Use-After-Free
    ov::Tensor input_tensor = infer_request.get_input_tensor();
    cv::Mat input(640, 640, CV_8UC3, input_tensor.data<uint8_t>());
    cv::resize(img, input(cv::Rect(0, 0, w, h)), {w, h});
    if (h < 640) input(cv::Rect(0, h, 640, 640 - h)).setTo(0);
    if (w < 640) input(cv::Rect(w, 0, 640 - w, h)).setTo(0);

    infer_request.start_async();
  } catch (const std::exception & e) {
    tools::logger()->warn("[MultiThreadDetector] push exception: {}", e.what());
    {
      std::lock_guard<std::mutex> lk(mtx_);
      free_requests_.push_back(std::move(infer_request));
    }
    free_cv_.notify_one();
    return;
  }

  std::optional<ov::InferRequest> evicted_req;
  {
    std::lock_guard<std::mutex> lk(mtx_);
    if (stopped_) {
      evicted_req = std::move(infer_request);
    } else {
      queue_.emplace_back(std::move(img), t, std::move(infer_request));
      if (queue_.size() > kMaxQueue) {
        // 消费较慢（如开启 imshow 调试窗）时主动丢弃最旧帧，锁外等完后安全回收，消除旧帧滞后
        auto evicted = std::move(queue_.front());
        queue_.pop_front();
        evicted_req = std::move(std::get<2>(evicted));
      }
    }
  }
  pop_cv_.notify_one();

  if (evicted_req) {
    evicted_req->wait();
    {
      std::lock_guard<std::mutex> lk(mtx_);
      free_requests_.push_back(std::move(*evicted_req));
    }
    free_cv_.notify_one();
  }
}

std::tuple<std::list<Armor>, std::chrono::steady_clock::time_point> MultiThreadDetector::pop()
{
  auto [img, armors, t] = debug_pop();
  return {std::move(armors), t};
}

std::tuple<cv::Mat, std::list<Armor>, std::chrono::steady_clock::time_point>
MultiThreadDetector::debug_pop()
{
  QueueItem item;
  std::vector<ov::InferRequest> skipped_reqs;
  {
    std::unique_lock<std::mutex> lk(mtx_);
    pop_cv_.wait(lk, [this] { return !queue_.empty() || stopped_; });
    if (queue_.empty()) {
      return {cv::Mat(), {}, std::chrono::steady_clock::time_point{}};
    }
    // 若更新的帧已推理完成，直接跳过积压的旧帧，保证 EKF 始终吃到最新观测
    while (queue_.size() > 1 &&
           std::get<2>(queue_.back()).wait_for(std::chrono::milliseconds(0))) {
      skipped_reqs.push_back(std::move(std::get<2>(queue_.front())));
      queue_.pop_front();
    }
    item = std::move(queue_.front());
    queue_.pop_front();
  }

  if (!skipped_reqs.empty()) {
    for (auto & req : skipped_reqs) req.wait();
    {
      std::lock_guard<std::mutex> lk(mtx_);
      for (auto & req : skipped_reqs) free_requests_.push_back(std::move(req));
    }
    free_cv_.notify_all();
  }

  auto & [img, t, infer_request] = item;
  std::list<Armor> armors;
  try {
    infer_request.wait();
    auto output_tensor = infer_request.get_output_tensor();
    auto output_shape = output_tensor.get_shape();
    cv::Mat output(output_shape[1], output_shape[2], CV_32F, output_tensor.data());
    const double scale = std::min(640.0 / img.rows, 640.0 / img.cols);
    armors = yolo_.postprocess(scale, output, img, 0);  // 暂不支持 ROI
  } catch (const std::exception & e) {
    tools::logger()->warn("[MultiThreadDetector] pop exception: {}", e.what());
  }

  // 归还 InferRequest 供下一帧复用
  {
    std::lock_guard<std::mutex> lk(mtx_);
    free_requests_.push_back(std::move(infer_request));
  }
  free_cv_.notify_one();

  return {std::move(img), std::move(armors), t};
}

int MultiThreadDetector::debug_pop_for(
  int timeout_ms, cv::Mat & img_out, std::list<Armor> & armors_out,
  std::chrono::steady_clock::time_point & t_out)
{
  QueueItem item;
  std::vector<ov::InferRequest> skipped_reqs;
  {
    std::unique_lock<std::mutex> lk(mtx_);
    if (!pop_cv_.wait_for(
          lk, std::chrono::milliseconds(timeout_ms),
          [this] { return !queue_.empty() || stopped_; })) {
      return 0;
    }
    if (queue_.empty()) return -1;
    while (queue_.size() > 1 &&
           std::get<2>(queue_.back()).wait_for(std::chrono::milliseconds(0))) {
      skipped_reqs.push_back(std::move(std::get<2>(queue_.front())));
      queue_.pop_front();
    }
    item = std::move(queue_.front());
    queue_.pop_front();
  }

  if (!skipped_reqs.empty()) {
    for (auto & req : skipped_reqs) req.wait();
    {
      std::lock_guard<std::mutex> lk(mtx_);
      for (auto & req : skipped_reqs) free_requests_.push_back(std::move(req));
    }
    free_cv_.notify_all();
  }

  auto & [img, t, infer_request] = item;
  std::list<Armor> armors;
  try {
    infer_request.wait();
    auto output_tensor = infer_request.get_output_tensor();
    auto output_shape = output_tensor.get_shape();
    cv::Mat output(output_shape[1], output_shape[2], CV_32F, output_tensor.data());
    const double scale = std::min(640.0 / img.rows, 640.0 / img.cols);
    armors = yolo_.postprocess(scale, output, img, 0);
  } catch (const std::exception & e) {
    tools::logger()->warn("[MultiThreadDetector] pop exception: {}", e.what());
  }

  {
    std::lock_guard<std::mutex> lk(mtx_);
    free_requests_.push_back(std::move(infer_request));
  }
  free_cv_.notify_one();

  img_out = std::move(img);
  armors_out = std::move(armors);
  t_out = t;
  return 1;
}

}  // namespace multithread

}  // namespace auto_aim
