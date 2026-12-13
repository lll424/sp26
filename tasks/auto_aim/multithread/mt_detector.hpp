#ifndef AUTO_AIM__MT_DETECTOR_HPP
#define AUTO_AIM__MT_DETECTOR_HPP

#include <chrono>
#include <opencv2/opencv.hpp>
#include <openvino/openvino.hpp>
#include <tuple>

#include "tasks/auto_aim/yolos/yolov5.hpp"
#include "tools/logger.hpp"
#include "tools/thread_safe_queue.hpp"

namespace auto_aim
{
namespace multithread
{

class MultiThreadDetector
{
public:
  MultiThreadDetector(const std::string & config_path, bool debug = false);

  void push(cv::Mat img, std::chrono::steady_clock::time_point t);

  std::tuple<std::list<Armor>, std::chrono::steady_clock::time_point> pop();  //暂时不支持yolov8

  std::tuple<cv::Mat, std::list<Armor>, std::chrono::steady_clock::time_point> debug_pop();

private:
  ov::Core core_;
  ov::CompiledModel compiled_model_;
  std::string device_;
  YOLO yolo_;
  bool use_custom_yolo_ = false;

  // 队列容量与"满了丢最旧"策略（2026-12-09 修）：
  // 原容量 16 且 PopWhenFull=false（满了直接丢弃新帧），在 CPU/VM 上推理慢时，
  // 主循环消费的永远是 16 帧前的图 → 画面滞后约半秒；且 aimer 用这个"半秒前"的
  // 时间戳 predict，把瞄准点推到了错误位置，表现为"板子移动后红框不跟/跑偏"。
  // 改为容量 2 + PopWhenFull=true：推理跟不上就丢最旧、永远处理最新帧，
  // 时间戳延迟从半秒降到约 1~2 帧，predict 推的位置才对，红框才能跟上板子。
  tools::ThreadSafeQueue<
    std::tuple<cv::Mat, std::chrono::steady_clock::time_point, ov::InferRequest>, true>
    queue_{2, [] { tools::logger()->debug("[MultiThreadDetector] queue is full!"); }};

  // 非 OpenVINO 检测前端（如 pure_m1）使用的最新帧缓冲队列（同样满则丢最旧）
  tools::ThreadSafeQueue<std::tuple<cv::Mat, std::chrono::steady_clock::time_point>, true>
    raw_queue_{2, [] { tools::logger()->debug("[MultiThreadDetector] raw_queue is full!"); }};
};

}  // namespace multithread

}  // namespace auto_aim

#endif  // AUTO_AIM__MT_DETECTOR_HPP