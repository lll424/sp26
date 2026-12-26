#ifndef AUTO_AIM__MT_DETECTOR_HPP
#define AUTO_AIM__MT_DETECTOR_HPP

#include <chrono>
#include <condition_variable>
#include <deque>
#include <list>
#include <mutex>
#include <opencv2/opencv.hpp>
#include <openvino/openvino.hpp>
#include <tuple>
#include <vector>

#include "tasks/auto_aim/yolo.hpp"
#include "tools/logger.hpp"

namespace auto_aim
{
namespace multithread
{

class MultiThreadDetector
{
public:
  MultiThreadDetector(const std::string & config_path, bool debug = false);
  ~MultiThreadDetector();

  // 在读相机前等待空闲推理槽位；在消费较慢时仍有 1 槽用于覆盖旧帧，既防无谓空跑又防旧帧积压
  bool wait_for_slot() const;

  void push(cv::Mat img, std::chrono::steady_clock::time_point t);

  std::tuple<std::list<Armor>, std::chrono::steady_clock::time_point> pop();  //暂时不支持yolov8

  std::tuple<cv::Mat, std::list<Armor>, std::chrono::steady_clock::time_point> debug_pop();

  /// 带超时的取出接口：1=成功，0=超时，-1=已停止
  int debug_pop_for(
    int timeout_ms, cv::Mat & img_out, std::list<Armor> & armors_out,
    std::chrono::steady_clock::time_point & t_out);

  /// 清空排队中的旧推理帧（模式切换重入 AUTO_AIM 时调用）
  void flush();

  void stop();

private:
  using QueueItem = std::tuple<cv::Mat, std::chrono::steady_clock::time_point, ov::InferRequest>;
  // 池大小 3 / 队列上限 2：
  //   - 无头高速模式（mt_standard）：主循环持 1 槽做推理等待与后处理，队列最多 2 槽，
  //     零丢帧吃满 THROUGHPUT 双流并行（125+ FPS）；
  //   - 调试窗口模式（mt_auto_aim_debug）：主循环在 imshow 期间归还槽位，采集线程恒有 1 空闲槽
  //     持续覆盖淘汰队列中最旧帧，且 debug_pop 优先取最新已完成帧，把端到端帧龄压回 ~12~18ms；
  //   - 所有 InferRequest 均写入 OpenVINO 自有 input_tensor 并在锁外 wait() 后复用，零 UAF。
  static constexpr size_t kPoolSize = 3;
  static constexpr size_t kMaxQueue = 2;

  ov::Core core_;
  ov::CompiledModel compiled_model_;
  std::string device_;
  YOLO yolo_;

  mutable std::mutex mtx_;
  mutable std::condition_variable pop_cv_;
  mutable std::condition_variable free_cv_;
  std::vector<ov::InferRequest> free_requests_;
  std::deque<QueueItem> queue_;
  bool stopped_ = false;
};

}  // namespace multithread

}  // namespace auto_aim

#endif  // AUTO_AIM__MT_DETECTOR_HPP
