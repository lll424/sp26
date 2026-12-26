#ifndef AUTO_AIM__PURE_M1_DETECTOR_HPP
#define AUTO_AIM__PURE_M1_DETECTOR_HPP

#include <Eigen/Dense>
#include <chrono>
#include <condition_variable>
#include <list>
#include <memory>
#include <mutex>
#include <opencv2/core.hpp>
#include <optional>
#include <string>
#include <thread>
#include <vector>

#include "tasks/auto_aim/armor.hpp"
#include "tasks/auto_aim/tav_pose/sparse_edge_pose.hpp"
#include "tasks/auto_aim/tav_pose/types.hpp"
#include "tasks/auto_aim/tav_pose/yolo_detector.hpp"

namespace auto_aim
{

/// IFL-Net V2-Slim（异步后台线程）+ Pure-M1 64 点稀疏边缘 6DoF 位姿解算器（主线程同步对齐 IMU）。
/// 输出带有直接 6DoF 位姿（has_direct_pose=true）的 auto_aim::Armor，无缝对接现有 Solver / Tracker / Planner。
class PureM1Detector
{
public:
  explicit PureM1Detector(const std::string & config_path, bool debug = false);
  ~PureM1Detector();

  PureM1Detector(const PureM1Detector &) = delete;
  PureM1Detector & operator=(const PureM1Detector &) = delete;

  /// 等待后台检测线程就绪（接口对齐 MultiThreadDetector）
  bool wait_for_slot() const;

  /// 提交一帧原始图像到后台线程做可选去畸变 + IFL-Net 2D 检测（最新帧覆盖，不积压延迟）
  void push(cv::Mat img, std::chrono::steady_clock::time_point t);

  enum class PopStatus
  {
    Ok,
    Timeout,
    Stopped,
  };

  /// 取出最新完成的（去畸变后图像, 2D 检测框列表, 图像时间戳）；stop() 后返回 false
  bool pop_detections(
    cv::Mat & img_out, std::vector<tav_pose::Detection> & dets_out,
    std::chrono::steady_clock::time_point & t_out);

  /// 带超时的取出接口，避免主循环因相机掉线/切模式/SIGINT 永久阻塞
  PopStatus pop_detections_for(
    cv::Mat & img_out, std::vector<tav_pose::Detection> & dets_out,
    std::chrono::steady_clock::time_point & t_out, int timeout_ms);

  /// 清空排队中的旧帧缓存（模式切换重入 AUTO_AIM 时调用）
  void flush();

  /// 在主线程拿到时间戳对齐的 R_gimbal2world 与 Tracker 预测先验后，运行 Pure-M1 6DoF 位姿解算
  std::list<Armor> solve_poses(
    const cv::Mat & img, const std::vector<tav_pose::Detection> & dets,
    const Eigen::Matrix3d & R_gimbal2world,
    std::optional<ArmorName> prior_name = std::nullopt,
    const std::vector<Eigen::Vector4d> * prior_xyza = nullptr);

  /// 同步单帧便捷接口（测试程序或单线程场景用）
  std::list<Armor> detect(
    const cv::Mat & raw_bgr, const Eigen::Matrix3d & R_gimbal2world,
    std::optional<ArmorName> prior_name = std::nullopt,
    const std::vector<Eigen::Vector4d> * prior_xyza = nullptr,
    cv::Mat * undistorted_out = nullptr);

  void stop();

  bool use_undistort() const { return use_undistort_; }

  struct FrameDiag
  {
    int raw_dets = 0;
    int gate_passed = 0;
    int color_enemy = 0;
    int mirror_swaps = 0;
    int phys_rejected = 0;
    int cls_counts[3] = {0, 0, 0};  // 0="1", 1="3", 2="sentry"
    double mean_dist_m = 0.0;
    int last_cls_id = -1;
  };
  FrameDiag last_diag() const { return last_diag_; }

private:
  struct CachedPosePrior
  {
    int cls_id = -1;
    cv::Point2f center{0.0f, 0.0f};
    float box_scale = 0.0f;
    cv::Vec3d rvec{0.0, 0.0, 0.0};
    cv::Vec3d tvec{0.0, 0.0, 0.0};
    int age = 0;
  };

  struct ExternalPosePrior
  {
    ArmorName armor_name = ArmorName::not_armor;
    cv::Point2f projected_center{0.0f, 0.0f};
    tav_pose::PosePrior pose_prior;
  };

  void worker_loop();
  void ensure_undistort_maps(const cv::Size & sz);
  cv::Mat maybe_undistort(const cv::Mat & raw_bgr);

  bool world_armor_to_m1_camera_pose(
    const Eigen::Vector3d & xyz_in_world, double yaw, ArmorName name,
    const Eigen::Matrix3d & R_gimbal2world, cv::Vec3d & rvec_out, cv::Vec3d & tvec_mm_out,
    cv::Point2f & proj_center_out) const;

  Color infer_lightbar_color(
    const cv::Mat & bgr, const cv::Rect2f & box, const std::vector<cv::Point2f> & pts4,
    ArmorType type) const;
  static void map_class_to_armor(
    int cls_id, const std::string & cls_name, bool one_as_big, ArmorName & name_out,
    ArmorType & type_out, ArmorPriority & prio_out);
  std::vector<cv::Point2f> project_armor_corners(
    const Eigen::Vector3d & xyz_cam_m, const Eigen::Matrix3d & R_armor2cam, ArmorType type) const;

  bool debug_ = false;
  bool use_undistort_ = true;
  bool m1_gate_enable_ = true;
  double m1_min_edge_frac_ = 0.28;
  double m1_max_edge_med_px_ = 2.0;
  double m1_min_phot_contrast_ = 4.0;
  bool m1_prior_enable_ = true;
  double m1_prior_rot_penalty_ = 0.35;
  double m1_prior_trans_penalty_ = 0.015;
  bool fast_1d_ = true;
  bool one_as_big_ = true;
  std::string color_mode_ = "auto";
  bool fallback_to_enemy_color_ = true;
  Color enemy_color_ = Color::red;

  tav_pose::CameraIntrinsics K_;
  Eigen::Matrix3d R_camera2gimbal_ = Eigen::Matrix3d::Identity();
  Eigen::Vector3d t_camera2gimbal_ = Eigen::Vector3d::Zero();
  bool has_cam2gimbal_ = false;

  cv::Size cached_map_size_{0, 0};
  cv::Mat map1_, map2_;

  std::unique_ptr<tav_pose::YoloDetector> detector_;
  std::unique_ptr<tav_pose::RoiCornerPrior> corner_prior_;
  std::vector<tav_pose::CharTemplate> templates_;
  std::vector<CachedPosePrior> cached_priors_;
  FrameDiag last_diag_;

  // 后台检测线程（单槽最新帧输入 + 单槽最新结果输出，端到端零积压）
  mutable std::mutex in_mtx_;
  mutable std::condition_variable in_cv_;
  mutable std::condition_variable slot_cv_;
  cv::Mat pending_img_;
  std::chrono::steady_clock::time_point pending_t_{};
  bool has_pending_ = false;
  bool worker_busy_ = false;

  mutable std::mutex out_mtx_;
  mutable std::condition_variable out_cv_;
  cv::Mat out_img_;
  std::vector<tav_pose::Detection> out_dets_;
  std::chrono::steady_clock::time_point out_t_{};
  bool has_output_ = false;

  bool stopped_ = false;
  std::thread worker_;
};

}  // namespace auto_aim

#endif  // AUTO_AIM__PURE_M1_DETECTOR_HPP
