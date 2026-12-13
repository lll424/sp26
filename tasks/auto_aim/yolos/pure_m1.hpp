#ifndef AUTO_AIM__PURE_M1_HPP
#define AUTO_AIM__PURE_M1_HPP

#include <Eigen/Dense>
#include <list>
#include <memory>
#include <opencv2/opencv.hpp>
#include <string>
#include <vector>

#include "tasks/auto_aim/armor.hpp"
#include "tasks/auto_aim/pure_m1/sparse_edge_pose.hpp"
#include "tasks/auto_aim/pure_m1/types.hpp"
#include "tasks/auto_aim/pure_m1/yolo_detector.hpp"
#include "tasks/auto_aim/yolo.hpp"

namespace auto_aim
{

/// 无灯条数字检测 + Pure-M1 64点稀疏边缘 6DoF 位姿前端（IFL-Net V2-Slim / YOLOv8n）
/// 实现 YOLOBase 接口，可直接通过配置 yolo_name: "pure_m1" 接入 sp26 整条自瞄链路。
class PureM1 : public YOLOBase
{
public:
  PureM1(const std::string & config_path, bool debug);

  std::list<Armor> detect(const cv::Mat & img, int frame_count) override;

  std::list<Armor> postprocess(
    double scale, cv::Mat & output, const cv::Mat & bgr_img, int frame_count) override;

private:
  bool debug_ = false;
  bool use_undistort_ = true;
  bool m1_gate_enable_ = true;
  double m1_min_edge_frac_ = 0.22;
  double m1_max_edge_med_px_ = 2.50;
  bool use_tracking_ = false;
  int redetect_every_ = 15;
  bool one_as_big_ = true;
  std::string color_mode_ = "force_enemy";
  bool fallback_to_enemy_color_ = true;
  Color enemy_color_ = Color::red;

  tav_pose::CameraIntrinsics K_base_;

  cv::Size cached_map_size_{0, 0};
  cv::Mat map1_, map2_;

  std::unique_ptr<tav_pose::YoloDetector> detector_;
  std::vector<tav_pose::CharTemplate> templates_;

  bool has_prev_track_ = false;
  int prev_cls_id_ = -1;
  cv::Vec3d prev_rvec_{0.0, 0.0, 0.0};
  cv::Vec3d prev_tvec_{0.0, 0.0, 0.0};
  int frames_since_redetect_ = 0;

  void ensure_undistort_maps(const cv::Size & sz);
  Color infer_color(const cv::Mat & bgr, const cv::Rect2f & box) const;
  Armor build_armor(
    int cls_id, const std::string & cls_name, float conf, const cv::Rect2f & box,
    const tav_pose::PoseResult & m1, const cv::Mat & bgr) const;
};

}  // namespace auto_aim

#endif  // AUTO_AIM__PURE_M1_HPP
