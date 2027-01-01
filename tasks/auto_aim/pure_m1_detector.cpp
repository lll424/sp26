#include "tasks/auto_aim/pure_m1_detector.hpp"

#include <yaml-cpp/yaml.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <filesystem>
#include <opencv2/calib3d.hpp>
#include <opencv2/core/eigen.hpp>
#include <opencv2/core/utility.hpp>
#include <opencv2/imgproc.hpp>
#include <stdexcept>

#include "tools/logger.hpp"

namespace auto_aim
{
namespace fs = std::filesystem;

namespace
{
constexpr double kLightbarLenM = 56e-3;
constexpr double kBigArmorWidthM = 230e-3;
constexpr double kSmallArmorWidthM = 135e-3;
constexpr double kRad2Deg = 180.0 / 3.14159265358979323846;

template <typename T>
T read_yaml_or(const YAML::Node & node, const char * key, const T & fallback)
{
  if (node[key] && !node[key].IsNull()) {
    return node[key].as<T>();
  }
  return fallback;
}

Eigen::Matrix3d make_R_armor_to_m1()
{
  Eigen::Matrix3d R;
  R << 0.0, -1.0, 0.0, 0.0, 0.0, -1.0, 1.0, 0.0, 0.0;
  return R;
}

bool has_distortion(const tav_pose::CameraIntrinsics & K)
{
  return (K.k1 != 0.0 || K.k2 != 0.0 || K.p1 != 0.0 || K.p2 != 0.0 || K.k3 != 0.0);
}

std::vector<cv::Point2f> make_fallback_box_corners(const cv::Rect2f & b, int cols, int rows)
{
  const float x0 = std::clamp(b.x, 0.0f, static_cast<float>(cols - 1));
  const float y0 = std::clamp(b.y, 0.0f, static_cast<float>(rows - 1));
  const float x1 = std::clamp(b.x + b.width, x0 + 1.0f, static_cast<float>(cols));
  const float y1 = std::clamp(b.y + b.height, y0 + 1.0f, static_cast<float>(rows));
  return {cv::Point2f(x0, y0), cv::Point2f(x1, y0), cv::Point2f(x1, y1), cv::Point2f(x0, y1)};
}

std::string map_sp_device_to_ov(const std::string & sp_dev)
{
  std::string up = sp_dev;
  std::transform(up.begin(), up.end(), up.begin(), [](unsigned char c) { return std::toupper(c); });
  if (up.find("CPU") != std::string::npos && up.find("GPU") == std::string::npos) return "cpu";
  if (up.find("GPU") != std::string::npos && up.find("CPU") == std::string::npos) return "gpu";
  if (up.find("GPU") != std::string::npos && up.find("CPU") != std::string::npos) return "auto_gpu_cpu";
  return "auto";
}

}  // namespace

PureM1Detector::PureM1Detector(const std::string & config_path, bool debug) : debug_(debug)
{
  const YAML::Node yaml = YAML::LoadFile(config_path);

  const std::string enemy_str = read_yaml_or<std::string>(yaml, "enemy_color", "red");
  enemy_color_ = (enemy_str == "blue") ? Color::blue : Color::red;

  const std::string model_path =
    read_yaml_or<std::string>(yaml, "ifl_model_path", "assets/ifl_net_v2_digit_only_448x336.onnx");
  const std::string corner_path =
    read_yaml_or<std::string>(yaml, "ifl_corner_model_path", "assets/roi_corner_v2_64x64.onnx");
  const std::string tpl_path =
    read_yaml_or<std::string>(yaml, "ifl_templates_path", "assets/templates.csv");

  const int det_w = read_yaml_or<int>(yaml, "ifl_det_w", 448);
  const int det_h = read_yaml_or<int>(yaml, "ifl_det_h", 336);
  const float conf = read_yaml_or<float>(yaml, "ifl_conf", 0.45f);
  const float nms = read_yaml_or<float>(yaml, "ifl_nms", 0.45f);
  const bool use_gray = read_yaml_or<bool>(yaml, "ifl_use_gray", false);
  const bool use_joint_edge = read_yaml_or<bool>(yaml, "ifl_use_joint_edge", true);

  // 未显式指定 ifl_ov_device 时，自动跟随顶层 device（CPU / GPU），避免虚拟机与工控机切两处
  const std::string sp_dev = read_yaml_or<std::string>(yaml, "device", "CPU");
  const std::string ov_str =
    read_yaml_or<std::string>(yaml, "ifl_ov_device", map_sp_device_to_ov(sp_dev));
  const std::string gpu_str =
    read_yaml_or<std::string>(yaml, "ifl_gpu_mode", (ov_str == "cpu") ? "off" : "auto");
  const int ov_threads = read_yaml_or<int>(yaml, "ifl_ov_threads", 0);

  tav_pose::InferAccelConfig accel;
  accel.gpu_mode = tav_pose::parse_gpu_mode(gpu_str);
  accel.ov_mode = tav_pose::parse_ov_device_mode(ov_str);
  accel.ov_cpu_threads = ov_threads;

  use_undistort_ = read_yaml_or<bool>(yaml, "ifl_use_undistort", true);
  m1_gate_enable_ = read_yaml_or<bool>(yaml, "m1_gate_enable", true);
  m1_min_edge_frac_ = read_yaml_or<double>(yaml, "m1_min_edge_frac", 0.28);
  m1_max_edge_med_px_ = read_yaml_or<double>(yaml, "m1_max_edge_med_px", 2.0);
  m1_min_phot_contrast_ = read_yaml_or<double>(yaml, "m1_min_phot_contrast", 4.0);
  m1_prior_enable_ = read_yaml_or<bool>(yaml, "m1_prior_enable", true);
  m1_prior_rot_penalty_ = read_yaml_or<double>(yaml, "m1_prior_rot_penalty", 0.35);
  m1_prior_trans_penalty_ = read_yaml_or<double>(yaml, "m1_prior_trans_penalty", 0.015);
  fast_1d_ = read_yaml_or<bool>(yaml, "m1_fast_1d", true);
  one_as_big_ = read_yaml_or<bool>(yaml, "ifl_one_as_big", true);
  color_mode_ = read_yaml_or<std::string>(yaml, "ifl_color_mode", "auto");
  fallback_to_enemy_color_ = read_yaml_or<bool>(yaml, "ifl_fallback_to_enemy_color", true);

  templates_ = tav_pose::load_templates_csv(tpl_path);
  std::vector<std::string> cls_names;
  cls_names.reserve(templates_.size());
  for (const auto & t : templates_) cls_names.push_back(t.name);
  if (cls_names.empty()) cls_names = {"1", "3", "sentary"};

  const tav_pose::DetInputMode input_mode =
    use_joint_edge ? tav_pose::DetInputMode::JointEdge
                   : (use_gray ? tav_pose::DetInputMode::Gray3 : tav_pose::DetInputMode::Bgr);
  detector_ = std::make_unique<tav_pose::YoloDetector>(
    model_path, cls_names, det_w, det_h, conf, nms, input_mode, accel);

  if (!corner_path.empty()) {
    std::error_code ec;
    if (fs::exists(corner_path, ec)) {
      // 异构流水线分工：主检测网 ifl_net(448x336) 放核显 GPU 后台推理，
      // 极轻 64x64 角点网(122KB, CPU仅0.15ms)默认留在 CPU 主线程，与核显 100% 并发且零 GPU 排队开销。
      const std::string corner_ov_str =
        read_yaml_or<std::string>(yaml, "ifl_corner_ov_device", "cpu");
      tav_pose::InferAccelConfig corner_accel = accel;
      corner_accel.ov_mode = tav_pose::parse_ov_device_mode(corner_ov_str);
      corner_accel.gpu_mode =
        (corner_ov_str == "cpu") ? tav_pose::GpuMode::Off : accel.gpu_mode;
      corner_prior_ = std::make_unique<tav_pose::RoiCornerPrior>(corner_path, corner_accel);
    }
  }

  if (yaml["camera_matrix"] && yaml["camera_matrix"].size() == 9) {
    const auto cv_vec = yaml["camera_matrix"].as<std::vector<double>>();
    K_.fx = cv_vec[0];
    K_.cx = cv_vec[2];
    K_.fy = cv_vec[4];
    K_.cy = cv_vec[5];
  }
  K_.k1 = K_.k2 = K_.p1 = K_.p2 = K_.k3 = 0.0;
  if (yaml["distort_coeffs"] && yaml["distort_coeffs"].size() >= 4) {
    const auto dv = yaml["distort_coeffs"].as<std::vector<double>>();
    K_.k1 = dv.size() > 0 ? dv[0] : 0.0;
    K_.k2 = dv.size() > 1 ? dv[1] : 0.0;
    K_.p1 = dv.size() > 2 ? dv[2] : 0.0;
    K_.p2 = dv.size() > 3 ? dv[3] : 0.0;
    K_.k3 = dv.size() > 4 ? dv[4] : 0.0;
  }
  if (yaml["R_camera2gimbal"] && yaml["R_camera2gimbal"].size() == 9) {
    const auto rv = yaml["R_camera2gimbal"].as<std::vector<double>>();
    R_camera2gimbal_ = Eigen::Matrix<double, 3, 3, Eigen::RowMajor>(rv.data());
    has_cam2gimbal_ = true;
  }
  if (yaml["t_camera2gimbal"] && yaml["t_camera2gimbal"].size() == 3) {
    const auto tv = yaml["t_camera2gimbal"].as<std::vector<double>>();
    t_camera2gimbal_ = Eigen::Vector3d(tv[0], tv[1], tv[2]);
  }

  const std::string det_be = detector_ ? detector_->backend_status().summary : "none";
  const std::string c_be =
    (corner_prior_ && !corner_prior_->empty()) ? corner_prior_->backend_status().summary : "none";
  tools::logger()->info(
    "[PureM1Detector] initialized ! (model={}, det={}, corner={}, classes={}, undistort={})",
    model_path, det_be, c_be, templates_.size(), use_undistort_);

  worker_ = std::thread(&PureM1Detector::worker_loop, this);
}

PureM1Detector::~PureM1Detector()
{
  stop();
  if (worker_.joinable()) worker_.join();
}

void PureM1Detector::stop()
{
  {
    std::lock_guard<std::mutex> lk1(in_mtx_);
    std::lock_guard<std::mutex> lk2(out_mtx_);
    stopped_ = true;
  }
  in_cv_.notify_all();
  slot_cv_.notify_all();
  out_cv_.notify_all();
}

bool PureM1Detector::wait_for_slot() const
{
  std::unique_lock<std::mutex> lk(in_mtx_);
  slot_cv_.wait(lk, [this] { return stopped_ || (!has_pending_ && !worker_busy_); });
  return !stopped_;
}

void PureM1Detector::flush()
{
  {
    std::lock_guard<std::mutex> lk1(in_mtx_);
    pending_img_.release();
    has_pending_ = false;
  }
  {
    std::lock_guard<std::mutex> lk2(out_mtx_);
    out_img_.release();
    out_dets_.clear();
    has_output_ = false;
  }
  slot_cv_.notify_all();
}

void PureM1Detector::push(cv::Mat img, std::chrono::steady_clock::time_point t)
{
  if (img.empty()) return;
  {
    std::lock_guard<std::mutex> lk(in_mtx_);
    if (stopped_) return;
    pending_img_ = std::move(img);
    pending_t_ = t;
    has_pending_ = true;
  }
  in_cv_.notify_one();
}

bool PureM1Detector::pop_detections(
  cv::Mat & img_out, std::vector<tav_pose::Detection> & dets_out,
  std::chrono::steady_clock::time_point & t_out)
{
  std::unique_lock<std::mutex> lk(out_mtx_);
  out_cv_.wait(lk, [this] { return has_output_ || stopped_; });
  if (!has_output_) return false;
  img_out = std::move(out_img_);
  dets_out = std::move(out_dets_);
  t_out = out_t_;
  has_output_ = false;
  return true;
}

PureM1Detector::PopStatus PureM1Detector::pop_detections_for(
  cv::Mat & img_out, std::vector<tav_pose::Detection> & dets_out,
  std::chrono::steady_clock::time_point & t_out, int timeout_ms)
{
  std::unique_lock<std::mutex> lk(out_mtx_);
  if (!out_cv_.wait_for(
        lk, std::chrono::milliseconds(timeout_ms), [this] { return has_output_ || stopped_; })) {
    return PopStatus::Timeout;
  }
  if (!has_output_) return PopStatus::Stopped;
  img_out = std::move(out_img_);
  dets_out = std::move(out_dets_);
  t_out = out_t_;
  has_output_ = false;
  return PopStatus::Ok;
}

void PureM1Detector::ensure_undistort_maps(const cv::Size & sz)
{
  if (cached_map_size_ == sz) return;
  const cv::Mat K_mat =
    (cv::Mat_<double>(3, 3) << K_.fx, 0.0, K_.cx, 0.0, K_.fy, K_.cy, 0.0, 0.0, 1.0);
  const cv::Mat dist = (cv::Mat_<double>(1, 5) << K_.k1, K_.k2, K_.p1, K_.p2, K_.k3);
  cv::initUndistortRectifyMap(K_mat, dist, cv::Mat(), K_mat, sz, CV_16SC2, map1_, map2_);
  cached_map_size_ = sz;
}

cv::Mat PureM1Detector::maybe_undistort(const cv::Mat & raw_bgr)
{
  if (!use_undistort_ || !has_distortion(K_) || K_.fx <= 1.0 || K_.fy <= 1.0) {
    return raw_bgr;
  }
  ensure_undistort_maps(raw_bgr.size());
  cv::Mat undist;
  cv::remap(raw_bgr, undist, map1_, map2_, cv::INTER_LINEAR);
  return undist;
}

void PureM1Detector::worker_loop()
{
  while (true) {
    cv::Mat raw_img;
    std::chrono::steady_clock::time_point t;
    {
      std::unique_lock<std::mutex> lk(in_mtx_);
      in_cv_.wait(lk, [this] { return has_pending_ || stopped_; });
      if (stopped_) break;
      raw_img = std::move(pending_img_);
      t = pending_t_;
      has_pending_ = false;
      worker_busy_ = true;
    }
    slot_cv_.notify_one();

    cv::Mat bgr;
    std::vector<tav_pose::Detection> dets;
    bool ok = false;
    try {
      bgr = maybe_undistort(raw_img);
      dets = detector_->detect(bgr);
      ok = true;
    } catch (const std::exception & e) {
      tools::logger()->warn("[PureM1Detector] worker exception: {}", e.what());
    } catch (...) {
      tools::logger()->warn("[PureM1Detector] worker unknown exception");
    }

    if (ok) {
      {
        std::lock_guard<std::mutex> lk(out_mtx_);
        if (!stopped_) {
          out_img_ = std::move(bgr);
          out_dets_ = std::move(dets);
          out_t_ = t;
          has_output_ = true;
        }
      }
      out_cv_.notify_one();
    }

    {
      std::lock_guard<std::mutex> lk(in_mtx_);
      worker_busy_ = false;
    }
    slot_cv_.notify_one();
  }
}

bool PureM1Detector::world_armor_to_m1_camera_pose(
  const Eigen::Vector3d & xyz_in_world, double yaw, ArmorName name,
  const Eigen::Matrix3d & R_gimbal2world, cv::Vec3d & rvec_out, cv::Vec3d & tvec_mm_out,
  cv::Point2f & proj_center_out) const
{
  if (!has_cam2gimbal_ || !xyz_in_world.allFinite() || !std::isfinite(yaw)) return false;

  const double sin_yaw = std::sin(yaw);
  const double cos_yaw = std::cos(yaw);
  const double pitch = (name == ArmorName::outpost) ? -15.0 * CV_PI / 180.0 : 15.0 * CV_PI / 180.0;
  const double sin_pitch = std::sin(pitch);
  const double cos_pitch = std::cos(pitch);

  Eigen::Matrix3d R_armor2world;
  R_armor2world << cos_yaw * cos_pitch, -sin_yaw, cos_yaw * sin_pitch, sin_yaw * cos_pitch, cos_yaw,
    sin_yaw * sin_pitch, -sin_pitch, 0.0, cos_pitch;

  const Eigen::Matrix3d R_armor2cam =
    (R_camera2gimbal_.transpose() * R_gimbal2world.transpose() * R_armor2world).eval();
  const Eigen::Vector3d t_cam_m =
    (R_camera2gimbal_.transpose() * (R_gimbal2world.transpose() * xyz_in_world - t_camera2gimbal_))
      .eval();
  if (!t_cam_m.allFinite() || t_cam_m[2] < 0.12 || t_cam_m[2] > 20.0) return false;

  const Eigen::Matrix3d R_m1_to_cam = (R_armor2cam * make_R_armor_to_m1().transpose()).eval();
  if (!R_m1_to_cam.allFinite()) return false;

  // 仅保留朝向相机的正面装甲板
  const double facing = t_cam_m.normalized().dot(R_m1_to_cam.col(2));
  if (facing < 0.15) return false;

  cv::Mat R_cv;
  cv::eigen2cv(R_m1_to_cam, R_cv);
  cv::Rodrigues(R_cv, rvec_out);
  tvec_mm_out = cv::Vec3d(t_cam_m[0] * 1000.0, t_cam_m[1] * 1000.0, t_cam_m[2] * 1000.0);

  if (use_undistort_ || !has_distortion(K_)) {
    proj_center_out = cv::Point2f(
      static_cast<float>(K_.fx * (t_cam_m[0] / t_cam_m[2]) + K_.cx),
      static_cast<float>(K_.fy * (t_cam_m[1] / t_cam_m[2]) + K_.cy));
  } else {
    const std::vector<cv::Point3f> origin_pt = {{0.0f, 0.0f, 0.0f}};
    const cv::Vec3d t_m_cv(t_cam_m[0], t_cam_m[1], t_cam_m[2]);
    const cv::Mat K_mat =
      (cv::Mat_<double>(3, 3) << K_.fx, 0.0, K_.cx, 0.0, K_.fy, K_.cy, 0.0, 0.0, 1.0);
    const cv::Mat dist = (cv::Mat_<double>(1, 5) << K_.k1, K_.k2, K_.p1, K_.p2, K_.k3);
    std::vector<cv::Point2f> proj;
    cv::projectPoints(origin_pt, rvec_out, t_m_cv, K_mat, dist, proj);
    if (proj.empty()) return false;
    proj_center_out = proj[0];
  }
  return std::isfinite(proj_center_out.x) && std::isfinite(proj_center_out.y);
}

Color PureM1Detector::infer_lightbar_color(
  const cv::Mat & bgr, const cv::Rect2f & box, const std::vector<cv::Point2f> & pts4,
  ArmorType type) const
{
  if (color_mode_ == "force_enemy") return enemy_color_;
  if (color_mode_ == "red") return Color::red;
  if (color_mode_ == "blue") return Color::blue;

  if (bgr.empty() || bgr.type() != CV_8UC3) {
    return fallback_to_enemy_color_ ? enemy_color_ : Color::extinguish;
  }

  const int W = bgr.cols;
  const int H = bgr.rows;
  long long red_sum = 0;
  long long blue_sum = 0;
  int bright_cnt = 0;

  auto accumulate_pixel = [&](int x, int y) {
    if (x < 0 || x >= W || y < 0 || y >= H) return;
    const cv::Vec3b & px = bgr.at<cv::Vec3b>(y, x);
    const int b = px[0];
    const int g = px[1];
    const int rd = px[2];
    if (std::max({b, g, rd}) < 110) return;
    if (std::abs(rd - b) < 12) return;
    red_sum += rd;
    blue_sum += b;
    bright_cnt++;
  };

  // 优先沿 Pure-M1 6DoF 精确重投影出的左右灯条线段采样（覆盖 1 号大装甲板 ±115mm 与斜角板）
  if (pts4.size() == 4) {
    const std::array<std::pair<cv::Point2f, cv::Point2f>, 2> segs = {
      std::make_pair(pts4[0], pts4[3]),
      std::make_pair(pts4[1], pts4[2]),
    };
    const float armor_px_w = std::hypot(pts4[1].x - pts4[0].x, pts4[1].y - pts4[0].y);
    const int half_strip = std::clamp(static_cast<int>(std::round(armor_px_w * 0.08f)), 2, 7);
    constexpr int kSteps = 12;
    for (const auto & [p0, p1] : segs) {
      if (!std::isfinite(p0.x) || !std::isfinite(p0.y) || !std::isfinite(p1.x) || !std::isfinite(p1.y))
        continue;
      const float dx = p1.x - p0.x;
      const float dy = p1.y - p0.y;
      const float len = std::hypot(dx, dy);
      if (len < 2.0f) continue;
      const float nx = -dy / len;
      const float ny = dx / len;
      for (int s = 1; s < kSteps; ++s) {
        const float u = static_cast<float>(s) / static_cast<float>(kSteps);
        const float cx = p0.x + dx * u;
        const float cy = p0.y + dy * u;
        for (int off = -half_strip; off <= half_strip; ++off) {
          accumulate_pixel(
            static_cast<int>(std::round(cx + nx * off)),
            static_cast<int>(std::round(cy + ny * off)));
        }
      }
    }
  }

  // 若灯条线段采样像素不足，按大小装甲板几何比例做兜底侧框采样
  if (bright_cnt < 6) {
    const float bw = std::max(8.0f, box.width);
    const float bh = std::max(8.0f, box.height);
    const float near_m = (type == ArmorType::big) ? 0.45f : 0.10f;
    const float far_m = (type == ArmorType::big) ? 2.30f : 1.15f;
    const int y0 = std::clamp(static_cast<int>(std::floor(box.y + 0.08f * bh)), 0, H - 1);
    const int y1 = std::clamp(static_cast<int>(std::ceil(box.y + 0.92f * bh)), y0 + 1, H);
    const int lx0 = std::clamp(static_cast<int>(std::floor(box.x - far_m * bw)), 0, W);
    const int lx1 = std::clamp(static_cast<int>(std::ceil(box.x - near_m * bw)), 0, W);
    const int rx0 = std::clamp(static_cast<int>(std::floor(box.x + bw + near_m * bw)), 0, W);
    const int rx1 = std::clamp(static_cast<int>(std::ceil(box.x + bw + far_m * bw)), 0, W);

    const std::array<cv::Rect, 2> rois = {
      cv::Rect(lx0, y0, std::max(0, lx1 - lx0), y1 - y0),
      cv::Rect(rx0, y0, std::max(0, rx1 - rx0), y1 - y0),
    };
    for (const auto & r : rois) {
      if (r.width <= 0 || r.height <= 0) continue;
      for (int py = r.y; py < r.y + r.height; ++py) {
        for (int px = r.x; px < r.x + r.width; ++px) {
          accumulate_pixel(px, py);
        }
      }
    }
  }

  if (bright_cnt >= 6) {
    if (blue_sum > red_sum + bright_cnt * 12LL) return Color::blue;
    if (red_sum > blue_sum + bright_cnt * 12LL) return Color::red;
  }
  return fallback_to_enemy_color_ ? enemy_color_ : Color::extinguish;
}

void PureM1Detector::map_class_to_armor(
  int cls_id, const std::string & cls_name, bool one_as_big, ArmorName & name_out,
  ArmorType & type_out, ArmorPriority & prio_out)
{
  if (cls_name == "1" || cls_id == 0) {
    name_out = ArmorName::one;
    type_out = one_as_big ? ArmorType::big : ArmorType::small;
    prio_out = ArmorPriority::second;
  } else if (cls_name == "3" || cls_id == 1) {
    name_out = ArmorName::three;
    type_out = ArmorType::small;
    prio_out = ArmorPriority::first;
  } else {
    name_out = ArmorName::sentry;
    type_out = ArmorType::small;
    prio_out = ArmorPriority::third;
  }
}

std::vector<cv::Point2f> PureM1Detector::project_armor_corners(
  const Eigen::Vector3d & xyz_cam_m, const Eigen::Matrix3d & R_armor2cam, ArmorType type) const
{
  const double hw = (type == ArmorType::big ? kBigArmorWidthM : kSmallArmorWidthM) * 0.5;
  const double hh = kLightbarLenM * 0.5;
  const std::vector<cv::Point3f> obj_pts = {
    {0.0f, static_cast<float>(hw), static_cast<float>(hh)},
    {0.0f, -static_cast<float>(hw), static_cast<float>(hh)},
    {0.0f, -static_cast<float>(hw), -static_cast<float>(hh)},
    {0.0f, static_cast<float>(hw), -static_cast<float>(hh)},
  };

  cv::Mat rmat_cv;
  cv::eigen2cv(R_armor2cam, rmat_cv);
  cv::Vec3d rvec, tvec(xyz_cam_m[0], xyz_cam_m[1], xyz_cam_m[2]);
  cv::Rodrigues(rmat_cv, rvec);

  const cv::Mat K_mat =
    (cv::Mat_<double>(3, 3) << K_.fx, 0.0, K_.cx, 0.0, K_.fy, K_.cy, 0.0, 0.0, 1.0);
  const cv::Mat dist =
    use_undistort_
      ? cv::Mat(cv::Mat::zeros(1, 5, CV_64FC1))
      : cv::Mat((cv::Mat_<double>(1, 5) << K_.k1, K_.k2, K_.p1, K_.p2, K_.k3));
  std::vector<cv::Point2f> img_pts;
  cv::projectPoints(obj_pts, rvec, tvec, K_mat, dist, img_pts);
  return img_pts;
}

std::list<Armor> PureM1Detector::solve_poses(
  const cv::Mat & img, const std::vector<tav_pose::Detection> & dets,
  const Eigen::Matrix3d & R_gimbal2world, std::optional<ArmorName> prior_name,
  const std::vector<Eigen::Vector4d> * prior_xyza)
{
  last_diag_ = FrameDiag{};
  last_diag_.raw_dets = static_cast<int>(dets.size());
  if (!dets.empty()) last_diag_.last_cls_id = dets.front().cls_id;

  std::list<Armor> out;
  if (img.empty() || dets.empty()) {
    // 即使本帧无检出，仍需老化短时先验缓存
    for (auto & cp : cached_priors_) cp.age += 1;
    cached_priors_.erase(
      std::remove_if(
        cached_priors_.begin(), cached_priors_.end(),
        [](const CachedPosePrior & c) { return c.age > 2; }),
      cached_priors_.end());
    return out;
  }

  cv::Mat gray;
  if (img.channels() >= 3) {
    cv::cvtColor(img, gray, cv::COLOR_BGR2GRAY);
  } else {
    gray = img;
  }

  // 构建来自 Tracker 的 Layer-2 相机系预测先验
  std::vector<ExternalPosePrior> ext_priors;
  if (m1_prior_enable_ && prior_name.has_value() && prior_xyza != nullptr) {
    ext_priors.reserve(prior_xyza->size());
    for (const auto & xyza : *prior_xyza) {
      ExternalPosePrior ep;
      ep.armor_name = *prior_name;
      if (world_armor_to_m1_camera_pose(
            xyza.head<3>(), xyza[3], *prior_name, R_gimbal2world, ep.pose_prior.rvec,
            ep.pose_prior.tvec, ep.projected_center)) {
        ep.pose_prior.rot_pen_per_deg = m1_prior_rot_penalty_;
        ep.pose_prior.trans_pen_per_mm = m1_prior_trans_penalty_;
        ep.pose_prior.valid = true;
        ext_priors.push_back(ep);
      }
    }
  }

  // 为每个 2D 检测框匹配最优时序先验（优先观测器预测，其次 2 帧缓存）
  std::vector<tav_pose::PosePrior> matched_priors(dets.size());
  if (m1_prior_enable_) {
    for (size_t i = 0; i < dets.size(); ++i) {
      const auto & d = dets[i];
      const float bcx = d.box.x + 0.5f * d.box.width;
      const float bcy = d.box.y + 0.5f * d.box.height;
      const float bscale = std::max(d.box.width, d.box.height);

      ArmorName aname;
      ArmorType atype;
      ArmorPriority aprio;
      map_class_to_armor(d.cls_id, d.cls_name, one_as_big_, aname, atype, aprio);

      double best_dist = 0.85 * std::max(static_cast<double>(bscale), 16.0) + 24.0;
      int best_ext = -1;
      for (size_t j = 0; j < ext_priors.size(); ++j) {
        const auto & ep = ext_priors[j];
        if (!ep.pose_prior.valid || ep.armor_name != aname) continue;
        const double dist = std::hypot(
          static_cast<double>(ep.projected_center.x - bcx),
          static_cast<double>(ep.projected_center.y - bcy));
        if (dist < best_dist) {
          best_dist = dist;
          best_ext = static_cast<int>(j);
        }
      }
      if (best_ext >= 0) {
        matched_priors[i] = ext_priors[best_ext].pose_prior;
        continue;
      }

      double best_cache_dist = 0.75 * std::max(static_cast<double>(bscale), 16.0) + 20.0;
      int best_cache = -1;
      for (size_t j = 0; j < cached_priors_.size(); ++j) {
        const auto & cp = cached_priors_[j];
        if (cp.cls_id != d.cls_id || cp.age > 2) continue;
        const float s_hi = std::max(bscale, cp.box_scale);
        const float s_lo = std::max(std::min(bscale, cp.box_scale), 4.0f);
        if (s_hi / s_lo > 1.6f) continue;
        const double dist = std::hypot(
          static_cast<double>(cp.center.x - bcx), static_cast<double>(cp.center.y - bcy));
        if (dist < best_cache_dist) {
          best_cache_dist = dist;
          best_cache = static_cast<int>(j);
        }
      }
      if (best_cache >= 0) {
        matched_priors[i].rvec = cached_priors_[best_cache].rvec;
        matched_priors[i].tvec = cached_priors_[best_cache].tvec;
        matched_priors[i].rot_pen_per_deg = m1_prior_rot_penalty_;
        matched_priors[i].trans_pen_per_mm = m1_prior_trans_penalty_;
        matched_priors[i].valid = true;
      }
    }
  }

  // 并行解算 Pure-M1 稀疏边缘 6DoF 位姿
  std::vector<tav_pose::PoseResult> poses(dets.size());
  if (dets.size() == 1) {
    const auto & d = dets[0];
    if (d.cls_id >= 0 && d.cls_id < static_cast<int>(templates_.size())) {
      const tav_pose::PosePrior * p_ptr = matched_priors[0].valid ? &matched_priors[0] : nullptr;
      poses[0] = tav_pose::SparseEdgePoseSolver::solve_cold_start_hybrid(
        gray, d.box, templates_[d.cls_id], K_, corner_prior_.get(), 14, fast_1d_, p_ptr);
    }
  } else {
    cv::parallel_for_(cv::Range(0, static_cast<int>(dets.size())), [&](const cv::Range & range) {
      for (int i = range.start; i < range.end; ++i) {
        const auto & d = dets[i];
        if (d.cls_id >= 0 && d.cls_id < static_cast<int>(templates_.size())) {
          const tav_pose::PosePrior * p_ptr =
            matched_priors[i].valid ? &matched_priors[i] : nullptr;
          poses[i] = tav_pose::SparseEdgePoseSolver::solve_cold_start_hybrid(
            gray, d.box, templates_[d.cls_id], K_, corner_prior_.get(), 14, fast_1d_, p_ptr);
        }
      }
    });
  }

  const Eigen::Matrix3d R_armor_to_m1 = make_R_armor_to_m1();
  const Eigen::Matrix3d R_cam2world = R_gimbal2world * R_camera2gimbal_;
  auto pitch_roll_err_deg = [&](const cv::Vec3d & rv, double exp_pitch_deg) -> double {
    cv::Mat rm_cv;
    cv::Rodrigues(rv, rm_cv);
    Eigen::Matrix3d R_m1_to_cam;
    cv::cv2eigen(rm_cv, R_m1_to_cam);
    const Eigen::Matrix3d R_a2w = R_cam2world * (R_m1_to_cam * R_armor_to_m1);
    const double pit = std::atan2(-R_a2w(2, 0), std::hypot(R_a2w(2, 1), R_a2w(2, 2))) * kRad2Deg;
    const double rol = std::atan2(R_a2w(2, 1), R_a2w(2, 2)) * kRad2Deg;
    return std::abs(pit - exp_pitch_deg) + 0.35 * std::abs(rol);
  };

  std::vector<CachedPosePrior> next_cache;
  next_cache.reserve(dets.size() + cached_priors_.size());
  double dist_sum_m = 0.0;
  int dist_cnt = 0;

  for (size_t i = 0; i < dets.size(); ++i) {
    const auto & det = dets[i];
    auto & m1 = poses[i];

    ArmorName aname;
    ArmorType atype;
    ArmorPriority aprio;
    map_class_to_armor(det.cls_id, det.cls_name, one_as_big_, aname, atype, aprio);

    // 物理俯仰角（+15° 地面板 / -15° 前哨）消除平面 IPPE 镜像翻支
    // 注意：使用配置的 m1_min_edge_frac_ 而非写死 0.45，避免 4m 远距时镜像消歧被静默跳过
    const double exp_pit = (aname == ArmorName::outpost) ? -15.0 : 15.0;
    if (m1.valid && m1.has_alt && has_cam2gimbal_) {
      const bool alt_fit_ok =
        (m1.alt_edge_frac >= std::max(m1_min_edge_frac_, m1.edge_frac - 0.15)) &&
        (m1.alt_edge_med_px <= std::max(m1_max_edge_med_px_, m1.edge_med_px + 0.55)) &&
        (m1.alt_phot_contrast >= 0.60 * std::max(m1.phot_contrast, 1.0));
      if (alt_fit_ok) {
        const double err0 = pitch_roll_err_deg(m1.rvec, exp_pit);
        const double err1 = pitch_roll_err_deg(m1.alt_rvec, exp_pit);
        if (err1 + 5.0 < err0) {
          std::swap(m1.rvec, m1.alt_rvec);
          std::swap(m1.tvec, m1.alt_tvec);
          std::swap(m1.edge_med_px, m1.alt_edge_med_px);
          std::swap(m1.edge_frac, m1.alt_edge_frac);
          std::swap(m1.phot_contrast, m1.alt_phot_contrast);
          m1.euler_yxz_deg = tav_pose::SparseEdgePoseSolver::rvec_to_euler_yxz_deg(m1.rvec);
          m1.mirror_gap = -m1.mirror_gap;
          last_diag_.mirror_swaps++;
        }
      }
    }

    // 三项几何防误检门控
    const bool gate_pass =
      m1.valid && (!m1_gate_enable_ ||
                   (m1.edge_frac >= m1_min_edge_frac_ && m1.edge_med_px <= m1_max_edge_med_px_ &&
                    m1.phot_contrast >= m1_min_phot_contrast_));
    if (!gate_pass) continue;

    // 物理合理性门控：过滤极端深度异常或严重俯仰/横滚翻支的脏解（防止污染 EKF 和 IMM 半径权重）
    const double z_m = m1.tvec[2] * 1e-3;
    const bool range_ok = std::isfinite(z_m) && (z_m >= 0.25 && z_m <= 15.0);
    const bool att_ok = (!has_cam2gimbal_) || (pitch_roll_err_deg(m1.rvec, exp_pit) <= 45.0);
    if (!range_ok || !att_ok) {
      last_diag_.phys_rejected++;
      continue;
    }

    next_cache.push_back(CachedPosePrior{
      det.cls_id, cv::Point2f(det.box.x + 0.5f * det.box.width, det.box.y + 0.5f * det.box.height),
      std::max(det.box.width, det.box.height), m1.rvec, m1.tvec, 0});

    cv::Mat rmat_m1_cv;
    cv::Rodrigues(m1.rvec, rmat_m1_cv);
    Eigen::Matrix3d R_m1_to_cam;
    cv::cv2eigen(rmat_m1_cv, R_m1_to_cam);
    const Eigen::Matrix3d R_armor2cam = R_m1_to_cam * R_armor_to_m1;
    const Eigen::Vector3d xyz_cam_m(m1.tvec[0] * 1e-3, m1.tvec[1] * 1e-3, m1.tvec[2] * 1e-3);

    auto pts4 = project_armor_corners(xyz_cam_m, R_armor2cam, atype);
    if (pts4.size() != 4) pts4 = make_fallback_box_corners(det.box, img.cols, img.rows);

    cv::Rect ibox(
      static_cast<int>(std::round(det.box.x)), static_cast<int>(std::round(det.box.y)),
      static_cast<int>(std::round(det.box.width)), static_cast<int>(std::round(det.box.height)));
    Armor armor(0, det.conf, ibox, pts4);
    armor.color = infer_lightbar_color(img, det.box, pts4, atype);
    armor.name = aname;
    armor.type = atype;
    armor.priority = aprio;
    armor.duplicated = false;
    armor.center_norm = cv::Point2f(armor.center.x / img.cols, armor.center.y / img.rows);
    armor.has_direct_pose = true;
    armor.xyz_in_camera = xyz_cam_m;
    armor.R_armor2camera = R_armor2cam;

    last_diag_.gate_passed++;
    if (det.cls_id >= 0 && det.cls_id < 3) last_diag_.cls_counts[det.cls_id]++;
    if (armor.color == enemy_color_) {
      last_diag_.color_enemy++;
      dist_sum_m += xyz_cam_m.norm();
      dist_cnt++;
    }
    out.push_back(std::move(armor));
  }
  if (dist_cnt > 0) last_diag_.mean_dist_m = dist_sum_m / static_cast<double>(dist_cnt);

  // 保留 2 帧内未重叠的短时先验缓存
  for (auto cp : cached_priors_) {
    cp.age += 1;
    if (cp.age > 2) continue;
    bool replaced = false;
    for (const auto & nc : next_cache) {
      if (
        nc.cls_id == cp.cls_id &&
        std::hypot(nc.center.x - cp.center.x, nc.center.y - cp.center.y) <
          0.5f * std::max(nc.box_scale, 16.0f) + 12.0f) {
        replaced = true;
        break;
      }
    }
    if (!replaced && next_cache.size() < 8) next_cache.push_back(cp);
  }
  cached_priors_.swap(next_cache);

  return out;
}

std::list<Armor> PureM1Detector::detect(
  const cv::Mat & raw_bgr, const Eigen::Matrix3d & R_gimbal2world,
  std::optional<ArmorName> prior_name, const std::vector<Eigen::Vector4d> * prior_xyza,
  cv::Mat * undistorted_out)
{
  if (raw_bgr.empty()) return {};
  cv::Mat bgr = maybe_undistort(raw_bgr);
  if (undistorted_out != nullptr) *undistorted_out = bgr;
  auto dets = detector_->detect(bgr);
  return solve_poses(bgr, dets, R_gimbal2world, prior_name, prior_xyza);
}

}  // namespace auto_aim
