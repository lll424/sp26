#include "solver.hpp"

#include <yaml-cpp/yaml.h>

#include <vector>

#include "tools/logger.hpp"
#include "tools/math_tools.hpp"

namespace auto_aim
{
constexpr double LIGHTBAR_LENGTH = 56e-3;     // m
constexpr double BIG_ARMOR_WIDTH = 230e-3;    // m
constexpr double SMALL_ARMOR_WIDTH = 135e-3;  // m

const std::vector<cv::Point3f> BIG_ARMOR_POINTS{
  {0, BIG_ARMOR_WIDTH / 2, LIGHTBAR_LENGTH / 2},
  {0, -BIG_ARMOR_WIDTH / 2, LIGHTBAR_LENGTH / 2},
  {0, -BIG_ARMOR_WIDTH / 2, -LIGHTBAR_LENGTH / 2},
  {0, BIG_ARMOR_WIDTH / 2, -LIGHTBAR_LENGTH / 2}};
const std::vector<cv::Point3f> SMALL_ARMOR_POINTS{
  {0, SMALL_ARMOR_WIDTH / 2, LIGHTBAR_LENGTH / 2},
  {0, -SMALL_ARMOR_WIDTH / 2, LIGHTBAR_LENGTH / 2},
  {0, -SMALL_ARMOR_WIDTH / 2, -LIGHTBAR_LENGTH / 2},
  {0, SMALL_ARMOR_WIDTH / 2, -LIGHTBAR_LENGTH / 2}};

Solver::Solver(const std::string & config_path) : R_gimbal2world_(Eigen::Matrix3d::Identity())
{
  auto yaml = YAML::LoadFile(config_path);

  auto R_gimbal2imubody_data = yaml["R_gimbal2imubody"].as<std::vector<double>>();
  auto R_camera2gimbal_data = yaml["R_camera2gimbal"].as<std::vector<double>>();
  auto t_camera2gimbal_data = yaml["t_camera2gimbal"].as<std::vector<double>>();
  R_gimbal2imubody_ = Eigen::Matrix<double, 3, 3, Eigen::RowMajor>(R_gimbal2imubody_data.data());
  R_camera2gimbal_ = Eigen::Matrix<double, 3, 3, Eigen::RowMajor>(R_camera2gimbal_data.data());
  t_camera2gimbal_ = Eigen::Matrix<double, 3, 1>(t_camera2gimbal_data.data());

  auto camera_matrix_data = yaml["camera_matrix"].as<std::vector<double>>();
  auto distort_coeffs_data = yaml["distort_coeffs"].as<std::vector<double>>();
  Eigen::Matrix<double, 3, 3, Eigen::RowMajor> camera_matrix(camera_matrix_data.data());
  Eigen::Matrix<double, 1, 5> distort_coeffs(distort_coeffs_data.data());
  cv::eigen2cv(camera_matrix, camera_matrix_);
  cv::eigen2cv(distort_coeffs, distort_coeffs_);

  // 缓存标量内参和 5 参数畸变系数，供 optimize_yaw / reproject_armor 零开销内联投影
  fx_ = camera_matrix(0, 0);
  fy_ = camera_matrix(1, 1);
  cx_ = camera_matrix(0, 2);
  cy_ = camera_matrix(1, 2);
  k1_ = distort_coeffs_data.size() > 0 ? distort_coeffs_data[0] : 0.0;
  k2_ = distort_coeffs_data.size() > 1 ? distort_coeffs_data[1] : 0.0;
  p1_ = distort_coeffs_data.size() > 2 ? distort_coeffs_data[2] : 0.0;
  p2_ = distort_coeffs_data.size() > 3 ? distort_coeffs_data[3] : 0.0;
  k3_ = distort_coeffs_data.size() > 4 ? distort_coeffs_data[4] : 0.0;
}

Eigen::Matrix3d Solver::R_gimbal2world() const { return R_gimbal2world_; }

void Solver::set_R_gimbal2world(const Eigen::Quaterniond & q)
{
  Eigen::Matrix3d R_imubody2imuabs = q.toRotationMatrix();
  R_gimbal2world_ = R_gimbal2imubody_.transpose() * R_imubody2imuabs * R_gimbal2imubody_;
}

//solvePnP（获得姿态）
void Solver::solve_pnp(Armor & armor) const
{
  if (armor.points.size() != 4) return;
  const auto & object_points =
    (armor.type == ArmorType::big) ? BIG_ARMOR_POINTS : SMALL_ARMOR_POINTS;

  cv::Vec3d rvec, tvec;
  const cv::Mat dist = undistorted_input_ ? cv::Mat() : distort_coeffs_;
  const bool ok = cv::solvePnP(
    object_points, armor.points, camera_matrix_, dist, rvec, tvec, false, cv::SOLVEPNP_IPPE);
  if (!ok || !std::isfinite(tvec[0]) || !std::isfinite(tvec[1]) || !std::isfinite(tvec[2]) ||
      tvec[2] <= 0.05) {
    return;
  }

  Eigen::Vector3d xyz_in_camera;
  cv::cv2eigen(tvec, xyz_in_camera);
  armor.xyz_in_gimbal = R_camera2gimbal_ * xyz_in_camera + t_camera2gimbal_;
  armor.xyz_in_world = R_gimbal2world_ * armor.xyz_in_gimbal;

  cv::Mat rmat;
  cv::Rodrigues(rvec, rmat);
  Eigen::Matrix3d R_armor2camera;
  cv::cv2eigen(rmat, R_armor2camera);
  Eigen::Matrix3d R_armor2gimbal = R_camera2gimbal_ * R_armor2camera;
  Eigen::Matrix3d R_armor2world = R_gimbal2world_ * R_armor2gimbal;
  armor.ypr_in_gimbal = tools::eulers(R_armor2gimbal, 2, 1, 0);
  armor.ypr_in_world = tools::eulers(R_armor2world, 2, 1, 0);

  armor.ypd_in_world = tools::xyz2ypd(armor.xyz_in_world);
}

void Solver::apply_direct_pose(Armor & armor) const
{
  armor.xyz_in_gimbal = R_camera2gimbal_ * armor.xyz_in_camera + t_camera2gimbal_;
  armor.xyz_in_world = R_gimbal2world_ * armor.xyz_in_gimbal;

  const Eigen::Matrix3d R_armor2gimbal = R_camera2gimbal_ * armor.R_armor2camera;
  const Eigen::Matrix3d R_armor2world = R_gimbal2world_ * R_armor2gimbal;
  armor.ypr_in_gimbal = tools::eulers(R_armor2gimbal, 2, 1, 0);
  armor.ypr_in_world = tools::eulers(R_armor2world, 2, 1, 0);
  armor.ypd_in_world = tools::xyz2ypd(armor.xyz_in_world);
  armor.yaw_raw = armor.ypr_in_world[0];
}

void Solver::solve(Armor & armor, std::optional<double> yaw_prior) const
{
  if (armor.has_direct_pose) {
    apply_direct_pose(armor);
    return;
  }

  solve_pnp(armor);

  // 平衡不做yaw优化，因为pitch假设不成立
  auto is_balance = (armor.type == ArmorType::big) &&
                    (armor.name == ArmorName::three || armor.name == ArmorName::four ||
                     armor.name == ArmorName::five);
  if (is_balance) return;

  optimize_yaw(armor, yaw_prior);
}

void Solver::solve(Armor & armor, const std::vector<Eigen::Vector4d> & predicted_armors) const
{
  if (armor.has_direct_pose) {
    apply_direct_pose(armor);
    return;
  }

  solve_pnp(armor);

  auto is_balance = (armor.type == ArmorType::big) &&
                    (armor.name == ArmorName::three || armor.name == ArmorName::four ||
                     armor.name == ArmorName::five);
  if (is_balance) return;

  // 按预测装甲板与当前 PnP 位置的方位匹配，为当前板挑选对应的 yaw 先验，
  // 避免同帧多块装甲板或调试重复调用时互相污染。
  std::optional<double> yaw_prior;
  double min_ang_err = 1e10;
  double matched_dist = 0.0;
  for (const auto & xyza : predicted_armors) {
    Eigen::Vector3d ypd_pred = tools::xyz2ypd(xyza.head<3>());
    // 跳过背向相机的槽位
    if (std::abs(tools::limit_rad(xyza[3] - ypd_pred[0])) > 105.0 * CV_PI / 180.0) continue;

    double ang_err = std::abs(tools::limit_rad(armor.ypd_in_world[0] - ypd_pred[0])) +
                     std::abs(tools::limit_rad(armor.ypd_in_world[1] - ypd_pred[1]));
    if (ang_err < min_ang_err) {
      min_ang_err = ang_err;
      matched_dist = ypd_pred[2];
      yaw_prior = xyza[3];
    }
  }

  // 若观测与任何预测槽位偏差过大（如误检或新目标），放弃先验退回纯全局搜索
  if (
    yaw_prior.has_value() &&
    (min_ang_err > 0.25 || std::abs(armor.ypd_in_world[2] - matched_dist) > 1.5)) {
    yaw_prior.reset();
  }

  optimize_yaw(armor, yaw_prior);
}

cv::Point2f Solver::project_point_fast(const Eigen::Vector3d & p_cam) const
{
  // 与 OpenCV cv::projectPoints 完全等价的 5 参数 Brown-Conrady 针孔+畸变投影，
  // 避免循环内 157 次 eigen2cv + Rodrigues 正反转换 + cv::Mat 堆分配
  const double inv_z = (std::abs(p_cam.z()) > 1e-9) ? (1.0 / p_cam.z()) : 0.0;
  const double x = p_cam.x() * inv_z;
  const double y = p_cam.y() * inv_z;
  if (undistorted_input_) {
    return cv::Point2f(static_cast<float>(fx_ * x + cx_), static_cast<float>(fy_ * y + cy_));
  }
  const double x2 = x * x;
  const double y2 = y * y;
  const double xy = x * y;
  const double r2 = x2 + y2;
  const double radial = 1.0 + r2 * (k1_ + r2 * (k2_ + r2 * k3_));
  const double xd = x * radial + 2.0 * p1_ * xy + p2_ * (r2 + 2.0 * x2);
  const double yd = y * radial + p1_ * (r2 + 2.0 * y2) + 2.0 * p2_ * xy;
  return cv::Point2f(static_cast<float>(fx_ * xd + cx_), static_cast<float>(fy_ * yd + cy_));
}

double Solver::reprojection_error_fast(
  const Armor & armor, const Eigen::Matrix3d & R_world2cam, const Eigen::Vector3d & t_cam,
  double half_w, double half_h, double sp, double cp, double yaw) const
{
  const double sy = std::sin(yaw);
  const double cy = std::cos(yaw);
  // 装甲板 4 个角点 X_obj 均为 0，仅需 R_armor2world 第 2 列 (-sy, cy, 0) 与第 3 列 (cy*sp, sy*sp, cp)
  const Eigen::Vector3d vy = R_world2cam * Eigen::Vector3d(-sy, cy, 0.0) * half_w;
  const Eigen::Vector3d vz = R_world2cam * Eigen::Vector3d(cy * sp, sy * sp, cp) * half_h;

  const cv::Point2f p0 = project_point_fast(t_cam + vy + vz);
  const cv::Point2f p1 = project_point_fast(t_cam - vy + vz);
  const cv::Point2f p2 = project_point_fast(t_cam - vy - vz);
  const cv::Point2f p3 = project_point_fast(t_cam + vy - vz);

  auto dist2d = [](const cv::Point2f & a, const cv::Point2f & b) -> double {
    const double dx = static_cast<double>(a.x) - static_cast<double>(b.x);
    const double dy = static_cast<double>(a.y) - static_cast<double>(b.y);
    return std::hypot(dx, dy);
  };
  return dist2d(armor.points[0], p0) + dist2d(armor.points[1], p1) + dist2d(armor.points[2], p2) +
         dist2d(armor.points[3], p3);
}

std::vector<cv::Point2f> Solver::reproject_armor(
  const Eigen::Vector3d & xyz_in_world, double yaw, ArmorType type, ArmorName name) const
{
  const double sy = std::sin(yaw);
  const double cy = std::cos(yaw);
  const double pitch = (name == ArmorName::outpost) ? -15.0 * CV_PI / 180.0 : 15.0 * CV_PI / 180.0;
  const double sp = std::sin(pitch);
  const double cp = std::cos(pitch);
  const double half_w = (type == ArmorType::big) ? (BIG_ARMOR_WIDTH * 0.5) : (SMALL_ARMOR_WIDTH * 0.5);
  const double half_h = LIGHTBAR_LENGTH * 0.5;

  const Eigen::Matrix3d R_world2cam = R_camera2gimbal_.transpose() * R_gimbal2world_.transpose();
  const Eigen::Vector3d t_cam =
    R_camera2gimbal_.transpose() * (R_gimbal2world_.transpose() * xyz_in_world - t_camera2gimbal_);
  const Eigen::Vector3d vy = R_world2cam * Eigen::Vector3d(-sy, cy, 0.0) * half_w;
  const Eigen::Vector3d vz = R_world2cam * Eigen::Vector3d(cy * sp, sy * sp, cp) * half_h;

  return {
    project_point_fast(t_cam + vy + vz),
    project_point_fast(t_cam - vy + vz),
    project_point_fast(t_cam - vy - vz),
    project_point_fast(t_cam + vy - vz)};
}

double Solver::oupost_reprojection_error(Armor armor, const double & pitch)
{
  // solve
  const auto & object_points =
    (armor.type == ArmorType::big) ? BIG_ARMOR_POINTS : SMALL_ARMOR_POINTS;

  cv::Vec3d rvec, tvec;
  const cv::Mat dist = undistorted_input_ ? cv::Mat() : distort_coeffs_;
  cv::solvePnP(
    object_points, armor.points, camera_matrix_, dist, rvec, tvec, false, cv::SOLVEPNP_IPPE);

  Eigen::Vector3d xyz_in_camera;
  cv::cv2eigen(tvec, xyz_in_camera);
  armor.xyz_in_gimbal = R_camera2gimbal_ * xyz_in_camera + t_camera2gimbal_;
  armor.xyz_in_world = R_gimbal2world_ * armor.xyz_in_gimbal;

  cv::Mat rmat;
  cv::Rodrigues(rvec, rmat);
  Eigen::Matrix3d R_armor2camera;
  cv::cv2eigen(rmat, R_armor2camera);
  Eigen::Matrix3d R_armor2gimbal = R_camera2gimbal_ * R_armor2camera;
  Eigen::Matrix3d R_armor2world = R_gimbal2world_ * R_armor2gimbal;
  armor.ypr_in_gimbal = tools::eulers(R_armor2gimbal, 2, 1, 0);
  armor.ypr_in_world = tools::eulers(R_armor2world, 2, 1, 0);

  armor.ypd_in_world = tools::xyz2ypd(armor.xyz_in_world);

  auto yaw = armor.ypr_in_world[0];
  auto xyz_in_world = armor.xyz_in_world;

  auto sin_yaw = std::sin(yaw);
  auto cos_yaw = std::cos(yaw);

  auto sin_pitch = std::sin(pitch);
  auto cos_pitch = std::cos(pitch);

  // clang-format off
  const Eigen::Matrix3d _R_armor2world {
    {cos_yaw * cos_pitch, -sin_yaw, cos_yaw * sin_pitch},
    {sin_yaw * cos_pitch,  cos_yaw, sin_yaw * sin_pitch},
    {         -sin_pitch,        0,           cos_pitch}
  };
  // clang-format on

  // get R_armor2camera t_armor2camera
  const Eigen::Vector3d & t_armor2world = xyz_in_world;
  Eigen::Matrix3d _R_armor2camera =
    R_camera2gimbal_.transpose() * R_gimbal2world_.transpose() * _R_armor2world;
  Eigen::Vector3d t_armor2camera =
    R_camera2gimbal_.transpose() * (R_gimbal2world_.transpose() * t_armor2world - t_camera2gimbal_);

  // get rvec tvec
  cv::Vec3d _rvec;
  cv::Mat R_armor2camera_cv;
  cv::eigen2cv(_R_armor2camera, R_armor2camera_cv);
  cv::Rodrigues(R_armor2camera_cv, _rvec);
  cv::Vec3d _tvec(t_armor2camera[0], t_armor2camera[1], t_armor2camera[2]);

  // reproject
  std::vector<cv::Point2f> image_points;
  cv::projectPoints(object_points, _rvec, _tvec, camera_matrix_, dist, image_points);

  auto error = 0.0;
  for (int i = 0; i < 4; i++) error += cv::norm(armor.points[i] - image_points[i]);
  return error;
}

void Solver::optimize_yaw(Armor & armor, std::optional<double> yaw_prior) const
{
  Eigen::Vector3d gimbal_ypr = tools::eulers(R_gimbal2world_, 2, 1, 0);

  constexpr double SEARCH_RANGE = 140;  // degree
  auto yaw0 = tools::limit_rad(gimbal_ypr[0] - SEARCH_RANGE / 2 * CV_PI / 180.0);

  // ---------------------------------------------------------------------------
  // 平面 PnP 的 yaw 天然有二义性：装甲板正对时，绕板面法线转 +θ 和 -θ
  // 重投影误差几乎相同（只在透视畸变上差一点点）。噪声一推，全局最小就会
  // 从一支跳到另一支，实测 residual_angle 单帧跳 141°（峰峰值 2.469 rad），
  // 把 EKF 的 a、w 反复拽动，nis 均值从 1.2 涨到 7.8。
  //
  // 治法是：
  //   全局粗搜（1° 步长）拿到误差最小的解 → 如果有该板对应的先验 yaw_prior
  //   且跳变超过 3°，再到"yaw_prior 附近 ±8°"做一次细搜。只有当全局解比
  //   连续解明显更好（省 HYSTERESIS_PX 以上）时才接受换支，否则留在连续分支上。
  //   这就是迟滞：临界点上不会逐帧来回跳，同时 Solver 保持无状态不串台。
  // ---------------------------------------------------------------------------

  // 自适应迟滞：近处大板保持 1.5 px 强防抖，远处/暗光小板按像素高度比例放宽，
  // 防止单帧噪声推到镜像面后因固定 1.5 px 门槛过高而被死锁在错误分支。
  const double armor_px_h =
    0.5 * (cv::norm(armor.points[3] - armor.points[0]) + cv::norm(armor.points[2] - armor.points[1]));
  const double hysteresis_px = std::clamp(0.025 * armor_px_h, 0.35, 1.5);

  // 预计算循环不变量：R_world2cam / t_cam / 装甲板半宽半高与 pitch 三角函数只需算 1 次
  const Eigen::Matrix3d R_world2cam = R_camera2gimbal_.transpose() * R_gimbal2world_.transpose();
  const Eigen::Vector3d t_cam = R_camera2gimbal_.transpose() *
                                (R_gimbal2world_.transpose() * armor.xyz_in_world - t_camera2gimbal_);
  const double half_w =
    (armor.type == ArmorType::big) ? (BIG_ARMOR_WIDTH * 0.5) : (SMALL_ARMOR_WIDTH * 0.5);
  const double half_h = LIGHTBAR_LENGTH * 0.5;
  const double pitch =
    (armor.name == ArmorName::outpost) ? -15.0 * CV_PI / 180.0 : 15.0 * CV_PI / 180.0;
  const double sp = std::sin(pitch);
  const double cp = std::cos(pitch);

  auto min_error = 1e10;
  auto best_yaw = armor.ypr_in_world[0];

  for (int i = 0; i < SEARCH_RANGE; i++) {
    double yaw = tools::limit_rad(yaw0 + i * CV_PI / 180.0);
    auto error = reprojection_error_fast(armor, R_world2cam, t_cam, half_w, half_h, sp, cp, yaw);

    if (error < min_error) {
      min_error = error;
      best_yaw = yaw;
    }
  }
  min_error /= 4.0;  // 4 个角点求和 → 换成平均误差

  // 迟滞：若调用方提供了该板对应的先验 yaw，且全局解相对先验跳变 > 3° 但优势不足，
  // 则优先保住先验附近的连续分支解。
  if (yaw_prior.has_value()) {
    const double prior = *yaw_prior;
    auto jump = std::abs(tools::limit_rad(best_yaw - prior));
    if (jump > 3.0 * CV_PI / 180.0) {
      auto near_min_error = 1e10;
      auto near_yaw = prior;
      constexpr int NEAR_RANGE = 8;  // degree
      for (int i = -NEAR_RANGE; i <= NEAR_RANGE; i++) {
        double yaw = tools::limit_rad(prior + i * CV_PI / 180.0);
        auto error =
          reprojection_error_fast(armor, R_world2cam, t_cam, half_w, half_h, sp, cp, yaw);
        if (error < near_min_error) {
          near_min_error = error;
          near_yaw = yaw;
        }
      }
      near_min_error /= 4.0;
      if (min_error + hysteresis_px > near_min_error) {
        best_yaw = near_yaw;
      }
    }
  }

  // 亚度级精搜（±0.8°，步长 0.2°）：仅额外 9 次零分配投影（<0.002ms），消除 1° 整数步长阶梯量化抖动
  {
    const double coarse_yaw = best_yaw;
    double fine_min_err = 1e10;
    for (int k = -4; k <= 4; ++k) {
      const double yaw = tools::limit_rad(coarse_yaw + k * 0.2 * CV_PI / 180.0);
      const double err =
        reprojection_error_fast(armor, R_world2cam, t_cam, half_w, half_h, sp, cp, yaw);
      if (err < fine_min_err) {
        fine_min_err = err;
        best_yaw = yaw;
      }
    }
  }

  armor.yaw_raw = armor.ypr_in_world[0];
  armor.ypr_in_world[0] = best_yaw;
}

double Solver::SJTU_cost(
  const std::vector<cv::Point2f> & cv_refs, const std::vector<cv::Point2f> & cv_pts,
  const double & inclined) const
{
  std::size_t size = cv_refs.size();
  std::vector<Eigen::Vector2d> refs;
  std::vector<Eigen::Vector2d> pts;
  for (std::size_t i = 0u; i < size; ++i) {
    refs.emplace_back(cv_refs[i].x, cv_refs[i].y);
    pts.emplace_back(cv_pts[i].x, cv_pts[i].y);
  }
  double cost = 0.;
  for (std::size_t i = 0u; i < size; ++i) {
    std::size_t p = (i + 1u) % size;
    // i - p 构成线段。过程：先移动起点，再补长度，再旋转
    Eigen::Vector2d ref_d = refs[p] - refs[i];  // 标准
    Eigen::Vector2d pt_d = pts[p] - pts[i];
    // 长度差代价 + 起点差代价(1 / 2)（0 度左右应该抛弃)
    double pixel_dis =  // dis 是指方差平面内到原点的距离
      (0.5 * ((refs[i] - pts[i]).norm() + (refs[p] - pts[p]).norm()) +
       std::fabs(ref_d.norm() - pt_d.norm())) /
      ref_d.norm();
    double angular_dis = ref_d.norm() * tools::get_abs_angle(ref_d, pt_d) / ref_d.norm();
    // 平方可能是为了配合 sin 和 cos
    // 弧度差代价（0 度左右占比应该大）
    double cost_i =
      tools::square(pixel_dis * std::sin(inclined)) +
      tools::square(angular_dis * std::cos(inclined)) * 2.0;  // DETECTOR_ERROR_PIXEL_BY_SLOPE
    // 重投影像素误差越大，越相信斜率
    cost += std::sqrt(cost_i);
  }
  return cost;
}

double Solver::armor_reprojection_error(
  const Armor & armor, double yaw, const double & inclined) const
{
  auto image_points = reproject_armor(armor.xyz_in_world, yaw, armor.type, armor.name);
  auto error = 0.0;
  for (int i = 0; i < 4; i++) error += cv::norm(armor.points[i] - image_points[i]);
  // auto error = SJTU_cost(image_points, armor.points, inclined);

  return error;
}

// 世界坐标到像素坐标的转换
std::vector<cv::Point2f> Solver::world2pixel(const std::vector<cv::Point3f> & worldPoints)
{
  Eigen::Matrix3d R_world2camera = R_camera2gimbal_.transpose() * R_gimbal2world_.transpose();
  Eigen::Vector3d t_world2camera = -R_camera2gimbal_.transpose() * t_camera2gimbal_;

  cv::Mat rvec;
  cv::Mat tvec;
  cv::eigen2cv(R_world2camera, rvec);
  cv::eigen2cv(t_world2camera, tvec);

  std::vector<cv::Point3f> valid_world_points;
  for (const auto & world_point : worldPoints) {
    Eigen::Vector3d world_point_eigen(world_point.x, world_point.y, world_point.z);
    Eigen::Vector3d camera_point = R_world2camera * world_point_eigen + t_world2camera;

    if (camera_point.z() > 0) {
      valid_world_points.push_back(world_point);
    }
  }
  // 如果没有有效点，返回空vector
  if (valid_world_points.empty()) {
    return std::vector<cv::Point2f>();
  }
  std::vector<cv::Point2f> pixelPoints;
  const cv::Mat dist = undistorted_input_ ? cv::Mat() : distort_coeffs_;
  cv::projectPoints(valid_world_points, rvec, tvec, camera_matrix_, dist, pixelPoints);
  return pixelPoints;
}
}  // namespace auto_aim