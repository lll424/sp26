#ifndef AUTO_AIM__SOLVER_HPP
#define AUTO_AIM__SOLVER_HPP

#include <Eigen/Dense>  // 必须在opencv2/core/eigen.hpp上面
#include <Eigen/Geometry>
#include <opencv2/core/eigen.hpp>
#include <optional>
#include <vector>

#include "armor.hpp"

namespace auto_aim
{
class Solver
{
public:
  explicit Solver(const std::string & config_path);

  Eigen::Matrix3d R_gimbal2world() const;

  void set_R_gimbal2world(const Eigen::Quaterniond & q);

  void set_undistorted_input(bool undistorted) { undistorted_input_ = undistorted; }

  void solve(Armor & armor, std::optional<double> yaw_prior = std::nullopt) const;

  void solve(Armor & armor, const std::vector<Eigen::Vector4d> & predicted_armors) const;

  std::vector<cv::Point2f> reproject_armor(
    const Eigen::Vector3d & xyz_in_world, double yaw, ArmorType type, ArmorName name) const;

  double oupost_reprojection_error(Armor armor, const double & picth);

  std::vector<cv::Point2f> world2pixel(const std::vector<cv::Point3f> & worldPoints);

private:
  cv::Mat camera_matrix_;
  cv::Mat distort_coeffs_;
  double fx_ = 0.0, fy_ = 0.0, cx_ = 0.0, cy_ = 0.0;
  double k1_ = 0.0, k2_ = 0.0, p1_ = 0.0, p2_ = 0.0, k3_ = 0.0;
  bool undistorted_input_ = false;
  Eigen::Matrix3d R_gimbal2imubody_;
  Eigen::Matrix3d R_camera2gimbal_;
  Eigen::Vector3d t_camera2gimbal_;
  Eigen::Matrix3d R_gimbal2world_;

  void apply_direct_pose(Armor & armor) const;

  cv::Point2f project_point_fast(const Eigen::Vector3d & p_cam) const;
  double reprojection_error_fast(
    const Armor & armor, const Eigen::Matrix3d & R_world2cam, const Eigen::Vector3d & t_cam,
    double half_w, double half_h, double sp, double cp, double yaw) const;

  void solve_pnp(Armor & armor) const;

  void optimize_yaw(Armor & armor, std::optional<double> yaw_prior) const;

  double armor_reprojection_error(const Armor & armor, double yaw, const double & inclined) const;
  double SJTU_cost(
    const std::vector<cv::Point2f> & cv_refs, const std::vector<cv::Point2f> & cv_pts,
    const double & inclined) const;
};

}  // namespace auto_aim

#endif  // AUTO_AIM__SOLVER_HPP