#ifndef AUTO_AIM__PLANNER_HPP
#define AUTO_AIM__PLANNER_HPP

#include <Eigen/Dense>
#include <array>
#include <list>
#include <mutex>
#include <optional>

#include "tasks/auto_aim/target.hpp"
#include "tinympc/tiny_api.hpp"

namespace auto_aim
{
constexpr double DT = 0.01;
constexpr int HALF_HORIZON = 50;
constexpr int HORIZON = HALF_HORIZON * 2;

using Trajectory = Eigen::Matrix<double, 4, HORIZON>;  // yaw, yaw_vel, pitch, pitch_vel

struct Plan
{
  bool control;
  bool fire;
  float target_yaw;
  float target_pitch;
  float yaw;
  float yaw_vel;
  float yaw_acc;
  float pitch;
  float pitch_vel;
  float pitch_acc;
  bool center_aim = false;
  bool skip_plate = false;
  bool in_pre_fire = false;
  float fire_traj_err_yaw = 0.0f;
};

class Planner
{
public:
  Eigen::Vector4d debug_xyza = Eigen::Vector4d::Zero();
  Eigen::Vector4d get_debug_xyza() const
  {
    std::lock_guard<std::mutex> lk(debug_mtx_);
    return debug_xyza;
  }
  Planner(const std::string & config_path);
  ~Planner();

  Planner(const Planner &) = delete;
  Planner & operator=(const Planner &) = delete;

  Plan plan(Target target, double bullet_speed);
  Plan plan(std::optional<Target> target, double bullet_speed);

private:
  Plan plan_impl(const Target & target, double bullet_speed, double dt_future);

  double yaw_offset_ = 0.0;
  double pitch_offset_ = 0.0;
  double muzzle_height_ = 0.0;
  double default_bullet_speed_ = 25.0;
  bool force_default_bullet_speed_ = false;
  double fire_thresh_ = 0.012;
  double fire_delay_time_ = 0.05;
  int shoot_offset_ = 2;
  double fire_pre_time_ = 0.0;
  int pre_offset_ = 0;
  double low_speed_delay_time_ = 0.100;
  double high_speed_delay_time_ = 0.090;
  double decision_speed_ = 7.0;
  double center_aim_speed_ = 6.0;
  double center_aim_fire_rad_ = 24.0 / 57.3;
  double skip_plate_speed_ = 0.0;
  double skip_plate_span_rad_ = 46.0 / 57.2957795;
  double plate_switch_bias_rad_ = 0.0;
  double yaw_friction_comp_rad_ = 0.0;
  double max_yaw_acc_ = 35.0;
  double max_pitch_acc_ = 50.0;
  bool has_prev_yaw0_ = false;
  double prev_yaw0_ = 0.0;
  int locked_plate_id_ = -1;
  bool center_aim_mode_ = false;
  bool skip_plate_mode_ = false;
  int skip_parity_ = -1;
  mutable std::mutex debug_mtx_;

  TinySolver * yaw_solver_ = nullptr;
  TinySolver * pitch_solver_ = nullptr;

  void setup_yaw_solver(const std::string & config_path);
  void setup_pitch_solver(const std::string & config_path);
  static void reset_solver(TinySolver * solver);
  static void free_solver(TinySolver *& solver);

  Eigen::Matrix<double, 2, 1> aim_state(
    const Eigen::VectorXd & x, int armor_num, double bullet_speed,
    Eigen::Vector4d * out_xyza = nullptr, int * out_id = nullptr, int preferred_id = -1) const;
  Eigen::Matrix<double, 2, 1> aim_center_state(
    const Eigen::VectorXd & x, int armor_num, double bullet_speed,
    Eigen::Vector4d * out_xyza = nullptr) const;
  Eigen::Matrix<double, 2, 1> aim_skip_state(
    const Eigen::VectorXd & x, double bullet_speed, int parity,
    Eigen::Vector4d * out_xyza = nullptr, int * out_id = nullptr) const;
  Trajectory get_trajectory(
    const Eigen::VectorXd & x0, int armor_num, double yaw0, double bullet_speed,
    int hit_id = -1, bool center_aim = false, bool skip_plate = false, int skip_parity = 0,
    std::array<int, HORIZON> * out_ids = nullptr);
};

}  // namespace auto_aim

#endif  // AUTO_AIM__PLANNER_HPP