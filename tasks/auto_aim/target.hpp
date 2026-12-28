#ifndef AUTO_AIM__TARGET_HPP
#define AUTO_AIM__TARGET_HPP

#include <Eigen/Dense>
#include <array>
#include <chrono>
#include <optional>
#include <queue>
#include <string>
#include <vector>

#include "armor.hpp"
#include "tools/extended_kalman_filter.hpp"

namespace auto_aim
{

class Target
{
public:
  ArmorName name = ArmorName::not_armor;
  ArmorType armor_type = ArmorType::small;
  ArmorPriority priority = ArmorPriority::fifth;
  bool jumped = false;
  int last_id = 0;  // debug only

  Target() = default;
  Target(
    const Armor & armor, std::chrono::steady_clock::time_point t, double radius, int armor_num,
    Eigen::VectorXd P0_dig);
  Target(
    const Armor & armor, std::chrono::steady_clock::time_point t,
    const std::vector<double> & candidate_radii, int armor_num, Eigen::VectorXd P0_dig);
  Target(double x, double vyaw, double radius, double h);

  void predict(std::chrono::steady_clock::time_point t);
  void predict(double dt);
  bool update(const Armor & armor);
  bool update_batch(const std::vector<Armor> & armors);

  Eigen::VectorXd ekf_x() const;
  const tools::ExtendedKalmanFilter & ekf() const;
  std::vector<Eigen::Vector4d> armor_xyza_list() const;
  int armor_num() const { return armor_num_; }
  std::chrono::steady_clock::time_point last_time() const { return t_; }
  bool is_converged() const { return is_converged_; }

  bool diverged() const;

  bool convergened();

  bool isinit = false;

  bool checkinit();

private:
  struct RadiusModel
  {
    tools::ExtendedKalmanFilter ekf;
    double base_radius = 0.28;
    double weight = 1.0;
    double g_pos = 1.0;       // 通道解耦平动过程噪声自适应倍率
    double g_rot = 1.0;       // 通道解耦旋转过程噪声自适应倍率
    double geom_gamma = 1.0;  // 最近一次更新使用的刚体几何增益阻尼系数
    int last_id = 0;
    int update_count = 0;
    int reject_streak = 0;  // 连续被拒收的次数，用于触发软吸收防死锁
    bool jumped = false;
    bool alive = true;
  };

  int armor_num_ = 4;
  int switch_count_ = 0;
  int update_count_ = 0;

  bool is_switch_ = false, is_converged_ = false;

  tools::ExtendedKalmanFilter ekf_;
  double g_pos_ = 1.0;
  double g_rot_ = 1.0;
  int single_reject_streak_ = 0;
  std::vector<RadiusModel> models_;  // 非空时启用多半径 IMM（适配不同尺寸敌车）
  size_t best_model_idx_ = 0;
  bool r_locked_ = false;
  int r_stable_count_ = 0;
  int r_unlock_streak_ = 0;
  double r_anchor_ = 0.0;
  double r2_anchor_ = 0.0;
  double h_anchor_ = 0.0;
  double locked_r_ = 0.0;
  double locked_l_ = 0.0;
  double locked_h_ = 0.0;
  std::chrono::steady_clock::time_point t_;

  bool update_single_model_batch(
    RadiusModel & model, const std::vector<Armor> & armors,
    const std::array<double, 2> & shared_yaw_scales, int max_m_vis, bool lock_this_model,
    double & log_likelihood);
  void fuse_models();
  bool is_state_valid(const Eigen::VectorXd & x) const;
  bool pass_assoc_gate(
    const Eigen::VectorXd & x, const Armor & armor, int id, int update_count) const;
  int match_armor_id(const Eigen::VectorXd & x, const Armor & armor) const;
  std::array<int, 2> match_two_armor_ids(
    const Eigen::VectorXd & x, const Armor & a0, const Armor & a1) const;
  std::vector<Eigen::Vector4d> armor_xyza_list_for(const Eigen::VectorXd & x) const;

  Eigen::Vector3d h_armor_xyz(const Eigen::VectorXd & x, int id) const;
  Eigen::MatrixXd h_jacobian(const Eigen::VectorXd & x, int id) const;
};

}  // namespace auto_aim

#endif  // AUTO_AIM__TARGET_HPP