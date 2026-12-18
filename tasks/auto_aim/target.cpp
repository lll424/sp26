#include "target.hpp"

#include <algorithm>
#include <cmath>
#include <numeric>

#include "tools/logger.hpp"
#include "tools/math_tools.hpp"

namespace auto_aim
{
namespace
{
// 防止夹角求和出现异常值
Eigen::VectorXd ekf_x_add(const Eigen::VectorXd & a, const Eigen::VectorXd & b)
{
  Eigen::VectorXd c = a + b;
  c[6] = tools::limit_rad(c[6]);
  return c;
}

tools::ExtendedKalmanFilter make_armor_ekf(
  const Armor & armor, double radius, const Eigen::VectorXd & P0_dig)
{
  const Eigen::VectorXd & xyz = armor.xyz_in_world;
  const Eigen::VectorXd & ypr = armor.ypr_in_world;

  const double center_x = xyz[0] + radius * std::cos(ypr[0]);
  const double center_y = xyz[1] + radius * std::sin(ypr[0]);
  const double center_z = xyz[2];

  // x vx y vy z vz a w r l h
  // a: angle, w: angular velocity, l: r2 - r1, h: z2 - z1
  Eigen::VectorXd x0{{center_x, 0, center_y, 0, center_z, 0, ypr[0], 0, radius, 0, 0}};
  Eigen::MatrixXd P0 = P0_dig.asDiagonal();
  return tools::ExtendedKalmanFilter(x0, P0, ekf_x_add);
}
}  // namespace

Target::Target(
  const Armor & armor, std::chrono::steady_clock::time_point t, double radius, int armor_num,
  Eigen::VectorXd P0_dig)
: name(armor.name),
  armor_type(armor.type),
  jumped(false),
  last_id(0),
  update_count_(0),
  armor_num_(armor_num),
  t_(t),
  is_switch_(false),
  is_converged_(false),
  switch_count_(0)
{
  priority = armor.priority;
  ekf_ = make_armor_ekf(armor, radius, P0_dig);
}

Target::Target(
  const Armor & armor, std::chrono::steady_clock::time_point t,
  const std::vector<double> & candidate_radii, int armor_num, Eigen::VectorXd P0_dig)
: name(armor.name),
  armor_type(armor.type),
  jumped(false),
  last_id(0),
  update_count_(0),
  armor_num_(armor_num),
  t_(t),
  is_switch_(false),
  is_converged_(false),
  switch_count_(0)
{
  priority = armor.priority;
  if (candidate_radii.size() <= 1) {
    const double r = candidate_radii.empty() ? 0.28 : candidate_radii.front();
    ekf_ = make_armor_ekf(armor, r, P0_dig);
    return;
  }

  models_.reserve(candidate_radii.size());
  const double init_w = 1.0 / static_cast<double>(candidate_radii.size());
  for (double r : candidate_radii) {
    RadiusModel m;
    m.ekf = make_armor_ekf(armor, r, P0_dig);
    m.base_radius = r;
    m.weight = init_w;
    m.last_id = 0;
    m.update_count = 0;
    m.jumped = false;
    m.alive = true;
    models_.push_back(std::move(m));
  }

  // 默认把中间半径档位作为初始展示参考，待双板/切板后由似然自动收敛到真实半径
  best_model_idx_ = models_.size() / 2;
  ekf_ = models_[best_model_idx_].ekf;
  fuse_models();
}

Target::Target(double x, double vyaw, double radius, double h) : armor_num_(4)
{
  Eigen::VectorXd x0{{x, 0, 0, 0, 0, 0, 0, vyaw, radius, 0, h}};
  Eigen::VectorXd P0_dig{{0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0}};
  Eigen::MatrixXd P0 = P0_dig.asDiagonal();

  // 防止夹角求和出现异常值
  auto x_add = [](const Eigen::VectorXd & a, const Eigen::VectorXd & b) -> Eigen::VectorXd {
    Eigen::VectorXd c = a + b;
    c[6] = tools::limit_rad(c[6]);
    return c;
  };

  ekf_ = tools::ExtendedKalmanFilter(x0, P0, x_add);  //初始化滤波器（预测量、预测量协方差）
}

void Target::predict(std::chrono::steady_clock::time_point t)
{
  auto dt = tools::delta_time(t, t_);
  predict(dt);
  t_ = t;
}

void Target::predict(double dt)
{
  if (dt <= 0.0) {
    ekf_.data["dt"] = dt;
    return;
  }

  // 状态转移矩阵
  // clang-format off
  Eigen::MatrixXd F{
    {1, dt,  0,  0,  0,  0,  0,  0,  0,  0,  0},
    {0,  1,  0,  0,  0,  0,  0,  0,  0,  0,  0},
    {0,  0,  1, dt,  0,  0,  0,  0,  0,  0,  0},
    {0,  0,  0,  1,  0,  0,  0,  0,  0,  0,  0},
    {0,  0,  0,  0,  1, dt,  0,  0,  0,  0,  0},
    {0,  0,  0,  0,  0,  1,  0,  0,  0,  0,  0},
    {0,  0,  0,  0,  0,  0,  1, dt,  0,  0,  0},
    {0,  0,  0,  0,  0,  0,  0,  1,  0,  0,  0},
    {0,  0,  0,  0,  0,  0,  0,  0,  1,  0,  0},
    {0,  0,  0,  0,  0,  0,  0,  0,  0,  1,  0},
    {0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  1}
  };
  // clang-format on

  // Continuous White Noise Acceleration (CWNA) 模型：
  // 单位时间累积速度方差 = q（与帧率 dt 无关），避免换相机/帧率波动导致滤波器性能漂移。
  // 同时将竖直轴 q_z 从水平轴 q_xy 拆出：地面机器人水平机动强，但竖直方向几乎不加速，
  // 独立收紧 q_z 可从源头抑制 vz 噪声尖峰。
  double q_xy, q_z, q_w;
  if (name == ArmorName::outpost) {
    q_xy = 0.2;   // 前哨站水平静止，仅留少量漂移余量
    q_z = 0.05;   // 前哨站竖直静止
    q_w = 0.02;   // 前哨站近似匀速旋转
  } else {
    q_xy = 8.0;   // 水平加速度谱密度 (m²/s³)，0.3s 内可跟上 ~3 m/s 急变向
    q_z = 1.0;    // 竖直加速度谱密度 (m²/s³)，比水平小 8 倍，兼顾上下坡与抑抖
    q_w = 3.0;    // 角加速度谱密度 (rad²/s³)，兼顾静止平滑与旋转启停响应
  }
  const double a = dt * dt * dt / 3.0;
  const double b = dt * dt / 2.0;
  const double c = dt;
  // 预测过程噪声协方差
  // clang-format off
  Eigen::MatrixXd Q{
    {a * q_xy, b * q_xy,        0,        0,       0,       0,       0,       0, 0, 0, 0},
    {b * q_xy, c * q_xy,        0,        0,       0,       0,       0,       0, 0, 0, 0},
    {       0,        0, a * q_xy, b * q_xy,       0,       0,       0,       0, 0, 0, 0},
    {       0,        0, b * q_xy, c * q_xy,       0,       0,       0,       0, 0, 0, 0},
    {       0,        0,        0,        0, a * q_z, b * q_z,       0,       0, 0, 0, 0},
    {       0,        0,        0,        0, b * q_z, c * q_z,       0,       0, 0, 0, 0},
    {       0,        0,        0,        0,       0,       0, a * q_w, b * q_w, 0, 0, 0},
    {       0,        0,        0,        0,       0,       0, b * q_w, c * q_w, 0, 0, 0},
    {       0,        0,        0,        0,       0,       0,       0,       0, 0, 0, 0},
    {       0,        0,        0,        0,       0,       0,       0,       0, 0, 0, 0},
    {       0,        0,        0,        0,       0,       0,       0,       0, 0, 0, 0}
  };
  // clang-format on

  // 防止夹角求和出现异常值
  auto f = [&](const Eigen::VectorXd & x) -> Eigen::VectorXd {
    Eigen::VectorXd x_prior = F * x;
    x_prior[6] = tools::limit_rad(x_prior[6]);
    return x_prior;
  };

  // 前哨站转速特判
  if (models_.empty()) {
    if (this->convergened() && this->name == ArmorName::outpost && std::abs(this->ekf_.x[7]) > 2)
      this->ekf_.x[7] = this->ekf_.x[7] > 0 ? 2.51 : -2.51;

    ekf_.predict(F, Q, f);
    ekf_.data["dt"] = dt;
    return;
  }

  // 多半径 IMM：同步预测所有存活子模型，再合成当前融合状态
  for (auto & m : models_) {
    if (!m.alive) continue;
    m.ekf.predict(F, Q, f);
    m.ekf.data["dt"] = dt;
  }
  fuse_models();
  ekf_.data["dt"] = dt;
}

int Target::match_armor_id(const Eigen::VectorXd & x, const Armor & armor) const
{
  int id = 0;  // 必须初始化：下面的循环在极端情况下可能一次都不赋值
  double min_angle_error = 1e10;
  const std::vector<Eigen::Vector4d> xyza_list = armor_xyza_list_for(x);

  std::vector<std::pair<Eigen::Vector4d, int>> xyza_i_list;
  xyza_i_list.reserve(armor_num_);
  for (int i = 0; i < armor_num_; i++) {
    xyza_i_list.push_back({xyza_list[i], i});
  }

  std::sort(
    xyza_i_list.begin(), xyza_i_list.end(),
    [](const std::pair<Eigen::Vector4d, int> & a, const std::pair<Eigen::Vector4d, int> & b) {
      Eigen::Vector3d ypd1 = tools::xyz2ypd(a.first.head(3));
      Eigen::Vector3d ypd2 = tools::xyz2ypd(b.first.head(3));
      return ypd1[2] < ypd2[2];
    });

  // 取前 min(3, armor_num_) 个 distance 最小的装甲板
  const int candidate_num = std::min(3, static_cast<int>(xyza_i_list.size()));
  for (int i = 0; i < candidate_num; i++) {
    const auto & xyza = xyza_i_list[i].first;
    Eigen::Vector3d ypd = tools::xyz2ypd(xyza.head(3));
    const double angle_error = std::abs(tools::limit_rad(armor.ypr_in_world[0] - xyza[3])) +
                               std::abs(tools::limit_rad(armor.ypd_in_world[0] - ypd[0]));

    if (angle_error < min_angle_error) {
      id = xyza_i_list[i].second;
      min_angle_error = angle_error;
    }
  }
  return id;
}

bool Target::update_single_model(
  RadiusModel & model, const Armor & armor, double & log_likelihood)
{
  constexpr double kMaxNisForLikelihood = 35.0;
  constexpr double kLikelihoodScale = 0.5;  // 单帧对数似然温和阻尼，防止单帧 PnP 翻支瞬间打翻已锁定的权重
  constexpr double kRadiusHalfSpan = 0.05;  // 每个子模型守住各自半径档位 ±5cm，防止塌陷重叠

  const int id = match_armor_id(model.ekf.x, armor);
  const auto xyza_list = armor_xyza_list_for(model.ekf.x);

  // 关联门限：拦截明显离谱的误检或与该半径假设严重不符的观测
  if (model.update_count > 0) {
    const auto & matched_xyza = xyza_list[id];
    const Eigen::Vector3d matched_ypd = tools::xyz2ypd(matched_xyza.head<3>());
    const double yaw_err = std::abs(tools::limit_rad(armor.ypd_in_world[0] - matched_ypd[0]));
    const double pitch_err = std::abs(tools::limit_rad(armor.ypd_in_world[1] - matched_ypd[1]));
    const double pos_err = (armor.xyz_in_world - matched_xyza.head<3>()).norm();
    if (yaw_err > 0.35 || pitch_err > 0.35 || pos_err > 1.2) {
      log_likelihood = -0.5 * kLikelihoodScale * kMaxNisForLikelihood;
      model.reject_streak++;
      return false;
    }
  }

  Eigen::MatrixXd H = h_jacobian(model.ekf.x, id);

  const Eigen::VectorXd & ypd = armor.ypd_in_world;
  const Eigen::VectorXd & ypr = armor.ypr_in_world;
  const double dist = std::max(ypd[2], 0.5);
  const double delta_angle = std::abs(tools::limit_rad(ypr[0] - ypd[0]));
  const double cos_delta = std::max(std::cos(delta_angle), 0.3);
  const double sigma_dist = 0.008 * dist * dist / cos_delta + 0.015;
  const double sigma_angle = 0.05 + 0.015 * dist + 0.05 * delta_angle;
  Eigen::VectorXd R_dig{{1e-4, 1e-4, sigma_dist * sigma_dist, sigma_angle * sigma_angle}};
  Eigen::MatrixXd R = R_dig.asDiagonal();

  auto h = [&](const Eigen::VectorXd & x) -> Eigen::Vector4d {
    Eigen::VectorXd xyz = h_armor_xyz(x, id);
    Eigen::VectorXd pred_ypd = tools::xyz2ypd(xyz);
    const double angle = tools::limit_rad(x[6] + id * 2 * CV_PI / armor_num_);
    return {pred_ypd[0], pred_ypd[1], pred_ypd[2], angle};
  };

  auto z_subtract = [](const Eigen::VectorXd & a, const Eigen::VectorXd & b) -> Eigen::VectorXd {
    Eigen::VectorXd c = a - b;
    c[0] = tools::limit_rad(c[0]);
    c[1] = tools::limit_rad(c[1]);
    c[3] = tools::limit_rad(c[3]);
    return c;
  };

  Eigen::VectorXd z{{ypd[0], ypd[1], ypd[2], ypr[0]}};
  model.ekf.data["z_yaw"] = z[0];
  model.ekf.data["z_pitch"] = z[1];
  model.ekf.data["z_dist"] = z[2];
  model.ekf.data["z_angle"] = z[3];

  // 防止「连续拒收死循环」同时防住单帧极端翻支：
  //   - 首帧大残差（reject_streak == 0）：由 nis_gate=25 严格拦截（挡住单帧 PnP 翻支/野值，包括误跳槽位）；
  //   - 若已连续被拒收（reject_streak >= 1），说明真实目标确已偏离预测，
  //     改用 Robust R 软吸收（R *= 4.0 且门限放宽至 60），把状态温和拉回，杜绝连续 15 帧饿死成 lost。
  const bool soft_recover = (model.reject_streak >= 1);
  if (soft_recover) {
    R *= 4.0;
  }
  const double nis_gate = (model.update_count >= 5) ? (soft_recover ? 60.0 : 25.0) : 0.0;

  model.ekf.update(z, H, R, h, z_subtract, nis_gate);

  const double raw_nis =
    std::isfinite(model.ekf.last_nis) ? std::max(0.0, model.ekf.last_nis) : kMaxNisForLikelihood;
  const double eff_nis = std::min(raw_nis, kMaxNisForLikelihood);
  log_likelihood = -0.5 * kLikelihoodScale * (eff_nis + model.ekf.last_log_det_s);

  if (model.ekf.last_update_rejected) {
    model.reject_streak++;
    return false;
  }

  model.reject_streak = 0;

  // 半径软护栏：限制每个子模型在各自半径档位 ±5cm 内微调，保证多档网格完整覆盖 [0.13, 0.47]m
  const double r_min = std::max(0.12, model.base_radius - kRadiusHalfSpan);
  const double r_max = std::min(0.52, model.base_radius + kRadiusHalfSpan);
  model.ekf.x[8] = std::clamp(model.ekf.x[8], r_min, r_max);
  const double r2 = std::clamp(model.ekf.x[8] + model.ekf.x[9], 0.12, 0.52);
  model.ekf.x[9] = r2 - model.ekf.x[8];

  if (!is_state_valid(model.ekf.x)) {
    model.alive = false;
    model.weight = 0.0;
    return false;
  }

  if (id != 0) model.jumped = true;
  model.last_id = id;
  model.update_count++;
  return true;
}

void Target::fuse_models()
{
  if (models_.empty()) return;

  // 1. 找出权重最高的存活子模型
  size_t best_idx = models_.size();
  double best_w = -1.0;
  for (size_t i = 0; i < models_.size(); ++i) {
    if (!models_[i].alive || !is_state_valid(models_[i].ekf.x)) continue;
    if (models_[i].weight > best_w) {
      best_w = models_[i].weight;
      best_idx = i;
    }
  }
  if (best_idx == models_.size()) return;  // 全部发散，由 diverged() 接管

  best_model_idx_ = best_idx;
  const auto & best = models_[best_model_idx_];

  // 2. 同步最优模型的监控数据与离散标志，防止错误半径模型的 NIS 误触发 Bad Converge
  last_id = best.last_id;
  jumped = best.jumped;
  ekf_.data = best.ekf.data;
  ekf_.recent_nis_failures = best.ekf.recent_nis_failures;
  ekf_.last_nis = best.ekf.last_nis;
  ekf_.last_log_det_s = best.ekf.last_log_det_s;
  ekf_.last_update_rejected = best.ekf.last_update_rejected;
  ekf_.data["imm_best_r"] = best.ekf.x[8];
  ekf_.data["imm_best_w"] = best.weight;

  // 3. 相位一致加权融合：仅融合与最优模型 0 号板角度差 < 30° 的存活模型，
  //    角度用圆周加权平均（atan2），既能平滑连续插值半径 r，又杜绝 90° 相位混叠鬼影。
  constexpr double kPhaseAgreeRad = 30.0 * CV_PI / 180.0;
  const double best_a = best.ekf.x[6];

  Eigen::VectorXd fused_x = Eigen::VectorXd::Zero(best.ekf.x.size());
  double w_sum = 0.0;
  double sin_sum = 0.0;
  double cos_sum = 0.0;

  for (const auto & m : models_) {
    if (!m.alive || !is_state_valid(m.ekf.x) || m.weight <= 0.0) continue;
    if (std::abs(tools::limit_rad(m.ekf.x[6] - best_a)) > kPhaseAgreeRad) continue;
    fused_x += m.weight * m.ekf.x;
    sin_sum += m.weight * std::sin(m.ekf.x[6]);
    cos_sum += m.weight * std::cos(m.ekf.x[6]);
    w_sum += m.weight;
  }

  if (w_sum > 1e-12) {
    fused_x /= w_sum;
    fused_x[6] = std::atan2(sin_sum, cos_sum);
    ekf_.x = fused_x;
  } else {
    ekf_.x = best.ekf.x;
  }
  ekf_.P = best.ekf.P;
}

bool Target::update(const Armor & armor)
{
  if (!models_.empty()) {
    // 1. 统计存活模型，并对先验权重做弱马尔可夫扩散（防止早期单板噪声把真半径模型饿死）
    std::vector<size_t> alive_indices;
    alive_indices.reserve(models_.size());
    for (size_t i = 0; i < models_.size(); ++i) {
      if (models_[i].alive) alive_indices.push_back(i);
    }
    if (alive_indices.empty()) return false;

    const size_t n_alive = alive_indices.size();
    std::vector<double> prior_w(models_.size(), 0.0);
    if (n_alive == 1) {
      prior_w[alive_indices[0]] = 1.0;
    } else {
      // 敌车物理半径恒定：用极小遗忘率 0.3%/帧 保持已锁定的半径权重不回退，同时仍允许后续翻盘
      constexpr double kStayProb = 0.997;
      const double spread_prob = (1.0 - kStayProb) / static_cast<double>(n_alive - 1);
      double total_old = 0.0;
      for (size_t idx : alive_indices) total_old += std::max(0.0, models_[idx].weight);
      for (size_t idx : alive_indices) {
        const double w_old = (total_old > 1e-12) ? (models_[idx].weight / total_old)
                                                 : (1.0 / static_cast<double>(n_alive));
        prior_w[idx] = kStayProb * w_old + spread_prob * (1.0 - w_old);
      }
    }

    // 2. 并行用当前帧观测更新所有存活半径子模型
    std::vector<double> log_ll(models_.size(), -1e9);
    bool any_accepted = false;
    for (size_t idx : alive_indices) {
      if (update_single_model(models_[idx], armor, log_ll[idx])) {
        any_accepted = true;
      }
    }

    // 全部子模型均拒收（纯误检或离群脏帧），不更新权重
    if (!any_accepted) return false;

    // 3. 对数域 Log-Sum-Exp 更新后验权重 + 最小存活概率保底
    constexpr double kMinWeight = 0.002;
    double max_log_post = -1e30;
    std::vector<double> log_post(models_.size(), -1e30);
    for (size_t idx : alive_indices) {
      if (!models_[idx].alive) continue;
      log_post[idx] = std::log(std::max(prior_w[idx], 1e-9)) + log_ll[idx];
      if (log_post[idx] > max_log_post) max_log_post = log_post[idx];
    }

    double sum_w = 0.0;
    for (size_t idx : alive_indices) {
      if (!models_[idx].alive) {
        models_[idx].weight = 0.0;
        continue;
      }
      models_[idx].weight = std::exp(std::max(log_post[idx] - max_log_post, -60.0));
      sum_w += models_[idx].weight;
    }

    if (sum_w > 1e-12) {
      double clamped_sum = 0.0;
      for (size_t idx : alive_indices) {
        if (!models_[idx].alive) continue;
        models_[idx].weight = std::max(models_[idx].weight / sum_w, kMinWeight);
        clamped_sum += models_[idx].weight;
      }
      for (size_t idx : alive_indices) {
        if (!models_[idx].alive) continue;
        models_[idx].weight /= clamped_sum;
      }
    }

    const int prev_id = last_id;
    fuse_models();

    is_switch_ = (last_id != prev_id);
    if (is_switch_) switch_count_++;
    update_count_++;
    return true;
  }

  // 单模型路径（前哨站 / 基地 / 平衡步兵 / single_armor_test）
  const int id = match_armor_id(ekf_.x, armor);
  const std::vector<Eigen::Vector4d> xyza_list = armor_xyza_list();

  // 关联门限：拦截明显离谱的误检或同编号他车，避免单帧把 EKF 速度拽飞
  if (update_count_ > 0) {
    const auto & matched_xyza = xyza_list[id];
    const Eigen::Vector3d matched_ypd = tools::xyz2ypd(matched_xyza.head<3>());
    const double yaw_err = std::abs(tools::limit_rad(armor.ypd_in_world[0] - matched_ypd[0]));
    const double pitch_err = std::abs(tools::limit_rad(armor.ypd_in_world[1] - matched_ypd[1]));
    const double pos_err = (armor.xyz_in_world - matched_xyza.head<3>()).norm();
    if (yaw_err > 0.35 || pitch_err > 0.35 || pos_err > 1.2) {
      tools::logger()->debug(
        "[Target] Reject outlier armor: yaw_err={:.3f}, pitch_err={:.3f}, pos_err={:.3f}",
        yaw_err, pitch_err, pos_err);
      return false;
    }
  }

  if (!update_ypda(armor, id)) return false;

  if (id != 0) jumped = true;

  if (id != last_id) {
    is_switch_ = true;
  } else {
    is_switch_ = false;
  }

  if (is_switch_) switch_count_++;

  last_id = id;
  update_count_++;

  return true;
}

bool Target::update_ypda(const Armor & armor, int id)
{
  //观测jacobi
  Eigen::MatrixXd H = h_jacobian(ekf_.x, id);

  // 随距离与装甲板倾角自适应的观测噪声方差 R：
  //   - yaw/pitch：兼顾近距像素精度与动态云台 IMU/时间同步误差（σ=0.01 rad ≈ 0.57°）
  //   - dist：单目 PnP 测距误差 σ_d ∝ d² / cos(δ)，2m 正对 σ≈0.047m，4m σ≈0.15~0.20m，6m σ≈0.3~0.4m
  //   - angle：平面 PnP 转角噪声随距离与倾角增大，2m 正对 σ≈0.08rad(4.6°)，5m 斜视 σ≈0.18rad(10°)
  const Eigen::VectorXd & ypd = armor.ypd_in_world;
  const Eigen::VectorXd & ypr = armor.ypr_in_world;
  const double dist = std::max(ypd[2], 0.5);
  const double delta_angle = std::abs(tools::limit_rad(ypr[0] - ypd[0]));
  const double cos_delta = std::max(std::cos(delta_angle), 0.3);
  const double sigma_dist = 0.008 * dist * dist / cos_delta + 0.015;
  const double sigma_angle = 0.05 + 0.015 * dist + 0.05 * delta_angle;
  Eigen::VectorXd R_dig{{1e-4, 1e-4, sigma_dist * sigma_dist, sigma_angle * sigma_angle}};

  //测量过程噪声偏差的方差
  Eigen::MatrixXd R = R_dig.asDiagonal();

  // 定义非线性转换函数h: x -> z
  auto h = [&](const Eigen::VectorXd & x) -> Eigen::Vector4d {
    Eigen::VectorXd xyz = h_armor_xyz(x, id);
    Eigen::VectorXd ypd = tools::xyz2ypd(xyz);
    auto angle = tools::limit_rad(x[6] + id * 2 * CV_PI / armor_num_);
    return {ypd[0], ypd[1], ypd[2], angle};
  };

  // 防止夹角求差出现异常值
  auto z_subtract = [](const Eigen::VectorXd & a, const Eigen::VectorXd & b) -> Eigen::VectorXd {
    Eigen::VectorXd c = a - b;
    c[0] = tools::limit_rad(c[0]);
    c[1] = tools::limit_rad(c[1]);
    c[3] = tools::limit_rad(c[3]);
    return c;
  };

  Eigen::VectorXd z{{ypd[0], ypd[1], ypd[2], ypr[0]}};  //获得观测量

  // 记录原始观测，供离线标定 R 使用
  // 注意：这里必须是 z 本身，不能用 ekf_.x（已被滤波平滑，会低估噪声）
  ekf_.data["z_yaw"] = z[0];
  ekf_.data["z_pitch"] = z[1];
  ekf_.data["z_dist"] = z[2];
  ekf_.data["z_angle"] = z[3];

  // 稳定跟踪后启用单帧 NIS 门控（χ²(4) 99.995% ≈ 25），拒收极度离群的脏观测
  const double nis_gate = (update_count_ >= 5) ? 25.0 : 0.0;
  ekf_.update(z, H, R, h, z_subtract, nis_gate);
  return !ekf_.last_update_rejected;
}

Eigen::VectorXd Target::ekf_x() const { return ekf_.x; }

const tools::ExtendedKalmanFilter & Target::ekf() const { return ekf_; }

std::vector<Eigen::Vector4d> Target::armor_xyza_list_for(const Eigen::VectorXd & x) const
{
  std::vector<Eigen::Vector4d> _armor_xyza_list;
  _armor_xyza_list.reserve(armor_num_);

  for (int i = 0; i < armor_num_; i++) {
    auto angle = tools::limit_rad(x[6] + i * 2 * CV_PI / armor_num_);
    Eigen::Vector3d xyz = h_armor_xyz(x, i);
    _armor_xyza_list.push_back({xyz[0], xyz[1], xyz[2], angle});
  }
  return _armor_xyza_list;
}

std::vector<Eigen::Vector4d> Target::armor_xyza_list() const
{
  return armor_xyza_list_for(ekf_.x);
}

bool Target::is_state_valid(const Eigen::VectorXd & x) const
{
  const bool finite_ok = x.allFinite();
  const bool r_ok = x[8] > 0.05 && x[8] < 0.55;
  const bool l_ok = x[8] + x[9] > 0.05 && x[8] + x[9] < 0.55;
  const bool v_ok = std::hypot(x[1], x[3]) < 8.0 && std::abs(x[5]) < 4.0;
  const bool w_ok = std::abs(x[7]) < 25.0;
  return finite_ok && r_ok && l_ok && v_ok && w_ok;
}

bool Target::diverged() const
{
  if (!models_.empty()) {
    bool any_alive = false;
    for (const auto & m : models_) {
      if (m.alive && is_state_valid(m.ekf.x)) {
        any_alive = true;
        break;
      }
    }
    if (any_alive && is_state_valid(ekf_.x)) return false;

    tools::logger()->debug(
      "[Target] IMM all models diverged: r={:.3f}, l={:.3f}, v=({:.2f},{:.2f},{:.2f}), w={:.2f}",
      ekf_.x[8], ekf_.x[9], ekf_.x[1], ekf_.x[3], ekf_.x[5], ekf_.x[7]);
    return true;
  }

  if (is_state_valid(ekf_.x)) return false;

  tools::logger()->debug(
    "[Target] diverged: r={:.3f}, l={:.3f}, v=({:.2f},{:.2f},{:.2f}), w={:.2f}", ekf_.x[8],
    ekf_.x[9], ekf_.x[1], ekf_.x[3], ekf_.x[5], ekf_.x[7]);
  return true;
}

bool Target::convergened()
{
  if (this->name != ArmorName::outpost && update_count_ > 3 && !this->diverged()) {
    is_converged_ = true;
  }

  //前哨站特殊判断
  if (this->name == ArmorName::outpost && update_count_ > 10 && !this->diverged()) {
    is_converged_ = true;
  }

  return is_converged_;
}

// 计算出装甲板中心的坐标（考虑长短轴）
Eigen::Vector3d Target::h_armor_xyz(const Eigen::VectorXd & x, int id) const
{
  auto angle = tools::limit_rad(x[6] + id * 2 * CV_PI / armor_num_);
  auto use_l_h = (armor_num_ == 4) && (id == 1 || id == 3);

  auto r = (use_l_h) ? x[8] + x[9] : x[8];
  auto armor_x = x[0] - r * std::cos(angle);
  auto armor_y = x[2] - r * std::sin(angle);
  auto armor_z = (use_l_h) ? x[4] + x[10] : x[4];

  return {armor_x, armor_y, armor_z};
}

Eigen::MatrixXd Target::h_jacobian(const Eigen::VectorXd & x, int id) const
{
  auto angle = tools::limit_rad(x[6] + id * 2 * CV_PI / armor_num_);
  auto use_l_h = (armor_num_ == 4) && (id == 1 || id == 3);

  auto r = (use_l_h) ? x[8] + x[9] : x[8];
  auto dx_da = r * std::sin(angle);
  auto dy_da = -r * std::cos(angle);

  auto dx_dr = -std::cos(angle);
  auto dy_dr = -std::sin(angle);
  auto dx_dl = (use_l_h) ? -std::cos(angle) : 0.0;
  auto dy_dl = (use_l_h) ? -std::sin(angle) : 0.0;

  auto dz_dh = (use_l_h) ? 1.0 : 0.0;

  // clang-format off
  Eigen::MatrixXd H_armor_xyza{
    {1, 0, 0, 0, 0, 0, dx_da, 0, dx_dr, dx_dl,     0},
    {0, 0, 1, 0, 0, 0, dy_da, 0, dy_dr, dy_dl,     0},
    {0, 0, 0, 0, 1, 0,     0, 0,     0,     0, dz_dh},
    {0, 0, 0, 0, 0, 0,     1, 0,     0,     0,     0}
  };
  // clang-format on

  Eigen::VectorXd armor_xyz = h_armor_xyz(x, id);
  Eigen::MatrixXd H_armor_ypd = tools::xyz2ypd_jacobian(armor_xyz);
  // clang-format off
  Eigen::MatrixXd H_armor_ypda{
    {H_armor_ypd(0, 0), H_armor_ypd(0, 1), H_armor_ypd(0, 2), 0},
    {H_armor_ypd(1, 0), H_armor_ypd(1, 1), H_armor_ypd(1, 2), 0},
    {H_armor_ypd(2, 0), H_armor_ypd(2, 1), H_armor_ypd(2, 2), 0},
    {                0,                 0,                 0, 1}
  };
  // clang-format on

  return H_armor_ypda * H_armor_xyza;
}

bool Target::checkinit() { return isinit; }

}  // namespace auto_aim
