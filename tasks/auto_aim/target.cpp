#include "target.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <numeric>

#include "tools/logger.hpp"
#include "tools/math_tools.hpp"

namespace auto_aim
{
namespace
{
constexpr double kYawNisThresh = 7.5;    // ~2.74σ：单轴 PnP 朝向翻支/正对跳变硬化阈值
constexpr double kChi2_4_95 = 9.488;     // χ²(4, 0.95)
constexpr double kChi2_4_99 = 13.277;    // χ²(4, 0.99)：4D Huber 膨胀起效阈值
constexpr double kChi2_8_95 = 15.507;    // χ²(8, 0.95)
constexpr double kMaxGeomDaRad = 56.0 * CV_PI / 180.0;  // 超过 56° 大斜角时冻结刚体几何 (r, l, h)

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

Eigen::MatrixXd build_cwna_Q(double dt, double q_xy, double q_z, double q_w)
{
  const double a = dt * dt * dt / 3.0;
  const double b = dt * dt / 2.0;
  const double c = dt;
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
  return Q;
}

// 随距离与装甲板倾角自适应的物理观测噪声矩阵 R（4x4）：
//   - yaw/pitch：兼顾像素精度与云台 IMU 时间同步误差（σ=0.01 rad ≈ 0.57°）
//   - dist：结合近距大斜角灯条透视拉长（sin(da)）与远距单目 PnP 二次方误差（d²）
//   - angle：同时覆盖大斜角透视退化（sin²(da)）与正对小角度（|da|<16°）平面 PnP 灵敏度盲区
Eigen::Matrix4d compute_base_R(const Armor & armor)
{
  const Eigen::VectorXd & ypd = armor.ypd_in_world;
  const Eigen::VectorXd & ypr = armor.ypr_in_world;
  const double dist = std::max(ypd[2], 0.5);
  const double delta_angle = std::abs(tools::limit_rad(ypr[0] - ypd[0]));
  const double s_da = std::sin(std::min(delta_angle, CV_PI / 2.0));

  const double sigma_dist = 0.025 + 0.075 * s_da + 0.007 * dist * dist;
  // 增大正对小角度（|da|<25°）平面 PnP 盲区的朝向观测噪声，防止正对迟滞拖拽 w 产生每板周期性正弦震荡
  const double front_bump = 0.14 * std::exp(-(delta_angle * delta_angle) / 0.14);
  const double sigma_angle = 0.065 + 0.018 * dist + 0.08 * s_da * s_da + front_bump;

  Eigen::Matrix4d R = Eigen::Matrix4d::Zero();
  R(0, 0) = 1e-4;
  R(1, 1) = 1e-4;
  R(2, 2) = sigma_dist * sigma_dist;
  R(3, 3) = sigma_angle * sigma_angle;
  return R;
}

struct HardenedPlateR
{
  Eigen::Matrix4d R_yaw;    // 仅对异常朝向通道硬化（保留 3D 位置与真实位置 NIS）
  Eigen::Matrix4d R_eff;    // 在 R_yaw 基础上叠加 S-scaled Huber 整体抗野值膨胀
  bool yaw_hardened = false;
};

// 借鉴自 new_detect_test 的分通道朝向翻支保护 + S-scaled Huber 鲁棒观测方差：
//   1. 当单轴朝向新息 nis_yaw > 7.5（典型 PnP 镜像翻支或正对跳变）时，仅拉大 R(3,3)，
//      丢弃坏朝向角但 100% 保留准确的 3D 位置 (yaw, pitch, dist)；
//   2. 当 4D 整体马氏距离超过 χ²(4, 0.99)=13.277 时，按 S 比例平滑膨胀 R，
//      温和吸收突发机动或中等离群，不再因硬拒收饿死。
HardenedPlateR harden_plate_R(
  const Eigen::Matrix4d & S_pred, const Eigen::Matrix4d & R_base, const Eigen::Vector4d & y,
  int update_count)
{
  HardenedPlateR out;
  out.R_yaw = R_base;

  // 即使在建目标后的第 1 帧（update_count == 0），若出现 >43° 单帧朝向突变（典型 PnP 镜像翻支），
  // 也要立刻单轴硬化 R(3,3)，防止高初值协方差 P0_w=100 把 w 瞬间拽爆至 >25 rad/s 导致误发散。
  const double s_yaw = std::max(S_pred(3, 3) + R_base(3, 3), 1e-12);
  const double nis_yaw = (y[3] * y[3]) / s_yaw;
  const double nis_thresh = (update_count > 4) ? kYawNisThresh : 12.0;
  const bool gross_flip = (std::abs(y[3]) > 0.75);
  const bool nis_flip = (update_count >= 1) && (nis_yaw > nis_thresh);
  if (std::isfinite(nis_yaw) && (nis_flip || gross_flip)) {
    const double r_factor = std::max(nis_yaw / nis_thresh, std::abs(y[3]) / 0.30);
    const double yaw_scale = std::min(r_factor * r_factor, 1e5);
    out.R_yaw(3, 3) = R_base(3, 3) + (yaw_scale - 1.0) * s_yaw;
    out.yaw_hardened = true;
  }

  out.R_eff = out.R_yaw;
  Eigen::Matrix4d S_yaw = 0.5 * (S_pred + out.R_yaw + (S_pred + out.R_yaw).transpose());
  Eigen::LDLT<Eigen::Matrix4d> ldlt(S_yaw);
  if (ldlt.info() == Eigen::Success) {
    const double d2 = y.dot(ldlt.solve(y));
    if (update_count > 4 && std::isfinite(d2) && d2 > kChi2_4_99) {
      double ratio = d2 / kChi2_4_99;
      if (update_count > 6 && d2 > 60.0) {
        ratio *= (d2 / 60.0);
      }
      ratio = std::min(ratio, 500.0);
      out.R_eff += (ratio - 1.0) * S_yaw;
    }
  }
  return out;
}

// 4D 观测：通过 Schur 补严格分离位置通道能量 e_pos 与旋转通道能量 e_rot
void compute_channel_energies_4d(
  const Eigen::Matrix4d & S_eval, const Eigen::Vector4d & y, double & e_pos, double & e_rot)
{
  e_pos = 1.0;
  e_rot = 1.0;
  Eigen::Matrix4d S_sym = 0.5 * (S_eval + S_eval.transpose());
  Eigen::FullPivLU<Eigen::Matrix4d> lu(S_sym);
  if (!lu.isInvertible()) return;
  const Eigen::Matrix4d S_inv = lu.inverse();

  const Eigen::Vector3d y_pos = y.head<3>();
  const Eigen::Vector3d u = S_inv.block<3, 1>(0, 3);
  const double v = std::max(S_inv(3, 3), 1e-12);
  const double uy = u.dot(y_pos);
  const double nis_pos = std::max(0.0, y_pos.dot(S_inv.block<3, 3>(0, 0) * y_pos) - (uy * uy) / v);
  const double yaw_b_nis = (y[0] * y[0]) / std::max(S_sym(0, 0), 1e-12);
  e_pos = std::max(nis_pos / 3.0, yaw_b_nis);
  e_rot = (y[3] * y[3]) / std::max(S_sym(3, 3), 1e-12);
}

// 8D 双板联合观测：6D 位置块能量 + 2D 旋转块闭式能量
void compute_channel_energies_8d(
  const Eigen::Matrix<double, 8, 8> & S_eval, const Eigen::Matrix<double, 8, 1> & y,
  double & e_pos, double & e_rot)
{
  e_pos = 1.0;
  e_rot = 1.0;
  constexpr std::array<int, 6> kPos6 = {0, 1, 2, 4, 5, 6};
  Eigen::Matrix<double, 6, 1> yp6;
  Eigen::Matrix<double, 6, 6> S_p6;
  for (int i = 0; i < 6; ++i) {
    yp6[i] = y[kPos6[i]];
    for (int j = 0; j < 6; ++j) {
      S_p6(i, j) = S_eval(kPos6[i], kPos6[j]);
    }
  }
  S_p6 = 0.5 * (S_p6 + S_p6.transpose()).eval();
  Eigen::LDLT<Eigen::Matrix<double, 6, 6>> ldlt6(S_p6);
  if (ldlt6.info() == Eigen::Success) {
    const double nis_pos = std::max(0.0, yp6.dot(ldlt6.solve(yp6)));
    const double yaw_b_nis = std::max(
      (y[0] * y[0]) / std::max(S_eval(0, 0), 1e-12),
      (y[4] * y[4]) / std::max(S_eval(4, 4), 1e-12));
    e_pos = std::max(nis_pos / 6.0, yaw_b_nis);
  }

  const double ar = S_eval(3, 3);
  const double br = S_eval(3, 7);
  const double dr = S_eval(7, 7);
  const double det_r = std::max(ar * dr - br * br, 1e-15);
  const double r0 = y[3];
  const double r1 = y[7];
  e_rot = std::max(0.0, 0.5 * (dr * r0 * r0 - 2.0 * br * r0 * r1 + ar * r1 * r1) / det_r);
}

// 通道解耦非对称 EMA 过程噪声调制：
//   稳态时收敛至 0.35x（显著抑制匀速/静止噪声）；
//   单轴旋转能量 e_rot ~ χ²(1) 天然尾部更宽，起效死区设为 2.2（避免正常 PnP 抖动误抬升 q_w）；
//   突发平动加速或陀螺变速时 1~2 帧快速拉升至最高 2.8x（两通道互不污染）。
void update_adaptive_q(double e_pos, double e_rot, double & g_pos, double & g_rot)
{
  if (!std::isfinite(e_pos) || !std::isfinite(e_rot)) return;
  const double tgt_pos = std::clamp(0.40 + (e_pos - 1.4) * 0.55, 0.40, 2.8);
  const double tgt_rot = std::clamp(0.45 + (e_rot - 1.8) * 0.55, 0.45, 2.8);
  const double ap = (tgt_pos > g_pos) ? 0.65 : 0.15;
  const double ar = (tgt_rot > g_rot) ? 0.65 : 0.15;
  g_pos = (1.0 - ap) * g_pos + ap * tgt_pos;
  g_rot = (1.0 - ar) * g_rot + ar * tgt_rot;
}

double compute_gaussian_log_likelihood(
  const Eigen::MatrixXd & S_lik, const Eigen::VectorXd & y, int m_vis, int max_m_vis)
{
  // 双板同现包含两倍独立几何约束（两板间瞬时基线），给予更高似然权重以加速半径锁定
  const double ll_scale = (m_vis == 2) ? 0.75 : 0.5;
  const double max_nis = (m_vis == 2) ? 70.0 : 35.0;
  Eigen::MatrixXd S_sym = 0.5 * (S_lik + S_lik.transpose());
  Eigen::LDLT<Eigen::MatrixXd> ldlt(S_sym);
  if (ldlt.info() != Eigen::Success) {
    return -0.5 * ll_scale * max_nis;
  }

  double nis = y.dot(ldlt.solve(y));
  if (!std::isfinite(nis)) nis = max_nis;
  const double eff_nis = std::clamp(nis, 0.0, max_nis);

  double log_det = 0.0;
  const auto d_vec = ldlt.vectorD();
  for (Eigen::Index i = 0; i < d_vec.size(); ++i) {
    if (d_vec[i] > 1e-18 && std::isfinite(d_vec[i])) {
      log_det += std::log(d_vec[i]);
    } else {
      return -0.5 * ll_scale * max_nis;
    }
  }

  const double m_z = static_cast<double>(y.size());
  // 若同帧有其他子模型能同时解释两块板而当前模型拒收了其中一块，补上未解释板的惩罚
  const double miss_penalty = (max_m_vis > m_vis) ? (35.0 * (max_m_vis - m_vis)) : 0.0;
  return -0.5 * ll_scale * (m_z * std::log(2.0 * CV_PI) + eff_nis + log_det + miss_penalty);
}

Eigen::VectorXd z_subtract_4d(const Eigen::VectorXd & a, const Eigen::VectorXd & b)
{
  Eigen::VectorXd c = a - b;
  c[0] = tools::limit_rad(c[0]);
  c[1] = tools::limit_rad(c[1]);
  c[3] = tools::limit_rad(c[3]);
  return c;
}

Eigen::VectorXd z_subtract_8d(const Eigen::VectorXd & a, const Eigen::VectorXd & b)
{
  Eigen::VectorXd c = a - b;
  c[0] = tools::limit_rad(c[0]);
  c[1] = tools::limit_rad(c[1]);
  c[3] = tools::limit_rad(c[3]);
  c[4] = tools::limit_rad(c[4]);
  c[5] = tools::limit_rad(c[5]);
  c[7] = tools::limit_rad(c[7]);
  return c;
}

// 抗 PnP 镜像翻支的装甲板槽位匹配代价（借鉴自 new_detect_test）：
// 以 3D 横向空间偏差 e_lat（对距离自适应、不受 PnP 朝向翻支干扰）为主导，
// 对朝向角误差 e_yaw 在 0.90 rad 处饱和截断，防止单帧 60°~120° 翻支把当前板错配到相邻槽位。
double armor_match_cost(const Armor & armor, const Eigen::Vector4d & pred_xyza)
{
  const Eigen::Vector3d pred_ypd = tools::xyz2ypd(pred_xyza.head<3>());
  const double d_eff = std::max(0.5 * (armor.ypd_in_world[2] + pred_ypd[2]), 0.4);
  const double e_bear = std::abs(tools::limit_rad(armor.ypd_in_world[0] - pred_ypd[0]));
  const double e_pit = std::abs(tools::limit_rad(armor.ypd_in_world[1] - pred_ypd[1]));
  const double e_lat = d_eff * std::hypot(e_bear, e_pit);
  const double e_rad = std::abs(armor.ypd_in_world[2] - pred_ypd[2]);
  const double e_yaw = std::abs(tools::limit_rad(armor.ypr_in_world[0] - pred_xyza[3]));
  return (e_lat / 0.08) + (e_rad / 0.35) + std::min(e_yaw, 0.90) / 0.35;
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
    m.g_pos = 1.0;
    m.g_rot = 1.0;
    m.geom_gamma = 1.0;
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

Target::Target(double x, double vyaw, double radius, double h)
: jumped(true),
  last_id(0),
  armor_num_(4),
  switch_count_(0),
  update_count_(10),
  is_switch_(false),
  is_converged_(true)
{
  Eigen::VectorXd x0{{x, 0, 0, 0, 0, 0, 0, vyaw, radius, 0, h}};
  Eigen::VectorXd P0_dig{{0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0}};
  Eigen::MatrixXd P0 = P0_dig.asDiagonal();
  ekf_ = tools::ExtendedKalmanFilter(x0, P0, ekf_x_add);
}

void Target::predict(std::chrono::steady_clock::time_point t)
{
  auto dt = tools::delta_time(t, t_);
  if (dt <= 0.0) {
    ekf_.data["dt"] = dt;
    return;
  }
  predict(dt);
  t_ = t;
}

void Target::predict(double dt)
{
  if (dt <= 0.0) {
    ekf_.data["dt"] = dt;
    return;
  }

  // 地面目标竖直速度加入指数阻尼（OU 过程 τ=0.10s），彻底消除相机轻微 roll 倾角或高低板切换诱发的虚假 vz 过冲
  const double vz_decay = std::exp(-dt / 0.10);
  const double z_vz_dt = 0.10 * (1.0 - vz_decay);

  // 状态转移矩阵
  // clang-format off
  Eigen::MatrixXd F{
    {1, dt,  0,  0,  0,       0,  0,  0,  0,  0,  0},
    {0,  1,  0,  0,  0,       0,  0,  0,  0,  0,  0},
    {0,  0,  1, dt,  0,       0,  0,  0,  0,  0,  0},
    {0,  0,  0,  1,  0,       0,  0,  0,  0,  0,  0},
    {0,  0,  0,  0,  1, z_vz_dt,  0,  0,  0,  0,  0},
    {0,  0,  0,  0,  0, vz_decay, 0,  0,  0,  0,  0},
    {0,  0,  0,  0,  0,       0,  1, dt,  0,  0,  0},
    {0,  0,  0,  0,  0,       0,  0,  1,  0,  0,  0},
    {0,  0,  0,  0,  0,       0,  0,  0,  1,  0,  0},
    {0,  0,  0,  0,  0,       0,  0,  0,  0,  1,  0},
    {0,  0,  0,  0,  0,       0,  0,  0,  0,  0,  1}
  };
  // clang-format on

  // Continuous White Noise Acceleration (CWNA) 模型，基准谱密度与帧率 dt 无关
  double base_q_xy, base_q_z, base_q_w;
  const bool fixed_kinematics = (name == ArmorName::outpost || name == ArmorName::base);
  if (name == ArmorName::outpost) {
    base_q_xy = 0.2;
    base_q_z = 0.01;
    base_q_w = 0.02;
  } else {
    // 已有自适应 g_pos / g_rot 在真实机动/变速时放大过程噪声；
    // 压低竖直过程噪声 base_q_z=0.004 配合 vz 指数阻尼，消除切板时的虚假 vz 过冲与绿框上下跳变。
    base_q_xy = 1.2;
    base_q_z = 0.004;
    base_q_w = 0.08;
  }

  auto f = [&](const Eigen::VectorXd & x) -> Eigen::VectorXd {
    Eigen::VectorXd x_prior = F * x;
    x_prior[6] = tools::limit_rad(x_prior[6]);
    return x_prior;
  };

  if (models_.empty()) {
    if (this->convergened() && this->name == ArmorName::outpost && std::abs(this->ekf_.x[7]) > 2)
      this->ekf_.x[7] = this->ekf_.x[7] > 0 ? 2.51 : -2.51;

    const double q_xy = fixed_kinematics ? base_q_xy : (base_q_xy * g_pos_);
    const double q_w = fixed_kinematics ? base_q_w : (base_q_w * g_rot_);
    ekf_.predict(F, build_cwna_Q(dt, q_xy, base_q_z, q_w), f);
    ekf_.data["dt"] = dt;
    return;
  }

  // 多半径 IMM：同步预测所有存活子模型（各子模型携带独立的通道自适应 g_pos / g_rot）
  for (auto & m : models_) {
    if (!m.alive) continue;
    const Eigen::MatrixXd Q = build_cwna_Q(dt, base_q_xy * m.g_pos, base_q_z, base_q_w * m.g_rot);
    m.ekf.predict(F, Q, f);
    m.ekf.data["dt"] = dt;
  }
  fuse_models();
  ekf_.data["dt"] = dt;
}

bool Target::pass_assoc_gate(
  const Eigen::VectorXd & x, const Armor & armor, int id, int update_count) const
{
  if (update_count <= 0) return true;
  const Eigen::Vector3d pred_xyz = h_armor_xyz(x, id);
  const Eigen::Vector3d pred_ypd = tools::xyz2ypd(pred_xyz);
  const double yaw_err = std::abs(tools::limit_rad(armor.ypd_in_world[0] - pred_ypd[0]));
  const double pitch_err = std::abs(tools::limit_rad(armor.ypd_in_world[1] - pred_ypd[1]));
  const double pos_err = (armor.xyz_in_world - pred_xyz).norm();
  return (yaw_err <= 0.35 && pitch_err <= 0.35 && pos_err <= 1.2);
}

int Target::match_armor_id(const Eigen::VectorXd & x, const Armor & armor) const
{
  int id = 0;
  double min_cost = std::numeric_limits<double>::infinity();
  const std::vector<Eigen::Vector4d> xyza_list = armor_xyza_list_for(x);

  std::vector<std::pair<Eigen::Vector4d, int>> xyza_i_list;
  xyza_i_list.reserve(armor_num_);
  for (int i = 0; i < armor_num_; i++) {
    xyza_i_list.push_back({xyza_list[i], i});
  }

  std::sort(
    xyza_i_list.begin(), xyza_i_list.end(),
    [](const std::pair<Eigen::Vector4d, int> & a, const std::pair<Eigen::Vector4d, int> & b) {
      return a.first.head<3>().squaredNorm() < b.first.head<3>().squaredNorm();
    });

  // 取前 min(3, armor_num_) 个 distance 最小的装甲板
  const int candidate_num = std::min(3, static_cast<int>(xyza_i_list.size()));
  for (int i = 0; i < candidate_num; i++) {
    const double cost = armor_match_cost(armor, xyza_i_list[i].first);
    if (cost < min_cost) {
      id = xyza_i_list[i].second;
      min_cost = cost;
    }
  }
  return id;
}

std::array<int, 2> Target::match_two_armor_ids(
  const Eigen::VectorXd & x, const Armor & a0, const Armor & a1) const
{
  if (armor_num_ <= 1) return {0, 0};

  const std::vector<Eigen::Vector4d> xyza_list = armor_xyza_list_for(x);
  std::array<int, 2> best_ids = {0, 1 % armor_num_};
  double best_cost = std::numeric_limits<double>::infinity();

  for (int id0 = 0; id0 < armor_num_; ++id0) {
    // 物理上同帧可见的两块板必定是相邻的不同槽位
    std::array<int, 2> neighbors = {
      (id0 + 1) % armor_num_, (id0 + armor_num_ - 1) % armor_num_};
    const int n_cnt = (armor_num_ == 2) ? 1 : 2;
    for (int k = 0; k < n_cnt; ++k) {
      const int id1 = neighbors[k];
      if (id1 == id0) continue;
      const double c = armor_match_cost(a0, xyza_list[id0]) + armor_match_cost(a1, xyza_list[id1]);
      if (c < best_cost) {
        best_cost = c;
        best_ids = {id0, id1};
      }
    }
  }
  return best_ids;
}

bool Target::update_single_model_batch(
  RadiusModel & model, const std::vector<Armor> & armors,
  const std::array<double, 2> & shared_yaw_scales, int max_m_vis, bool lock_this_model,
  double & log_likelihood)
{
  constexpr double kRadiusHalfSpan = 0.026;  // 5档间隔 5cm，±2.6cm 无缝衔接且不重叠，防止相邻模型抢占同一半径稀释权重
  const Eigen::VectorXd x_prior = model.ekf.x;

  // 1. 解析当前子模型匹配的 1 板或 2 板，并执行关联门控
  std::vector<const Armor *> used_armors;
  std::vector<int> used_ids;
  std::vector<int> used_src_idx;
  used_armors.reserve(2);
  used_ids.reserve(2);
  used_src_idx.reserve(2);

  if (armors.size() >= 2 && armor_num_ >= 2) {
    const auto ids = match_two_armor_ids(x_prior, armors[0], armors[1]);
    const bool ok0 = pass_assoc_gate(x_prior, armors[0], ids[0], model.update_count);
    const bool ok1 = pass_assoc_gate(x_prior, armors[1], ids[1], model.update_count);
    if (ok0 && ok1) {
      used_armors = {&armors[0], &armors[1]};
      used_ids = {ids[0], ids[1]};
      used_src_idx = {0, 1};
    } else if (ok0) {
      used_armors = {&armors[0]};
      used_ids = {ids[0]};
      used_src_idx = {0};
    } else if (ok1) {
      used_armors = {&armors[1]};
      used_ids = {ids[1]};
      used_src_idx = {1};
    }
  } else {
    const int id0 = match_armor_id(x_prior, armors[0]);
    if (pass_assoc_gate(x_prior, armors[0], id0, model.update_count)) {
      used_armors = {&armors[0]};
      used_ids = {id0};
      used_src_idx = {0};
    }
  }

  if (used_armors.empty()) {
    const double max_nis = (max_m_vis == 2) ? 55.0 : 35.0;
    log_likelihood = -0.5 * 0.5 * max_nis;
    model.reject_streak++;
    return false;
  }

  const int m_vis = static_cast<int>(used_armors.size());
  const int dim_z = 4 * m_vis;

  // 2. 构建 4D 或 8D 联合观测向量、雅可比矩阵 H、基础噪声 R_base
  Eigen::VectorXd z(dim_z);
  Eigen::MatrixXd H(dim_z, x_prior.size());
  Eigen::MatrixXd R_base = Eigen::MatrixXd::Zero(dim_z, dim_z);
  double max_da = 0.0;
  int primary_plate = 0;
  double min_primary_da = 1e9;

  for (int q = 0; q < m_vis; ++q) {
    const Armor & a = *used_armors[q];
    const int c0 = 4 * q;
    z.segment<4>(c0) << a.ypd_in_world[0], a.ypd_in_world[1], a.ypd_in_world[2], a.ypr_in_world[0];
    H.block(c0, 0, 4, x_prior.size()) = h_jacobian(x_prior, used_ids[q]);
    R_base.block<4, 4>(c0, c0) = compute_base_R(a);

    const double da = std::abs(tools::limit_rad(a.ypr_in_world[0] - a.ypd_in_world[0]));
    if (da > max_da) max_da = da;
    if (da < min_primary_da) {
      min_primary_da = da;
      primary_plate = q;
    }
  }

  auto h_fn = [&](const Eigen::VectorXd & x) -> Eigen::VectorXd {
    Eigen::VectorXd out(dim_z);
    for (int q = 0; q < m_vis; ++q) {
      const Eigen::Vector3d xyz = h_armor_xyz(x, used_ids[q]);
      const Eigen::Vector3d pred_ypd = tools::xyz2ypd(xyz);
      const double angle = tools::limit_rad(x[6] + used_ids[q] * 2.0 * CV_PI / armor_num_);
      out.segment<4>(4 * q) << pred_ypd[0], pred_ypd[1], pred_ypd[2], angle;
    }
    return out;
  };
  auto z_sub_fn = (m_vis == 2) ? z_subtract_8d : z_subtract_4d;

  const Eigen::VectorXd y_prior = z_sub_fn(z, h_fn(x_prior));
  const Eigen::MatrixXd S_pred = H * model.ekf.P * H.transpose();

  // 3. 分通道朝向翻支硬化 + S-scaled Huber 抗野值膨胀
  Eigen::MatrixXd R_yaw = Eigen::MatrixXd::Zero(dim_z, dim_z);
  Eigen::MatrixXd R_eff = Eigen::MatrixXd::Zero(dim_z, dim_z);
  Eigen::MatrixXd R_lik = R_base;
  bool any_yaw_hardened = false;

  for (int q = 0; q < m_vis; ++q) {
    const int c0 = 4 * q;
    const Eigen::Matrix4d S_pred_q = S_pred.block<4, 4>(c0, c0);
    const Eigen::Matrix4d R_base_q = R_base.block<4, 4>(c0, c0);
    const Eigen::Vector4d y_q = y_prior.segment<4>(c0);

    const HardenedPlateR hr = harden_plate_R(S_pred_q, R_base_q, y_q, model.update_count);
    R_yaw.block<4, 4>(c0, c0) = hr.R_yaw;
    R_eff.block<4, 4>(c0, c0) = hr.R_eff;
    if (hr.yaw_hardened) any_yaw_hardened = true;

    // 仅当所有子模型一致检测到该板发生真实 PnP 翻支时，才对 IMM 似然同步放宽朝向通道；
    // 否则保持干净的 R_base，确保多半径似然拥有满额判别对比度。
    const double shared_scale = shared_yaw_scales[used_src_idx[q]];
    if (shared_scale > 1.0) {
      const double s_yaw = std::max(S_pred_q(3, 3) + R_base_q(3, 3), 1e-12);
      R_lik(c0 + 3, c0 + 3) = R_base_q(3, 3) + (shared_scale - 1.0) * s_yaw;
    }
  }

  // 4. 基于 R_lik 计算 IMM 对数似然（在 Huber 膨胀前，避免削弱错误半径的惩罚）
  const Eigen::MatrixXd S_lik = S_pred + R_lik;
  log_likelihood = compute_gaussian_log_likelihood(S_lik, y_prior, m_vis, max_m_vis);

  // 5. 通道解耦新息能量（用于自适应过程噪声 g_pos / g_rot 与软几何增益 gamma_g）
  const Eigen::MatrixXd S_eval = 0.5 * (S_pred + R_yaw + (S_pred + R_yaw).transpose());
  double e_pos = 1.0;
  double e_rot = 1.0;
  if (m_vis == 2) {
    compute_channel_energies_8d(S_eval.topLeftCorner<8, 8>(), y_prior.head<8>(), e_pos, e_rot);
  } else {
    compute_channel_energies_4d(S_eval.topLeftCorner<4, 4>(), y_prior.head<4>(), e_pos, e_rot);
  }

  double nis_eval = 0.0;
  {
    Eigen::LDLT<Eigen::MatrixXd> ldlt_eval(S_eval);
    if (ldlt_eval.info() == Eigen::Success) {
      nis_eval = y_prior.dot(ldlt_eval.solve(y_prior));
    } else {
      nis_eval = 1e6;
    }
  }

  // 6. 分通道刚体几何增益阻尼（水平 r/l 与竖直 h 解耦）：
  //   - 提前判定当前帧是否已切板或双板同现（不再等到更新后才置位 jumped，确保切到另一对板首帧即可学习 l/h）；
  //   - 竖直高差 h 与水平半径退化解正交：切板/双板且非大斜角时直接放行 h 学习（不受 9.49 窄 NIS 冻结），
  //     彻底消除"切高低板首帧冻结 h → 误差硬塞进 z → 来回乒乓修正"的死循环；
  //   - 水平 (r, l) 在双板/切板时放宽至 2.5*chi2_95，兼顾未知矩形车体的长短轴差收敛与防野值保护。
  const bool has_switch_or_dual =
    model.jumped || (m_vis >= 2) || (used_ids[primary_plate] != 0);
  const double chi2_95 = (m_vis == 2) ? kChi2_8_95 : kChi2_4_95;
  const double geom_nis_limit = 2.5 * chi2_95;
  double gamma_g = 0.0;
  double gamma_h = 0.0;
  if (!lock_this_model) {
    if (has_switch_or_dual && max_da < kMaxGeomDaRad && nis_eval < 40.0) {
      gamma_h = 1.0;
    }
    if (m_vis >= 2) {
      gamma_g = (max_da < kMaxGeomDaRad && nis_eval < geom_nis_limit) ? 1.0 : 0.0;
    } else if (has_switch_or_dual) {
      if (max_da < kMaxGeomDaRad && nis_eval < geom_nis_limit && !any_yaw_hardened) {
        const double maneuver = std::max(model.g_pos, model.g_rot);
        gamma_g = (maneuver > 1.2) ? std::clamp(1.0 / (maneuver * maneuver), 0.25, 1.0) : 1.0;
      }
    }
  }
  model.geom_gamma = gamma_g;

  // 记录主板原始观测，供离线标定与监控工具使用
  const Armor & primary_armor = *used_armors[primary_plate];
  model.ekf.data["z_yaw"] = primary_armor.ypd_in_world[0];
  model.ekf.data["z_pitch"] = primary_armor.ypd_in_world[1];
  model.ekf.data["z_dist"] = primary_armor.ypd_in_world[2];
  model.ekf.data["z_angle"] = primary_armor.ypr_in_world[0];

  // 已有分通道硬化 + S-scaled Huber 限幅，硬门控只拦截极端异常帧；
  // 连续拒收时完全解除硬门控交由 Huber 软拉回，杜绝死锁饿死。
  const bool soft_recover = (model.reject_streak >= 1);
  const double hard_nis_gate =
    (model.update_count >= 5 && !soft_recover) ? ((m_vis == 2) ? 180.0 : 120.0) : 0.0;

  model.ekf.update(z, H, R_eff, h_fn, z_sub_fn, hard_nis_gate, gamma_g, &R_yaw, gamma_h);

  if (model.ekf.last_update_rejected) {
    model.reject_streak++;
    return false;
  }
  model.reject_streak = 0;

  if (model.update_count >= 3) {
    update_adaptive_q(e_pos, e_rot, model.g_pos, model.g_rot);
  }

  // 半径、长短轴差与高低板差物理软护栏：
  //   - r 限制在各自半径档位 ±5cm 内，保证 5 档网格完整覆盖 [0.13, 0.47]m；
  //   - 长短轴差 |l| 放宽至 ±10cm、高低板差 |h| 放宽至 ±15cm，通用适配任意未知矩形/高低板敌车。
  constexpr double kMaxAxisDiff = 0.10;
  constexpr double kMaxHeightDiff = 0.15;
  if (lock_this_model) {
    model.ekf.x[8] = locked_r_;
    model.ekf.x[9] = locked_l_;
    model.ekf.x[10] = locked_h_;
  } else {
    const double r_min = std::max(0.12, model.base_radius - kRadiusHalfSpan);
    const double r_max = std::min(0.52, model.base_radius + kRadiusHalfSpan);
    model.ekf.x[8] = std::clamp(model.ekf.x[8], r_min, r_max);
    model.ekf.x[9] = std::clamp(model.ekf.x[9], -kMaxAxisDiff, kMaxAxisDiff);
    const double r2 = std::clamp(model.ekf.x[8] + model.ekf.x[9], 0.12, 0.52);
    model.ekf.x[9] = r2 - model.ekf.x[8];
    model.ekf.x[10] = std::clamp(model.ekf.x[10], -kMaxHeightDiff, kMaxHeightDiff);
  }

  if (!is_state_valid(model.ekf.x)) {
    model.alive = false;
    model.weight = 0.0;
    return false;
  }

  if (m_vis >= 2 || used_ids[primary_plate] != 0) model.jumped = true;
  model.last_id = used_ids[primary_plate];
  model.update_count++;
  return true;
}

void Target::fuse_models()
{
  if (models_.empty()) return;

  // 1. 找出权重最高的存活子模型（带 0.05 权重迟滞，防止临界帧在两个相近模型间反复切换）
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

  if (
    r_locked_ && best_model_idx_ < models_.size() && models_[best_model_idx_].alive &&
    is_state_valid(models_[best_model_idx_].ekf.x)) {
    best_idx = best_model_idx_;
  } else {
    if (r_locked_) {
      r_locked_ = false;
      r_stable_count_ = 0;
      r_unlock_streak_ = 0;
    }
    if (
      best_model_idx_ < models_.size() && models_[best_model_idx_].alive &&
      is_state_valid(models_[best_model_idx_].ekf.x) &&
      best_w <= models_[best_model_idx_].weight + 0.05) {
      best_idx = best_model_idx_;
    }
  }

  best_model_idx_ = best_idx;
  const auto & best = models_[best_model_idx_];

  // 低权重子模型相位重锚：防止长期失活的子模型在后台漂成反向旋转，偶发噪声时短暂劫持主模型
  constexpr double kReanchorPhaseRad = 45.0 * CV_PI / 180.0;
  for (size_t i = 0; i < models_.size(); ++i) {
    if (i == best_model_idx_) continue;
    auto & m = models_[i];
    if (!m.alive || !is_state_valid(m.ekf.x) || m.weight >= 0.02) continue;
    const double da = std::abs(tools::limit_rad(m.ekf.x[6] - best.ekf.x[6]));
    const bool opp_spin =
      (std::abs(best.ekf.x[7]) > 0.3) && (m.ekf.x[7] * best.ekf.x[7] < 0.0);
    if (da > kReanchorPhaseRad || opp_spin) {
      m.ekf.x[6] = best.ekf.x[6];
      m.ekf.x[7] = best.ekf.x[7];
      m.ekf.P(6, 6) = std::max(m.ekf.P(6, 6), 0.1);
      m.ekf.P(7, 7) = std::max(m.ekf.P(7, 7), 1.0);
    }
  }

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
  ekf_.data["g_pos"] = best.g_pos;
  ekf_.data["g_rot"] = best.g_rot;
  ekf_.data["geom_gamma"] = best.geom_gamma;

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

  if (r_locked_) {
    ekf_.x = best.ekf.x;
    ekf_.x[8] = locked_r_;
    ekf_.x[9] = locked_l_;
    ekf_.x[10] = locked_h_;
  } else if (w_sum > 1e-12) {
    fused_x /= w_sum;
    fused_x[6] = std::atan2(sin_sum, cos_sum);
    ekf_.x = fused_x;
  } else {
    ekf_.x = best.ekf.x;
  }
  ekf_.P = best.ekf.P;
  ekf_.data["r_locked"] = r_locked_ ? 1.0 : 0.0;
}

bool Target::update(const Armor & armor) { return update_batch({armor}); }

bool Target::update_batch(const std::vector<Armor> & armors)
{
  if (armors.empty()) return false;

  // 若同帧出现 >2 块同类装甲板（极罕见的误检或同号他车），按与当前预测槽位的最近距离精选前 2 块
  std::vector<Armor> batch;
  if (armors.size() <= 2) {
    batch = armors;
  } else {
    const auto pred_xyza = armor_xyza_list();
    std::vector<std::pair<double, size_t>> scored;
    scored.reserve(armors.size());
    for (size_t i = 0; i < armors.size(); ++i) {
      double best_d = 1e9;
      for (const auto & p : pred_xyza) {
        best_d = std::min(best_d, (armors[i].xyz_in_world - p.head<3>()).norm());
      }
      scored.push_back({best_d, i});
    }
    std::sort(scored.begin(), scored.end());
    batch.push_back(armors[scored[0].second]);
    batch.push_back(armors[scored[1].second]);
  }

  if (!models_.empty()) {
    // 1. 统计存活模型，并对先验权重做弱马尔可夫扩散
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

    // 2. 跨模型预检：判断当前帧是否发生了“所有半径模型均认同的真实 PnP 朝向翻支”，
    //    以及是否至少有一个子模型能同时接收两块板（统一 8D/4D 似然基准）
    std::array<double, 2> min_nis_yaw = {1e9, 1e9};
    std::array<double, 2> min_abs_ya = {1e9, 1e9};
    std::array<bool, 2> has_eval = {false, false};
    std::array<bool, 2> has_warm_eval = {false, false};
    int max_m_vis = 1;

    for (size_t idx : alive_indices) {
      const auto & m = models_[idx];
      const Eigen::VectorXd & x = m.ekf.x;
      if (batch.size() >= 2 && armor_num_ >= 2) {
        const auto ids = match_two_armor_ids(x, batch[0], batch[1]);
        const bool ok0 = pass_assoc_gate(x, batch[0], ids[0], m.update_count);
        const bool ok1 = pass_assoc_gate(x, batch[1], ids[1], m.update_count);
        if (ok0 && ok1) max_m_vis = 2;
        for (int q = 0; q < 2; ++q) {
          if ((q == 0 && !ok0) || (q == 1 && !ok1)) continue;
          const Eigen::MatrixXd Hq = h_jacobian(x, ids[q]);
          const Eigen::Matrix4d Rq = compute_base_R(batch[q]);
          const double pred_a = tools::limit_rad(x[6] + ids[q] * 2.0 * CV_PI / armor_num_);
          const double ya = tools::limit_rad(batch[q].ypr_in_world[0] - pred_a);
          const double s_yaw = std::max((Hq.row(3) * m.ekf.P * Hq.row(3).transpose())(0, 0) + Rq(3, 3), 1e-12);
          min_nis_yaw[q] = std::min(min_nis_yaw[q], (ya * ya) / s_yaw);
          min_abs_ya[q] = std::min(min_abs_ya[q], std::abs(ya));
          has_eval[q] = true;
          if (m.update_count > 4) has_warm_eval[q] = true;
        }
      } else {
        const int id0 = match_armor_id(x, batch[0]);
        if (pass_assoc_gate(x, batch[0], id0, m.update_count)) {
          const Eigen::MatrixXd H0 = h_jacobian(x, id0);
          const Eigen::Matrix4d R0 = compute_base_R(batch[0]);
          const double pred_a = tools::limit_rad(x[6] + id0 * 2.0 * CV_PI / armor_num_);
          const double ya = tools::limit_rad(batch[0].ypr_in_world[0] - pred_a);
          const double s_yaw = std::max((H0.row(3) * m.ekf.P * H0.row(3).transpose())(0, 0) + R0(3, 3), 1e-12);
          min_nis_yaw[0] = std::min(min_nis_yaw[0], (ya * ya) / s_yaw);
          min_abs_ya[0] = std::min(min_abs_ya[0], std::abs(ya));
          has_eval[0] = true;
          if (m.update_count > 4) has_warm_eval[0] = true;
        }
      }
    }

    std::array<double, 2> shared_yaw_scales = {1.0, 1.0};
    for (int q = 0; q < 2; ++q) {
      if (!has_eval[q]) continue;
      const double thresh = has_warm_eval[q] ? kYawNisThresh : 12.0;
      if (min_nis_yaw[q] > thresh || min_abs_ya[q] > 0.75) {
        const double f = std::max(min_nis_yaw[q] / thresh, min_abs_ya[q] / 0.30);
        shared_yaw_scales[q] = std::min(f * f, 1e5);
      }
    }

    // 3. 并行用当前帧联合观测更新所有存活半径子模型
    std::vector<double> log_ll(models_.size(), -1e9);
    std::vector<bool> model_accepted(models_.size(), false);
    bool any_accepted = false;
    double min_accepted_ll = 1e30;
    for (size_t idx : alive_indices) {
      const bool lock_this_model = r_locked_ && (idx == best_model_idx_);
      if (update_single_model_batch(
            models_[idx], batch, shared_yaw_scales, max_m_vis, lock_this_model, log_ll[idx])) {
        any_accepted = true;
        model_accepted[idx] = true;
        min_accepted_ll = std::min(min_accepted_ll, log_ll[idx]);
      }
    }

    // 全部子模型均拒收（纯误检或离群脏帧），不更新权重
    if (!any_accepted) return false;

    // 门控拒收模型的似然严格低于所有接收模型，防止无 log_det 常数反超真实接收模型
    for (size_t idx : alive_indices) {
      if (!model_accepted[idx]) {
        log_ll[idx] = min_accepted_ll - 15.0;
      }
    }

    // 4. 对数域 Log-Sum-Exp 更新后验权重 + 最小存活概率保底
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
    convergened();

    // R 半径收敛锁定 + 异常自动解锁保护：
    //   - 锁定条件：经历 >=3 次切板、主模型权重 >0.85 且连续 60 帧半径波动 <1.5cm；
    //   - 自动解锁：若锁定模型的 IMM 权重连续 15 帧跌破 0.35（说明锁错半径或目标切换），自动解锁重收敛。
    if (r_locked_) {
      if (best_model_idx_ < models_.size() && models_[best_model_idx_].weight < 0.35) {
        if (++r_unlock_streak_ >= 15) {
          r_locked_ = false;
          r_stable_count_ = 0;
          r_unlock_streak_ = 0;
          ekf_.data["r_locked"] = 0.0;
          tools::logger()->warn("[Target] R unlocked due to low model weight, re-converging.");
        }
      } else {
        r_unlock_streak_ = 0;
      }
    } else if (
      jumped && switch_count_ >= 3 && best_model_idx_ < models_.size() &&
      models_[best_model_idx_].weight > 0.85) {
      const double cur_r = ekf_.x[8];
      const double cur_r2 = ekf_.x[8] + ekf_.x[9];
      const double cur_h = ekf_.x[10];
      if (r_stable_count_ == 0) {
        r_anchor_ = cur_r;
        r2_anchor_ = cur_r2;
        h_anchor_ = cur_h;
        r_stable_count_ = 1;
      } else if (
        std::abs(cur_r - r_anchor_) < 0.015 && std::abs(cur_r2 - r2_anchor_) < 0.015 &&
        std::abs(cur_h - h_anchor_) < 0.010) {
        r_anchor_ += 0.05 * (cur_r - r_anchor_);
        r2_anchor_ += 0.05 * (cur_r2 - r2_anchor_);
        h_anchor_ += 0.05 * (cur_h - h_anchor_);
        r_stable_count_++;
        if (r_stable_count_ >= 60) {
          r_locked_ = true;
          r_unlock_streak_ = 0;
          locked_r_ = ekf_.x[8];
          locked_l_ = ekf_.x[9];
          locked_h_ = ekf_.x[10];
          ekf_.data["r_locked"] = 1.0;
          tools::logger()->info(
            "[Target] R converged & locked: r={:.3f}m, r2={:.3f}m, h={:.3f}m (model_w={:.2f})",
            locked_r_, locked_r_ + locked_l_, locked_h_, models_[best_model_idx_].weight);
        }
      } else {
        r_anchor_ = cur_r;
        r2_anchor_ = cur_r2;
        h_anchor_ = cur_h;
        r_stable_count_ = 0;
      }
    } else {
      r_stable_count_ = 0;
    }
    return true;
  }

  // 单模型路径（前哨站 / 基地 / 平衡步兵 / single_armor_test）同样享受 8D 联合更新与分通道翻支保护
  const Eigen::VectorXd x_prior = ekf_.x;
  std::vector<const Armor *> used_armors;
  std::vector<int> used_ids;
  if (batch.size() >= 2 && armor_num_ >= 2) {
    const auto ids = match_two_armor_ids(x_prior, batch[0], batch[1]);
    const bool ok0 = pass_assoc_gate(x_prior, batch[0], ids[0], update_count_);
    const bool ok1 = pass_assoc_gate(x_prior, batch[1], ids[1], update_count_);
    if (ok0 && ok1) {
      used_armors = {&batch[0], &batch[1]};
      used_ids = {ids[0], ids[1]};
    } else if (ok0) {
      used_armors = {&batch[0]};
      used_ids = {ids[0]};
    } else if (ok1) {
      used_armors = {&batch[1]};
      used_ids = {ids[1]};
    }
  } else {
    const int id0 = match_armor_id(x_prior, batch[0]);
    if (pass_assoc_gate(x_prior, batch[0], id0, update_count_)) {
      used_armors = {&batch[0]};
      used_ids = {id0};
    }
  }

  if (used_armors.empty()) {
    single_reject_streak_++;
    return false;
  }

  const int m_vis = static_cast<int>(used_armors.size());
  const int dim_z = 4 * m_vis;
  Eigen::VectorXd z(dim_z);
  Eigen::MatrixXd H(dim_z, x_prior.size());
  Eigen::MatrixXd R_base = Eigen::MatrixXd::Zero(dim_z, dim_z);
  double max_da = 0.0;
  int primary_plate = 0;
  double min_primary_da = 1e9;

  for (int q = 0; q < m_vis; ++q) {
    const Armor & a = *used_armors[q];
    const int c0 = 4 * q;
    z.segment<4>(c0) << a.ypd_in_world[0], a.ypd_in_world[1], a.ypd_in_world[2], a.ypr_in_world[0];
    H.block(c0, 0, 4, x_prior.size()) = h_jacobian(x_prior, used_ids[q]);
    R_base.block<4, 4>(c0, c0) = compute_base_R(a);
    const double da = std::abs(tools::limit_rad(a.ypr_in_world[0] - a.ypd_in_world[0]));
    if (da > max_da) max_da = da;
    if (da < min_primary_da) {
      min_primary_da = da;
      primary_plate = q;
    }
  }

  auto h_fn = [&](const Eigen::VectorXd & x) -> Eigen::VectorXd {
    Eigen::VectorXd out(dim_z);
    for (int q = 0; q < m_vis; ++q) {
      const Eigen::Vector3d xyz = h_armor_xyz(x, used_ids[q]);
      const Eigen::Vector3d pred_ypd = tools::xyz2ypd(xyz);
      const double angle = tools::limit_rad(x[6] + used_ids[q] * 2.0 * CV_PI / armor_num_);
      out.segment<4>(4 * q) << pred_ypd[0], pred_ypd[1], pred_ypd[2], angle;
    }
    return out;
  };
  auto z_sub_fn = (m_vis == 2) ? z_subtract_8d : z_subtract_4d;

  const Eigen::VectorXd y_prior = z_sub_fn(z, h_fn(x_prior));
  const Eigen::MatrixXd S_pred = H * ekf_.P * H.transpose();
  Eigen::MatrixXd R_yaw = Eigen::MatrixXd::Zero(dim_z, dim_z);
  Eigen::MatrixXd R_eff = Eigen::MatrixXd::Zero(dim_z, dim_z);
  bool any_yaw_hardened = false;

  for (int q = 0; q < m_vis; ++q) {
    const int c0 = 4 * q;
    const HardenedPlateR hr = harden_plate_R(
      S_pred.block<4, 4>(c0, c0), R_base.block<4, 4>(c0, c0), y_prior.segment<4>(c0), update_count_);
    R_yaw.block<4, 4>(c0, c0) = hr.R_yaw;
    R_eff.block<4, 4>(c0, c0) = hr.R_eff;
    if (hr.yaw_hardened) any_yaw_hardened = true;
  }

  const Eigen::MatrixXd S_eval = 0.5 * (S_pred + R_yaw + (S_pred + R_yaw).transpose());
  double e_pos = 1.0, e_rot = 1.0;
  if (m_vis == 2) {
    compute_channel_energies_8d(S_eval.topLeftCorner<8, 8>(), y_prior.head<8>(), e_pos, e_rot);
  } else {
    compute_channel_energies_4d(S_eval.topLeftCorner<4, 4>(), y_prior.head<4>(), e_pos, e_rot);
  }

  double nis_eval = 0.0;
  {
    Eigen::LDLT<Eigen::MatrixXd> ldlt_eval(S_eval);
    nis_eval = (ldlt_eval.info() == Eigen::Success) ? y_prior.dot(ldlt_eval.solve(y_prior)) : 1e6;
  }

  const bool fixed_geom = (name == ArmorName::outpost || name == ArmorName::base || armor_num_ == 1);
  const bool has_switch_or_dual = jumped || (m_vis >= 2) || (used_ids[primary_plate] != 0);
  const double chi2_95 = (m_vis == 2) ? kChi2_8_95 : kChi2_4_95;
  const double geom_nis_limit = 2.5 * chi2_95;
  double gamma_g = fixed_geom ? 0.0 : 1.0;
  double gamma_h = 0.0;
  if (!fixed_geom) {
    if (has_switch_or_dual && max_da < kMaxGeomDaRad && nis_eval < 40.0) {
      gamma_h = 1.0;
    }
    if (m_vis >= 2) {
      gamma_g = (max_da < kMaxGeomDaRad && nis_eval < geom_nis_limit) ? 1.0 : 0.0;
    } else if (!has_switch_or_dual || max_da >= kMaxGeomDaRad || nis_eval >= geom_nis_limit ||
               any_yaw_hardened) {
      gamma_g = 0.0;
    }
  }

  const Armor & primary_armor = *used_armors[primary_plate];
  ekf_.data["z_yaw"] = primary_armor.ypd_in_world[0];
  ekf_.data["z_pitch"] = primary_armor.ypd_in_world[1];
  ekf_.data["z_dist"] = primary_armor.ypd_in_world[2];
  ekf_.data["z_angle"] = primary_armor.ypr_in_world[0];

  const bool soft_recover = (single_reject_streak_ >= 1);
  const double hard_nis_gate =
    (update_count_ >= 5 && !soft_recover) ? ((m_vis == 2) ? 180.0 : 120.0) : 0.0;
  ekf_.update(z, H, R_eff, h_fn, z_sub_fn, hard_nis_gate, gamma_g, &R_yaw, gamma_h);

  if (ekf_.last_update_rejected) {
    single_reject_streak_++;
    return false;
  }
  single_reject_streak_ = 0;

  if (!fixed_geom) {
    ekf_.x[9] = std::clamp(ekf_.x[9], -0.10, 0.10);
    ekf_.x[10] = std::clamp(ekf_.x[10], -0.15, 0.15);
  }

  if (name != ArmorName::outpost && name != ArmorName::base && update_count_ >= 3) {
    update_adaptive_q(e_pos, e_rot, g_pos_, g_rot_);
  }
  ekf_.data["g_pos"] = g_pos_;
  ekf_.data["g_rot"] = g_rot_;
  ekf_.data["geom_gamma"] = gamma_g;

  const int id = used_ids[primary_plate];
  if (m_vis >= 2 || id != 0) jumped = true;
  is_switch_ = (id != last_id);
  if (is_switch_) switch_count_++;
  last_id = id;
  update_count_++;
  convergened();

  return true;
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

  // 前哨站特殊判断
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
