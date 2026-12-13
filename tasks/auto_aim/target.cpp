#include "target.hpp"

#include <numeric>

#include "tools/logger.hpp"
#include "tools/math_tools.hpp"

namespace auto_aim
{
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
  auto r = radius;
  priority = armor.priority;
  const Eigen::VectorXd & xyz = armor.xyz_in_world;
  const Eigen::VectorXd & ypr = armor.ypr_in_world;

  // 旋转中心的坐标
  auto center_x = xyz[0] + r * std::cos(ypr[0]);
  auto center_y = xyz[1] + r * std::sin(ypr[0]);
  auto center_z = xyz[2];

  // x vx y vy z vz a w r l h
  // a: angle
  // w: angular velocity
  // l: r2 - r1
  // h: z2 - z1
  Eigen::VectorXd x0{{center_x, 0, center_y, 0, center_z, 0, ypr[0], 0, r, 0, 0}};  //初始化预测量
  Eigen::MatrixXd P0 = P0_dig.asDiagonal();

  // 防止夹角求和出现异常值
  auto x_add = [](const Eigen::VectorXd & a, const Eigen::VectorXd & b) -> Eigen::VectorXd {
    Eigen::VectorXd c = a + b;
    c[6] = tools::limit_rad(c[6]);
    return c;
  };

  ekf_ = tools::ExtendedKalmanFilter(x0, P0, x_add);  //初始化滤波器（预测量、预测量协方差）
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
  if (this->convergened() && this->name == ArmorName::outpost && std::abs(this->ekf_.x[7]) > 2)
    this->ekf_.x[7] = this->ekf_.x[7] > 0 ? 2.51 : -2.51;

  ekf_.predict(F, Q, f);

  ekf_.data["dt"] = dt;
}

bool Target::update(const Armor & armor)
{
  // 装甲板匹配
  int id = 0;  // 必须初始化：下面的循环在极端情况下可能一次都不赋值
  auto min_angle_error = 1e10;
  const std::vector<Eigen::Vector4d> & xyza_list = armor_xyza_list();

  std::vector<std::pair<Eigen::Vector4d, int>> xyza_i_list;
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

  // 取前 min(3, armor_num_) 个distance最小的装甲板
  // 原来硬编码 3：armor_num_=1（single_armor_test）时会越界读 vector，行为未定义
  const int candidate_num = std::min(3, static_cast<int>(xyza_i_list.size()));
  for (int i = 0; i < candidate_num; i++) {
    const auto & xyza = xyza_i_list[i].first;
    Eigen::Vector3d ypd = tools::xyz2ypd(xyza.head(3));
    auto angle_error = std::abs(tools::limit_rad(armor.ypr_in_world[0] - xyza[3])) +
                       std::abs(tools::limit_rad(armor.ypd_in_world[0] - ypd[0]));

    if (std::abs(angle_error) < std::abs(min_angle_error)) {
      id = xyza_i_list[i].second;
      min_angle_error = angle_error;
    }
  }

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

std::vector<Eigen::Vector4d> Target::armor_xyza_list() const
{
  std::vector<Eigen::Vector4d> _armor_xyza_list;

  for (int i = 0; i < armor_num_; i++) {
    auto angle = tools::limit_rad(ekf_.x[6] + i * 2 * CV_PI / armor_num_);
    Eigen::Vector3d xyz = h_armor_xyz(ekf_.x, i);
    _armor_xyza_list.push_back({xyz[0], xyz[1], xyz[2], angle});
  }
  return _armor_xyza_list;
}

bool Target::diverged() const
{
  auto finite_ok = ekf_.x.allFinite();
  auto r_ok = ekf_.x[8] > 0.05 && ekf_.x[8] < 0.5;
  auto l_ok = ekf_.x[8] + ekf_.x[9] > 0.05 && ekf_.x[8] + ekf_.x[9] < 0.5;
  auto v_ok = std::hypot(ekf_.x[1], ekf_.x[3]) < 8.0 && std::abs(ekf_.x[5]) < 4.0;
  auto w_ok = std::abs(ekf_.x[7]) < 25.0;

  if (finite_ok && r_ok && l_ok && v_ok && w_ok) return false;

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
