#include "planner.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <vector>

#include "tinympc/admm.hpp"
#include "tools/math_tools.hpp"
#include "tools/trajectory.hpp"
#include "tools/yaml.hpp"

using namespace std::chrono_literals;

namespace auto_aim
{
Planner::Planner(const std::string & config_path)
{
  auto yaml = tools::load(config_path);
  yaw_offset_ = tools::read<double>(yaml, "yaw_offset") / 57.3;
  pitch_offset_ = tools::read<double>(yaml, "pitch_offset") / 57.3;
  fire_thresh_ = tools::read<double>(yaml, "fire_thresh");
  decision_speed_ = tools::read<double>(yaml, "decision_speed");
  high_speed_delay_time_ = tools::read<double>(yaml, "high_speed_delay_time");
  low_speed_delay_time_ = tools::read<double>(yaml, "low_speed_delay_time");
  if (yaml["yaw_friction_comp_deg"]) {
    yaw_friction_comp_rad_ = yaml["yaw_friction_comp_deg"].as<double>() / 57.3;
  }
  if (yaml["muzzle_height"]) muzzle_height_ = yaml["muzzle_height"].as<double>();
  if (yaml["default_bullet_speed"]) {
    default_bullet_speed_ = yaml["default_bullet_speed"].as<double>();
  }
  if (yaml["force_default_bullet_speed"]) {
    force_default_bullet_speed_ = yaml["force_default_bullet_speed"].as<bool>();
  }
  if (yaml["fire_delay_time"]) {
    const double fire_delay = yaml["fire_delay_time"].as<double>();
    shoot_offset_ = std::clamp(static_cast<int>(std::lround(fire_delay / DT)), 0, HALF_HORIZON - 1);
  }

  setup_yaw_solver(config_path);
  setup_pitch_solver(config_path);
}

Planner::~Planner()
{
  free_solver(yaw_solver_);
  free_solver(pitch_solver_);
}

void Planner::free_solver(TinySolver *& solver)
{
  if (solver == nullptr) return;
  delete solver->solution;
  delete solver->cache;
  delete solver->settings;
  delete solver->work;
  delete solver;
  solver = nullptr;
}

void Planner::reset_solver(TinySolver * solver)
{
  if (solver == nullptr || solver->work == nullptr) return;
  auto * w = solver->work;
  w->x.setZero();
  w->u.setZero();
  w->q.setZero();
  w->r.setZero();
  w->p.setZero();
  w->d.setZero();
  w->v.setZero();
  w->vnew.setZero();
  w->z.setZero();
  w->znew.setZero();
  w->g.setZero();
  w->y.setZero();
}

Plan Planner::plan(Target target, double bullet_speed)
{
  return plan_impl(target, bullet_speed, 0.0);
}

Plan Planner::plan_impl(const Target & target, double bullet_speed, double dt_future)
{
  // 0. Check bullet speed (含 NaN 防护)
  if (
    force_default_bullet_speed_ || !std::isfinite(bullet_speed) || bullet_speed < 10.0 ||
    bullet_speed > 30.0) {
    bullet_speed = default_bullet_speed_;
  }

  // 1. 纯运动学外推 11D 状态（支持任意正/负时间偏移 tau，地面目标不做 vz 线性外推避免红框下坠）
  auto extrapolate_x = [](const Eigen::VectorXd & x, double tau) -> Eigen::VectorXd {
    Eigen::VectorXd out = x;
    out[0] += x[1] * tau;
    out[2] += x[3] * tau;
    out[6] = tools::limit_rad(x[6] + x[7] * tau);
    return out;
  };

  // 2. 统一将基准状态前推 dt_future（age + delay_time）+ fly_time，彻底消除 target->predict(future) 的 vz 泄漏
  Eigen::VectorXd x_init = target.ekf_x();
  if (!x_init.allFinite() || x_init.size() < 11) return {false};
  if (!target.is_converged()) {
    x_init[1] = 0.0;
    x_init[3] = 0.0;
    x_init[5] = 0.0;
    x_init[7] = 0.0;
  } else {
    if (target.name == ArmorName::outpost && std::abs(x_init[7]) > 2.0) {
      x_init[7] = (x_init[7] > 0.0) ? 2.51 : -2.51;
    }
    if (dt_future > 0.0) {
      x_init = extrapolate_x(x_init, dt_future);
    }
  }

  const int armor_num = target.armor_num();
  if (armor_num <= 0) return {false};
  Eigen::Vector3d xyz = Eigen::Vector3d::Zero();
  double min_dist = 1e10;
  for (int id = 0; id < armor_num; ++id) {
    const double angle = tools::limit_rad(x_init[6] + id * 2.0 * M_PI / armor_num);
    const bool use_l_h = (armor_num == 4) && (id == 1 || id == 3);
    const double r = use_l_h ? (x_init[8] + x_init[9]) : x_init[8];
    const double ax = x_init[0] - r * std::cos(angle);
    const double ay = x_init[2] - r * std::sin(angle);
    const double az = use_l_h ? (x_init[4] + x_init[10]) : x_init[4];
    const double dist = std::hypot(ax, ay);
    if (dist < min_dist) {
      min_dist = dist;
      xyz << ax, ay, az;
    }
  }
  if (!std::isfinite(min_dist) || min_dist > 1e5) return {false};

  auto bullet_traj = tools::Trajectory(bullet_speed, min_dist, xyz.z() - muzzle_height_);
  if (bullet_traj.unsolvable || !std::isfinite(bullet_traj.fly_time)) {
    return {false};
  }
  const Eigen::VectorXd x_hit = extrapolate_x(x_init, bullet_traj.fly_time);

  // 3. 以 x_hit 为中心（i = HALF_HORIZON 对应 tau = 0），生成 [-0.50 s, +0.49 s] 参考轨迹
  double yaw0 = 0.0;
  int hit_id = -1;
  Trajectory traj;
  try {
    Eigen::Vector4d xyza_hit = Eigen::Vector4d::Zero();
    yaw0 = aim_state(x_hit, armor_num, bullet_speed, &xyza_hit, &hit_id, locked_plate_id_)(0);
    // 目标大幅跳变（切车）时释放旧板锁并重选，防止旧目标的 plate_id 影响新目标
    if (has_prev_yaw0_ && std::abs(tools::limit_rad(yaw0 - prev_yaw0_)) > 0.6) {
      locked_plate_id_ = -1;
      yaw0 = aim_state(x_hit, armor_num, bullet_speed, &xyza_hit, &hit_id, -1)(0);
    }
    locked_plate_id_ = hit_id;
    {
      std::lock_guard<std::mutex> lk(debug_mtx_);
      debug_xyza = xyza_hit;
    }
    traj = get_trajectory(x_hit, armor_num, yaw0, bullet_speed, hit_id);
  } catch (const std::exception & e) {
    tools::logger()->warn("Unsolvable target {:.2f}", bullet_speed);
    return {false};
  }
  if (!traj.allFinite() || !std::isfinite(yaw0)) return {false};

  // 目标切换或大幅跳变时清空 TinyMPC 残余对偶变量，防止旧帧热启动污染
  if (!has_prev_yaw0_ || std::abs(tools::limit_rad(yaw0 - prev_yaw0_)) > 0.6) {
    reset_solver(yaw_solver_);
    reset_solver(pitch_solver_);
  }
  prev_yaw0_ = yaw0;
  has_prev_yaw0_ = true;

  // 4. Solve yaw（更新 Xref 后必须先刷新 linear_cost，修复 ADMM iter-0 使用旧帧 Xref 污染对偶变量）
  Eigen::VectorXd x0(2);
  x0 << traj(0, 0), traj(1, 0);
  tiny_set_x0(yaw_solver_, x0);
  yaw_solver_->work->Xref = traj.block(0, 0, 2, HORIZON);
  update_linear_cost(yaw_solver_);
  tiny_solve(yaw_solver_);

  // 5. Solve pitch
  x0 << traj(2, 0), traj(3, 0);
  tiny_set_x0(pitch_solver_, x0);
  pitch_solver_->work->Xref = traj.block(2, 0, 2, HORIZON);
  update_linear_cost(pitch_solver_);
  tiny_solve(pitch_solver_);

  const double sol_yaw = yaw_solver_->work->x(0, HALF_HORIZON);
  const double sol_yaw_vel = yaw_solver_->work->x(1, HALF_HORIZON);
  const double sol_yaw_acc = std::clamp(
    static_cast<double>(yaw_solver_->solution->u(0, HALF_HORIZON)), -max_yaw_acc_, max_yaw_acc_);
  const double sol_pitch = pitch_solver_->work->x(0, HALF_HORIZON);
  const double sol_pitch_vel = pitch_solver_->work->x(1, HALF_HORIZON);
  const double sol_pitch_acc = std::clamp(
    static_cast<double>(pitch_solver_->solution->u(0, HALF_HORIZON)), -max_pitch_acc_,
    max_pitch_acc_);
  if (
    !std::isfinite(sol_yaw) || !std::isfinite(sol_yaw_vel) || !std::isfinite(sol_yaw_acc) ||
    !std::isfinite(sol_pitch) || !std::isfinite(sol_pitch_vel) || !std::isfinite(sol_pitch_acc)) {
    reset_solver(yaw_solver_);
    reset_solver(pitch_solver_);
    return {false};
  }

  Plan plan;
  plan.control = true;

  plan.target_yaw = tools::limit_rad(traj(0, HALF_HORIZON) + yaw0);
  plan.target_pitch = traj(2, HALF_HORIZON);

  // 库仑静摩擦/PID死区动态前馈补偿：
  // 静止(vel≈0)自动归零，跟转时按运动方向施加固定小角度补偿(tanh平滑)，
  // 将"固定死区静差"与"随转速线性增长的纯时间延迟"彻底解耦，实现低/中/高全转速自适应命中中心。
  const double fric_comp =
    (yaw_friction_comp_rad_ > 0.0) ? (yaw_friction_comp_rad_ * std::tanh(sol_yaw_vel / 0.08)) : 0.0;

  plan.yaw = tools::limit_rad(sol_yaw + yaw0 + fric_comp);
  plan.yaw_vel = sol_yaw_vel;
  plan.yaw_acc = sol_yaw_acc;

  plan.pitch = sol_pitch;
  plan.pitch_vel = sol_pitch_vel;
  plan.pitch_acc = sol_pitch_acc;

  plan.fire =
    std::hypot(
      traj(0, HALF_HORIZON + shoot_offset_) - yaw_solver_->work->x(0, HALF_HORIZON + shoot_offset_),
      traj(2, HALF_HORIZON + shoot_offset_) -
        pitch_solver_->work->x(0, HALF_HORIZON + shoot_offset_)) < fire_thresh_;
  return plan;
}

Plan Planner::plan(std::optional<Target> target, double bullet_speed)
{
  if (!target.has_value()) {
    if (has_prev_yaw0_) {
      reset_solver(yaw_solver_);
      reset_solver(pitch_solver_);
      has_prev_yaw0_ = false;
    }
    locked_plate_id_ = -1;
    return {false};
  }

  // 按目标转速 |w| 连续平滑插值动态延迟（消除在 decision_speed 处的阶跃跳变）
  const double abs_w = std::abs(target->ekf_x()[7]);
  const double alpha = (decision_speed_ > 1e-3) ? std::clamp(abs_w / decision_speed_, 0.0, 1.0) : 0.0;
  const double delay_time =
    low_speed_delay_time_ + alpha * (high_speed_delay_time_ - low_speed_delay_time_);
  const auto future =
    std::chrono::steady_clock::now() + std::chrono::microseconds(static_cast<int64_t>(delay_time * 1e6));
  const double dt_future = std::clamp(tools::delta_time(future, target->last_time()), 0.0, 0.5);

  return plan_impl(*target, bullet_speed, dt_future);
}

void Planner::setup_yaw_solver(const std::string & config_path)
{
  auto yaml = tools::load(config_path);
  max_yaw_acc_ = tools::read<double>(yaml, "max_yaw_acc");
  auto Q_yaw = tools::read<std::vector<double>>(yaml, "Q_yaw");
  auto R_yaw = tools::read<std::vector<double>>(yaml, "R_yaw");
  if (Q_yaw.size() < 2 || R_yaw.size() < 1) {
    throw std::runtime_error("[Planner] Q_yaw must have >=2 elements and R_yaw >=1 element");
  }

  Eigen::MatrixXd A{{1, DT}, {0, 1}};
  Eigen::MatrixXd B{{0}, {DT}};
  Eigen::VectorXd f{{0, 0}};
  Eigen::Matrix<double, 2, 1> Q(Q_yaw.data());
  Eigen::Matrix<double, 1, 1> R(R_yaw.data());
  if (tiny_setup(&yaw_solver_, A, B, f, Q.asDiagonal(), R.asDiagonal(), 1.0, 2, 1, HORIZON, 0) != 0) {
    throw std::runtime_error("[Planner] tiny_setup failed for yaw_solver");
  }

  Eigen::MatrixXd x_min = Eigen::MatrixXd::Constant(2, HORIZON, -1e17);
  Eigen::MatrixXd x_max = Eigen::MatrixXd::Constant(2, HORIZON, 1e17);
  Eigen::MatrixXd u_min = Eigen::MatrixXd::Constant(1, HORIZON - 1, -max_yaw_acc_);
  Eigen::MatrixXd u_max = Eigen::MatrixXd::Constant(1, HORIZON - 1, max_yaw_acc_);
  tiny_set_bound_constraints(yaw_solver_, x_min, x_max, u_min, u_max);

  yaw_solver_->settings->max_iter = 10;
}

void Planner::setup_pitch_solver(const std::string & config_path)
{
  auto yaml = tools::load(config_path);
  max_pitch_acc_ = tools::read<double>(yaml, "max_pitch_acc");
  auto Q_pitch = tools::read<std::vector<double>>(yaml, "Q_pitch");
  auto R_pitch = tools::read<std::vector<double>>(yaml, "R_pitch");
  if (Q_pitch.size() < 2 || R_pitch.size() < 1) {
    throw std::runtime_error("[Planner] Q_pitch must have >=2 elements and R_pitch >=1 element");
  }

  Eigen::MatrixXd A{{1, DT}, {0, 1}};
  Eigen::MatrixXd B{{0}, {DT}};
  Eigen::VectorXd f{{0, 0}};
  Eigen::Matrix<double, 2, 1> Q(Q_pitch.data());
  Eigen::Matrix<double, 1, 1> R(R_pitch.data());
  if (
    tiny_setup(&pitch_solver_, A, B, f, Q.asDiagonal(), R.asDiagonal(), 1.0, 2, 1, HORIZON, 0) !=
    0) {
    throw std::runtime_error("[Planner] tiny_setup failed for pitch_solver");
  }

  Eigen::MatrixXd x_min = Eigen::MatrixXd::Constant(2, HORIZON, -1e17);
  Eigen::MatrixXd x_max = Eigen::MatrixXd::Constant(2, HORIZON, 1e17);
  Eigen::MatrixXd u_min = Eigen::MatrixXd::Constant(1, HORIZON - 1, -max_pitch_acc_);
  Eigen::MatrixXd u_max = Eigen::MatrixXd::Constant(1, HORIZON - 1, max_pitch_acc_);
  tiny_set_bound_constraints(pitch_solver_, x_min, x_max, u_min, u_max);

  pitch_solver_->settings->max_iter = 10;
}

Eigen::Matrix<double, 2, 1> Planner::aim_state(
  const Eigen::VectorXd & x, int armor_num, double bullet_speed, Eigen::Vector4d * out_xyza,
  int * out_id, int preferred_id) const
{
  constexpr double kPlateSwitchHystM = 0.020;  // 2.0 cm 切板距离迟滞（约 2.8°），消除 45° 临界线红框左右横跳
  Eigen::Vector3d best_xyz = Eigen::Vector3d::Zero();
  double best_yaw = 0.0;
  double min_dist = 1e10;
  int best_id = 0;

  bool has_pref = false;
  Eigen::Vector3d pref_xyz = Eigen::Vector3d::Zero();
  double pref_yaw = 0.0;
  double pref_dist = 1e10;

  for (int id = 0; id < armor_num; ++id) {
    const double angle = tools::limit_rad(x[6] + id * 2.0 * M_PI / armor_num);
    const bool use_l_h = (armor_num == 4) && (id == 1 || id == 3);
    const double r = use_l_h ? (x[8] + x[9]) : x[8];
    const double ax = x[0] - r * std::cos(angle);
    const double ay = x[2] - r * std::sin(angle);
    const double az = use_l_h ? (x[4] + x[10]) : x[4];
    const double dist = std::hypot(ax, ay);
    if (dist < min_dist) {
      min_dist = dist;
      best_xyz << ax, ay, az;
      best_yaw = angle;
      best_id = id;
    }
    if (id == preferred_id) {
      has_pref = true;
      pref_dist = dist;
      pref_xyz << ax, ay, az;
      pref_yaw = angle;
    }
  }

  // 若优先保持的板仅比最近板远 <= 2.0 cm，则保持锁定该板不跳变
  Eigen::Vector3d xyz = best_xyz;
  double yaw = best_yaw;
  double sel_dist = min_dist;
  int sel_id = best_id;
  if (has_pref && preferred_id != best_id && pref_dist <= min_dist + kPlateSwitchHystM) {
    xyz = pref_xyz;
    yaw = pref_yaw;
    sel_dist = pref_dist;
    sel_id = preferred_id;
  }

  if (out_xyza != nullptr) {
    *out_xyza = Eigen::Vector4d(xyz.x(), xyz.y(), xyz.z(), yaw);
  }
  if (out_id != nullptr) {
    *out_id = sel_id;
  }

  auto azim = std::atan2(xyz.y(), xyz.x());
  auto bullet_traj = tools::Trajectory(bullet_speed, sel_dist, xyz.z() - muzzle_height_);
  if (bullet_traj.unsolvable) throw std::runtime_error("Unsolvable bullet trajectory!");

  return {tools::limit_rad(azim + yaw_offset_), -bullet_traj.pitch - pitch_offset_};
}

Trajectory Planner::get_trajectory(
  const Eigen::VectorXd & x0, int armor_num, double yaw0, double bullet_speed, int hit_id)
{
  auto extrapolate_x = [&](double tau) -> Eigen::VectorXd {
    Eigen::VectorXd out = x0;
    out[0] += x0[1] * tau;
    out[2] += x0[3] * tau;
    out[6] = tools::limit_rad(x0[6] + x0[7] * tau);
    return out;
  };

  // 预采样 [-HALF_HORIZON-1 .. HALF_HORIZON] 共 HORIZON+2 点及其板号，
  // 沿时间正向传递 2.0 cm 切板迟滞，保证整个预测窗与当前锁定板一致、无临界角闪跳，
  // 且切板边界退回同板单边差分，杜绝切板瞬间向 MPC 注入虚假初速尖峰。
  std::array<Eigen::Vector2d, HORIZON + 2> yp;
  std::array<int, HORIZON + 2> ids;
  int cur_pref = (std::abs(x0[7]) < 0.2) ? hit_id : -1;
  for (int k = 0; k < HORIZON + 2; ++k) {
    const double tau = DT * (k - HALF_HORIZON - 1);
    yp[k] = aim_state(extrapolate_x(tau), armor_num, bullet_speed, nullptr, &ids[k], cur_pref);
    cur_pref = ids[k];
  }
  // 确保中心点 tau=0 (k = HALF_HORIZON + 1) 与 hit_id / yaw0 严格对齐
  constexpr int kMid = HALF_HORIZON + 1;
  if (hit_id >= 0 && hit_id < armor_num && ids[kMid] != hit_id) {
    int p = hit_id;
    for (int k = kMid; k < HORIZON + 2; ++k) {
      const double tau = DT * (k - HALF_HORIZON - 1);
      yp[k] = aim_state(extrapolate_x(tau), armor_num, bullet_speed, nullptr, &ids[k], p);
      p = ids[k];
    }
  }

  Trajectory traj;
  for (int i = 0; i < HORIZON; ++i) {
    const int k = i + 1;
    double yaw_vel = 0.0;
    double pitch_vel = 0.0;
    if (ids[k - 1] == ids[k] && ids[k + 1] == ids[k]) {
      yaw_vel = tools::limit_rad(yp[k + 1](0) - yp[k - 1](0)) / (2.0 * DT);
      pitch_vel = (yp[k + 1](1) - yp[k - 1](1)) / (2.0 * DT);
    } else if (ids[k + 1] == ids[k]) {
      yaw_vel = tools::limit_rad(yp[k + 1](0) - yp[k](0)) / DT;
      pitch_vel = (yp[k + 1](1) - yp[k](1)) / DT;
    } else if (ids[k - 1] == ids[k]) {
      yaw_vel = tools::limit_rad(yp[k](0) - yp[k - 1](0)) / DT;
      pitch_vel = (yp[k](1) - yp[k - 1](1)) / DT;
    }
    traj.col(i) << tools::limit_rad(yp[k](0) - yaw0), yaw_vel, yp[k](1), pitch_vel;
  }

  // 从 HALF_HORIZON 向两侧连续解缠相对 yaw，避免近距高速跨 ±π 出现 2π 跳变
  traj(0, HALF_HORIZON) = tools::limit_rad(yp[HALF_HORIZON + 1](0) - yaw0);
  for (int i = HALF_HORIZON + 1; i < HORIZON; ++i) {
    traj(0, i) = traj(0, i - 1) + tools::limit_rad(yp[i + 1](0) - yp[i](0));
  }
  for (int i = HALF_HORIZON - 1; i >= 0; --i) {
    traj(0, i) = traj(0, i + 1) + tools::limit_rad(yp[i + 1](0) - yp[i + 2](0));
  }

  return traj;
}

}  // namespace auto_aim