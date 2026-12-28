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
  if (yaml["center_aim_speed"]) {
    center_aim_speed_ = yaml["center_aim_speed"].as<double>();
  }
  if (yaml["center_aim_fire_deg"]) {
    center_aim_fire_rad_ = yaml["center_aim_fire_deg"].as<double>() / 57.3;
  }
  if (yaml["muzzle_height"]) muzzle_height_ = yaml["muzzle_height"].as<double>();
  if (yaml["default_bullet_speed"]) {
    default_bullet_speed_ = yaml["default_bullet_speed"].as<double>();
  }
  if (yaml["force_default_bullet_speed"]) {
    force_default_bullet_speed_ = yaml["force_default_bullet_speed"].as<bool>();
  }
  if (yaml["fire_delay_time"]) {
    fire_delay_time_ = yaml["fire_delay_time"].as<double>();
    shoot_offset_ =
      std::clamp(static_cast<int>(std::lround(fire_delay_time_ / DT)), 0, HALF_HORIZON - 1);
  }
  if (yaml["fire_pre_time"]) {
    fire_pre_time_ = std::max(0.0, yaml["fire_pre_time"].as<double>());
    pre_offset_ =
      std::clamp(static_cast<int>(std::lround(fire_pre_time_ / DT)), 0, shoot_offset_);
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

  // 高速自动锁中心模式迟滞切换（|w| >= center_aim_speed 进入，<= center_aim_speed - 0.8 退出）：
  // 转速 >= 6 rad/s 时单板仅存在 <=260ms，云台来回甩枪会浪费一半窗口并反复刹停拨弹盘；
  // 改锁旋转中心正面（跟平移不甩板），等板面转入正对扇区直接满速开火。
  const double abs_w = std::abs(x_init[7]);
  if (center_aim_speed_ > 0.0 && target.is_converged() && armor_num >= 2) {
    if (!center_aim_mode_ && abs_w >= center_aim_speed_) {
      center_aim_mode_ = true;
    } else if (center_aim_mode_ && abs_w <= std::max(0.0, center_aim_speed_ - 0.8)) {
      center_aim_mode_ = false;
    }
  } else {
    center_aim_mode_ = false;
  }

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
    if (center_aim_mode_) {
      yaw0 = aim_center_state(x_hit, armor_num, bullet_speed, &xyza_hit)(0);
      locked_plate_id_ = -1;
    } else {
      yaw0 = aim_state(x_hit, armor_num, bullet_speed, &xyza_hit, &hit_id, locked_plate_id_)(0);
      // 目标大幅跳变（切车）时释放旧板锁并重选，防止旧目标的 plate_id 影响新目标
      if (has_prev_yaw0_ && std::abs(tools::limit_rad(yaw0 - prev_yaw0_)) > 0.6) {
        locked_plate_id_ = -1;
        yaw0 = aim_state(x_hit, armor_num, bullet_speed, &xyza_hit, &hit_id, -1)(0);
      }
      locked_plate_id_ = hit_id;
    }
    {
      std::lock_guard<std::mutex> lk(debug_mtx_);
      debug_xyza = xyza_hit;
    }
    traj = get_trajectory(x_hit, armor_num, yaw0, bullet_speed, hit_id, center_aim_mode_);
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
  plan.center_aim = center_aim_mode_;

  if (center_aim_mode_) {
    // 锁中心模式：云台稳停在中心正面（无 51ms 动态甩枪滞后），
    // 按真实出弹+飞行到达时刻 (now - last_time + fire_delay_time + fly_time) 判断板面是否正对枪口
    const bool mpc_settled =
      std::hypot(
        traj(0, HALF_HORIZON) - yaw_solver_->work->x(0, HALF_HORIZON),
        traj(2, HALF_HORIZON) - pitch_solver_->work->x(0, HALF_HORIZON)) < fire_thresh_;
    const double img_age =
      std::clamp(tools::delta_time(std::chrono::steady_clock::now(), target.last_time()), 0.0, 0.25);
    const Eigen::VectorXd x_raw = target.ekf_x();
    const Eigen::VectorXd x_imp =
      extrapolate_x(x_raw, img_age + fire_delay_time_ + bullet_traj.fly_time);
    const double center_yaw_imp = std::atan2(x_imp[2], x_imp[0]);
    const double half_w = (target.armor_type == ArmorType::big) ? 0.115 : 0.0675;
    double min_da = 1e9;
    double matched_r = std::max(x_imp[8], 0.15);
    for (int id = 0; id < armor_num; ++id) {
      const double plate_yaw = tools::limit_rad(x_imp[6] + id * 2.0 * M_PI / armor_num);
      const double da = std::abs(tools::limit_rad(plate_yaw - center_yaw_imp));
      if (da < min_da) {
        min_da = da;
        const bool use_l = (armor_num == 4) && (id == 1 || id == 3);
        matched_r = std::max(use_l ? (x_imp[8] + x_imp[9]) : x_imp[8], 0.15);
      }
    }
    // 结合物理板宽(+17mm弹丸半径)与配置下限 center_aim_fire_rad_，保证高命中且给拨弹盘留足连续出弹时间
    const double geom_fire_rad = std::atan2(1.25 * (half_w + 0.0085), matched_r);
    const double fire_angle_tol = std::max(center_aim_fire_rad_, geom_fire_rad);
    plan.fire = mpc_settled && (min_da <= fire_angle_tol);
    plan.fire_traj_err_yaw =
      static_cast<float>(std::abs(traj(0, HALF_HORIZON) - yaw_solver_->work->x(0, HALF_HORIZON)));
  } else {
    // 距离自适应开火容差 + 进板提前枪预起转：
    //   - 收尾端仍检查到 HALF_HORIZON + shoot_offset_，保持切板前提前 fire_delay_time 停火不飞尾弹；
    //   - 进板端从 HALF_HORIZON + pre_offset_ 开始检查，离落稳仅剩 fire_pre_time 时提前发开火预起转拨弹盘。
    const double half_w = (target.armor_type == ArmorType::big) ? 0.115 : 0.0675;
    const double max_fire_thresh = (target.armor_type == ArmorType::big) ? 0.085 : 0.070;
    const double eff_fire_thresh = std::clamp(
      std::atan2(0.85 * half_w, std::max(min_dist, 0.45)), fire_thresh_, max_fire_thresh);
    bool fire_ok = true;
    for (int k = HALF_HORIZON + pre_offset_; k <= HALF_HORIZON + shoot_offset_; ++k) {
      if (
        std::hypot(
          traj(0, k) - yaw_solver_->work->x(0, k),
          traj(2, k) - pitch_solver_->work->x(0, k)) >= eff_fire_thresh) {
        fire_ok = false;
        break;
      }
    }
    plan.fire = fire_ok;
    const int k_entry = HALF_HORIZON + pre_offset_;
    plan.fire_traj_err_yaw =
      static_cast<float>(std::abs(traj(0, k_entry) - yaw_solver_->work->x(0, k_entry)));
  }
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
    center_aim_mode_ = false;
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

Eigen::Matrix<double, 2, 1> Planner::aim_center_state(
  const Eigen::VectorXd & x, int armor_num, double bullet_speed, Eigen::Vector4d * out_xyza) const
{
  const double center_dist = std::hypot(x[0], x[2]);
  const double center_yaw = std::atan2(x[2], x[0]);
  const double r_avg = (armor_num == 4) ? (x[8] + 0.5 * x[9]) : x[8];
  const double z_avg = (armor_num == 4) ? (x[4] + 0.5 * x[10]) : x[4];
  const double face_dist = std::max(center_dist - std::clamp(r_avg, 0.05, 0.55), 0.30);

  if (out_xyza != nullptr) {
    const double fx = x[0] - r_avg * std::cos(center_yaw);
    const double fy = x[2] - r_avg * std::sin(center_yaw);
    *out_xyza = Eigen::Vector4d(fx, fy, z_avg, center_yaw);
  }

  auto bullet_traj = tools::Trajectory(bullet_speed, face_dist, z_avg - muzzle_height_);
  if (bullet_traj.unsolvable) throw std::runtime_error("Unsolvable bullet trajectory!");
  return {tools::limit_rad(center_yaw + yaw_offset_), -bullet_traj.pitch - pitch_offset_};
}

Trajectory Planner::get_trajectory(
  const Eigen::VectorXd & x0, int armor_num, double yaw0, double bullet_speed, int hit_id,
  bool center_aim)
{
  auto extrapolate_x = [&](double tau) -> Eigen::VectorXd {
    Eigen::VectorXd out = x0;
    out[0] += x0[1] * tau;
    out[2] += x0[3] * tau;
    out[6] = tools::limit_rad(x0[6] + x0[7] * tau);
    return out;
  };

  // 预采样 [-HALF_HORIZON-1 .. HALF_HORIZON] 共 HORIZON+2 点及其板号：
  //   - center_aim=true：沿旋转中心正面平滑采样（跟平移不甩板，零锯齿跳变）
  //   - center_aim=false：正向传递 2.0 cm 切板迟滞，切板边界退回同板单边差分
  std::array<Eigen::Vector2d, HORIZON + 2> yp;
  std::array<int, HORIZON + 2> ids;
  if (center_aim) {
    for (int k = 0; k < HORIZON + 2; ++k) {
      const double tau = DT * (k - HALF_HORIZON - 1);
      yp[k] = aim_center_state(extrapolate_x(tau), armor_num, bullet_speed, nullptr);
      ids[k] = 0;
    }
  } else {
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