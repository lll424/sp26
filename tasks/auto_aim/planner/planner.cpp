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
  if (yaml["skip_plate_speed"]) {
    skip_plate_speed_ = std::max(0.0, yaml["skip_plate_speed"].as<double>());
  }
  if (yaml["skip_plate_span_deg"]) {
    const double span_deg = std::clamp(yaml["skip_plate_span_deg"].as<double>(), 25.0, 58.0);
    skip_plate_span_rad_ = span_deg / 57.2957795;
  }
  if (yaml["plate_switch_bias_deg"]) {
    const double bias_deg = std::clamp(yaml["plate_switch_bias_deg"].as<double>(), -30.0, 30.0);
    plate_switch_bias_rad_ = bias_deg / 57.2957795;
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

  // 低速平移平滑死区：抑制自车小陀螺偏心画圆导致的视差被 EKF 误判成目标平移并放大超调；
  // |v_xy| <= 0.20 m/s 衰减为 0，[0.20, 0.45] m/s 线性过渡，>= 0.45 m/s 全量外推不影响打跑动车。
  auto damp_low_vxy = [](Eigen::VectorXd & x) {
    constexpr double kVDeadLow = 0.20;
    constexpr double kVDeadHigh = 0.45;
    const double v_xy = std::hypot(x[1], x[3]);
    if (v_xy < kVDeadHigh) {
      const double s =
        (v_xy <= kVDeadLow) ? 0.0 : (v_xy - kVDeadLow) / (kVDeadHigh - kVDeadLow);
      x[1] *= s;
      x[3] *= s;
    }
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
    damp_low_vxy(x_init);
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

  // 高速隔一打一（单板从左打到右全程跟扫）迟滞切换：
  // 4板高转速下跳过中间板，在 180° 周期内用 C1 Hermite 丝滑回滑到入板边等待，将单板跟稳时间翻倍并把回甩加速度需求砍半。
  if (!center_aim_mode_ && skip_plate_speed_ > 0.0 && target.is_converged() && armor_num == 4) {
    if (!skip_plate_mode_ && abs_w >= skip_plate_speed_) {
      skip_plate_mode_ = true;
    } else if (skip_plate_mode_ && abs_w <= std::max(0.0, skip_plate_speed_ - 0.7)) {
      skip_plate_mode_ = false;
      skip_parity_ = -1;
    }
  } else {
    skip_plate_mode_ = false;
    skip_parity_ = -1;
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
  std::array<int, HORIZON> traj_ids{};
  try {
    Eigen::Vector4d xyza_hit = Eigen::Vector4d::Zero();
    if (center_aim_mode_) {
      yaw0 = aim_center_state(x_hit, armor_num, bullet_speed, &xyza_hit)(0);
      locked_plate_id_ = -1;
    } else if (skip_plate_mode_) {
      if (skip_parity_ < 0) {
        if (locked_plate_id_ >= 0) {
          skip_parity_ = locked_plate_id_ & 1;
        } else {
          int init_id = 0;
          aim_state(x_hit, armor_num, bullet_speed, nullptr, &init_id, -1);
          skip_parity_ = init_id & 1;
        }
      }
      yaw0 = aim_skip_state(x_hit, bullet_speed, skip_parity_, &xyza_hit, &hit_id)(0);
      if (has_prev_yaw0_ && std::abs(tools::limit_rad(yaw0 - prev_yaw0_)) > 0.6) {
        int init_id = 0;
        aim_state(x_hit, armor_num, bullet_speed, nullptr, &init_id, -1);
        skip_parity_ = init_id & 1;
        yaw0 = aim_skip_state(x_hit, bullet_speed, skip_parity_, &xyza_hit, &hit_id)(0);
      }
      if (hit_id >= 0) locked_plate_id_ = hit_id;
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
    traj = get_trajectory(
      x_hit, armor_num, yaw0, bullet_speed, hit_id, center_aim_mode_, skip_plate_mode_,
      std::max(0, skip_parity_), &traj_ids);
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
  plan.skip_plate = skip_plate_mode_;

  if (center_aim_mode_) {
    // 锁中心模式：云台稳停在中心正面（无 51ms 动态甩枪滞后），
    // 按真实出弹+飞行到达时刻 (now - last_time + fire_delay_time + fly_time) 判断板面是否正对枪口
    const bool mpc_settled =
      std::hypot(
        traj(0, HALF_HORIZON) - yaw_solver_->work->x(0, HALF_HORIZON),
        traj(2, HALF_HORIZON) - pitch_solver_->work->x(0, HALF_HORIZON)) < fire_thresh_;
    const double img_age =
      std::clamp(tools::delta_time(std::chrono::steady_clock::now(), target.last_time()), 0.0, 0.25);
    Eigen::VectorXd x_raw = target.ekf_x();
    damp_low_vxy(x_raw);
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
    // 结合物理板宽(+17mm弹丸半径)与配置下限 center_aim_fire_rad_，严格约束在板宽包络内确保高命中
    const double geom_fire_rad = std::atan2(1.00 * (half_w + 0.0085), matched_r);
    const double fire_angle_tol = std::max(center_aim_fire_rad_, geom_fire_rad);
    plan.fire = mpc_settled && (min_da <= fire_angle_tol);
    plan.fire_traj_err_yaw =
      static_cast<float>(std::abs(traj(0, HALF_HORIZON) - yaw_solver_->work->x(0, HALF_HORIZON)));
  } else {
    // 距离自适应开火容差 + 提前枪前瞻窗口 [k_entry, k_exit] 严格同板与速度收敛门控：
    //   - 当 fire_pre_time > 0 时（如 70ms 拨弹出弹延迟），在未来出弹时刻 k_entry = HALF_HORIZON + pre_offset_
    //     处提前检查板号、位置与速度收敛，实现进板前 70ms 提前起转拨弹盘（打提前枪），
    //     并在出板前 fire_delay_time（k_exit）处提前收火，让第一发到最后一发全部落在正对无遮挡区！
    const double half_w = (target.armor_type == ArmorType::big) ? 0.115 : 0.0675;
    const double max_fire_thresh = (target.armor_type == ArmorType::big) ? 0.085 : 0.070;
    const double eff_fire_thresh = std::clamp(
      std::atan2(0.85 * half_w, std::max(min_dist, 0.45)), fire_thresh_, max_fire_thresh);
    const int k_entry = std::min(HORIZON - 1, HALF_HORIZON + pre_offset_);
    const int k_exit = std::min(HORIZON - 1, std::max(k_entry, HALF_HORIZON + shoot_offset_));
    const int target_plate = traj_ids[k_entry];
    bool fire_ok = (target_plate >= 0);
    const int k_plate_lo = (pre_offset_ > 0) ? k_entry : std::max(0, HALF_HORIZON - 1);
    if (fire_ok) {
      for (int k = k_plate_lo; k <= k_exit; ++k) {
        if (traj_ids[k] != target_plate) {
          fire_ok = false;
          break;
        }
      }
    }
    if (fire_ok && abs_w > 1.0) {
      const double ref_vel = traj(1, k_entry);
      const double sol_vel = yaw_solver_->work->x(1, k_entry);
      if (std::abs(sol_vel - ref_vel) > 0.45 || (ref_vel * sol_vel < -0.05)) {
        fire_ok = false;
      }
    }
    if (fire_ok) {
      for (int k = k_entry; k <= k_exit; ++k) {
        if (
          std::hypot(
            traj(0, k) - yaw_solver_->work->x(0, k),
            traj(2, k) - pitch_solver_->work->x(0, k)) >= eff_fire_thresh) {
          fire_ok = false;
          break;
        }
      }
    }
    plan.fire = fire_ok;
    plan.in_pre_fire = fire_ok && (pre_offset_ > 0) && (traj_ids[HALF_HORIZON] != target_plate);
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
    skip_plate_mode_ = false;
    skip_parity_ = -1;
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
  // 旋转目标提前切板偏置：按旋转方向 sign(w) 把选板参考中心向入板侧前移 plate_switch_bias_rad_，
  // 抵消回甩 + 拨弹盘起转前摇，让连发弹群精准落在正对最宽的居中黄金窗口（而非滞后打最侧边斜板）。
  const double center_yaw = std::atan2(x[2], x[0]);
  const double w = x[7];
  const double abs_w = std::abs(w);
  const double bias_scale = std::clamp((abs_w - 1.0) / 2.0, 0.0, 1.0);
  const double w_sign = (w >= 0.0) ? 1.0 : -1.0;
  const double target_rel_angle = -w_sign * bias_scale * plate_switch_bias_rad_;
  // 静止时保留 ~2.9° 迟滞防 45° 临界线抖动；高速旋转时收敛为 ~1.7° 避免拖晚切板
  const double hyst_rad = (abs_w >= 1.0) ? 0.030 : 0.050;

  Eigen::Vector3d best_xyz = Eigen::Vector3d::Zero();
  double best_yaw = 0.0;
  double best_dist = 1e10;
  double min_score = 1e10;
  int best_id = 0;

  bool has_pref = false;
  Eigen::Vector3d pref_xyz = Eigen::Vector3d::Zero();
  double pref_yaw = 0.0;
  double pref_dist = 1e10;
  double pref_score = 1e10;

  for (int id = 0; id < armor_num; ++id) {
    const double angle = tools::limit_rad(x[6] + id * 2.0 * M_PI / armor_num);
    const bool use_l_h = (armor_num == 4) && (id == 1 || id == 3);
    const double r = use_l_h ? (x[8] + x[9]) : x[8];
    const double ax = x[0] - r * std::cos(angle);
    const double ay = x[2] - r * std::sin(angle);
    const double az = use_l_h ? (x[4] + x[10]) : x[4];
    const double dist = std::hypot(ax, ay);
    const double rel_angle = tools::limit_rad(angle - center_yaw);
    const double score = std::abs(tools::limit_rad(rel_angle - target_rel_angle));
    if (score < min_score) {
      min_score = score;
      best_dist = dist;
      best_xyz << ax, ay, az;
      best_yaw = angle;
      best_id = id;
    }
    if (id == preferred_id) {
      has_pref = true;
      pref_score = score;
      pref_dist = dist;
      pref_xyz << ax, ay, az;
      pref_yaw = angle;
    }
  }

  // 若优先保持的板与最优板角度差在迟滞带内，则保持锁定该板不跳变
  Eigen::Vector3d xyz = best_xyz;
  double yaw = best_yaw;
  double sel_dist = best_dist;
  int sel_id = best_id;
  if (has_pref && preferred_id != best_id && pref_score <= min_score + hyst_rad) {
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

Eigen::Matrix<double, 2, 1> Planner::aim_skip_state(
  const Eigen::VectorXd & x, double bullet_speed, int parity, Eigen::Vector4d * out_xyza,
  int * out_id) const
{
  const double center_yaw = std::atan2(x[2], x[0]);
  const double w = x[7];
  const double abs_w = std::max(std::abs(w), 0.5);
  const double w_sign = (w >= 0.0) ? 1.0 : -1.0;

  // 在顺旋转进度角 s = w_sign * (plate_angle - center_yaw) 上划定单板全程扫射窗 [s_in, s_out]
  const double bias = std::clamp(plate_switch_bias_rad_, -0.35, 0.35);
  const double s_in = std::clamp(-skip_plate_span_rad_ - bias, -1.20, -0.30);
  const double s_out = std::clamp(skip_plate_span_rad_ - bias, 0.30, 1.20);

  const int p = (parity & 1);
  const bool use_l_h = (p == 1);  // 对角两块板 (0,2) 或 (1,3) 半径与高度完全一致
  const int id0 = p;
  const int id1 = p + 2;

  auto wrap_back_from_out = [&](double s_val) -> double {
    double d = tools::limit_rad(s_out - s_val);
    if (d < 0.0) d += 2.0 * M_PI;
    return d;
  };

  const double ang0 = tools::limit_rad(x[6] + id0 * M_PI_2);
  const double s0 = w_sign * tools::limit_rad(ang0 - center_yaw);
  const double d0 = wrap_back_from_out(s0);

  const double ang1 = tools::limit_rad(x[6] + id1 * M_PI_2);
  const double s1 = w_sign * tools::limit_rad(ang1 - center_yaw);
  const double d1 = wrap_back_from_out(s1);

  const int active_id = (d0 <= d1) ? id0 : id1;
  const double d_back = (d0 <= d1) ? d0 : d1;
  const double s_active = s_out - d_back;  // ∈ (s_out - π, s_out]

  auto eval_plate = [&](const Eigen::VectorXd & xs, double rel_angle,
                        Eigen::Vector4d * xyza_out) -> Eigen::Vector2d {
    const double cy = std::atan2(xs[2], xs[0]);
    const double ang = tools::limit_rad(cy + rel_angle);
    const double r = use_l_h ? (xs[8] + xs[9]) : xs[8];
    const double az = use_l_h ? (xs[4] + xs[10]) : xs[4];
    const double ax = xs[0] - r * std::cos(ang);
    const double ay = xs[2] - r * std::sin(ang);
    const double dist = std::hypot(ax, ay);
    if (xyza_out != nullptr) {
      *xyza_out = Eigen::Vector4d(ax, ay, az, ang);
    }
    const double azim = std::atan2(ay, ax);
    auto btraj = tools::Trajectory(bullet_speed, dist, az - muzzle_height_);
    if (btraj.unsolvable) throw std::runtime_error("Unsolvable bullet trajectory!");
    return {tools::limit_rad(azim + yaw_offset_), -btraj.pitch - pitch_offset_};
  };

  // 1) 扫射段：s_active ∈ [s_in, s_out]，严格跟踪当前活跃板
  if (s_active >= s_in) {
    if (out_id != nullptr) *out_id = active_id;
    return eval_plate(x, w_sign * s_active, out_xyza);
  }

  // 2) 跳板回滑段：s_active ∈ (s_out - π, s_in)，用 C1 Hermite 三次样条从上一板出口(s_out)
  //    丝滑滑向下一对角板入口(s_in)，两端位置与切向角速度完全连续（零阶跃、半加速度），且禁火(id=-1)
  if (out_id != nullptr) *out_id = -1;
  const double gap_angle = std::max(s_in - (s_out - M_PI), 0.15);
  const double T_gap = gap_angle / abs_w;
  const double u = std::clamp((s_active - (s_out - M_PI)) / gap_angle, 0.0, 1.0);
  const double t_since_exit = u * T_gap;
  const double t_until_enter = (1.0 - u) * T_gap;

  auto shift_xy = [&](double dt_shift) -> Eigen::VectorXd {
    Eigen::VectorXd out = x;
    out[0] += x[1] * dt_shift;
    out[2] += x[3] * dt_shift;
    return out;
  };

  const Eigen::VectorXd x_exit = shift_xy(-t_since_exit);
  const Eigen::VectorXd x_enter = shift_xy(t_until_enter);
  const Eigen::Vector2d yp0 = eval_plate(x_exit, w_sign * s_out, nullptr);
  const Eigen::Vector2d yp1 = eval_plate(x_enter, w_sign * s_in, out_xyza);

  constexpr double kDtFd = 0.005;
  auto eval_vel = [&](const Eigen::VectorXd & xs, double rel0) -> Eigen::Vector2d {
    Eigen::VectorXd xm = xs;
    xm[0] -= xs[1] * kDtFd;
    xm[2] -= xs[3] * kDtFd;
    Eigen::VectorXd xp = xs;
    xp[0] += xs[1] * kDtFd;
    xp[2] += xs[3] * kDtFd;
    const Eigen::Vector2d a = eval_plate(xm, rel0 - w * kDtFd, nullptr);
    const Eigen::Vector2d b = eval_plate(xp, rel0 + w * kDtFd, nullptr);
    return {tools::limit_rad(b(0) - a(0)) / (2.0 * kDtFd), (b(1) - a(1)) / (2.0 * kDtFd)};
  };

  const Eigen::Vector2d v0 = eval_vel(x_exit, w_sign * s_out);
  const Eigen::Vector2d v1 = eval_vel(x_enter, w_sign * s_in);

  const double y0 = yp0(0);
  const double y1 = y0 + tools::limit_rad(yp1(0) - y0);
  const double p0 = yp0(1);
  const double p1 = yp1(1);

  const double u2 = u * u;
  const double u3 = u2 * u;
  const double h00 = 2.0 * u3 - 3.0 * u2 + 1.0;
  const double h10 = u3 - 2.0 * u2 + u;
  const double h01 = -2.0 * u3 + 3.0 * u2;
  const double h11 = u3 - u2;

  const double y_h = h00 * y0 + h10 * (T_gap * v0(0)) + h01 * y1 + h11 * (T_gap * v1(0));
  const double p_h = h00 * p0 + h10 * (T_gap * v0(1)) + h01 * p1 + h11 * (T_gap * v1(1));
  return {tools::limit_rad(y_h), p_h};
}

Trajectory Planner::get_trajectory(
  const Eigen::VectorXd & x0, int armor_num, double yaw0, double bullet_speed, int hit_id,
  bool center_aim, bool skip_plate, int skip_parity, std::array<int, HORIZON> * out_ids)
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
  //   - skip_plate=true：4板高速隔一打一（扫射段跟单板，回滑段 C1 Hermite 平滑插值且 id=-1）
  //   - 默认：正向传递切板迟滞，切板边界退回同板单边差分
  std::array<Eigen::Vector2d, HORIZON + 2> yp;
  std::array<int, HORIZON + 2> ids;
  if (center_aim) {
    for (int k = 0; k < HORIZON + 2; ++k) {
      const double tau = DT * (k - HALF_HORIZON - 1);
      yp[k] = aim_center_state(extrapolate_x(tau), armor_num, bullet_speed, nullptr);
      ids[k] = 0;
    }
  } else if (skip_plate) {
    for (int k = 0; k < HORIZON + 2; ++k) {
      const double tau = DT * (k - HALF_HORIZON - 1);
      yp[k] = aim_skip_state(extrapolate_x(tau), bullet_speed, skip_parity, nullptr, &ids[k]);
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
    if (skip_plate || (ids[k - 1] == ids[k] && ids[k + 1] == ids[k])) {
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
    if (out_ids != nullptr) (*out_ids)[i] = ids[k];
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