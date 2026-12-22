#include "aimer.hpp"

#include <yaml-cpp/yaml.h>

#include <algorithm>
#include <cmath>
#include <vector>

#include "tools/logger.hpp"
#include "tools/math_tools.hpp"
#include "tools/trajectory.hpp"

namespace auto_aim
{
Aimer::Aimer(const std::string & config_path)
: left_yaw_offset_(std::nullopt), right_yaw_offset_(std::nullopt)
{
  auto yaml = YAML::LoadFile(config_path);
  yaw_offset_ = yaml["yaw_offset"].as<double>() / 57.3;        // degree to rad
  pitch_offset_ = yaml["pitch_offset"].as<double>() / 57.3;    // degree to rad
  comming_angle_ = yaml["comming_angle"].as<double>() / 57.3;  // degree to rad
  leaving_angle_ = yaml["leaving_angle"].as<double>() / 57.3;  // degree to rad
  high_speed_delay_time_ = yaml["high_speed_delay_time"].as<double>();
  low_speed_delay_time_ = yaml["low_speed_delay_time"].as<double>();
  decision_speed_ = yaml["decision_speed"].as<double>();
  if (yaml["left_yaw_offset"].IsDefined() && yaml["right_yaw_offset"].IsDefined()) {
    left_yaw_offset_ = yaml["left_yaw_offset"].as<double>() / 57.3;    // degree to rad
    right_yaw_offset_ = yaml["right_yaw_offset"].as<double>() / 57.3;  // degree to rad
    tools::logger()->info("[Aimer] successfully loading shootmode");
  }

  // 枪口竖直偏移（m），枪口比相机高为正。用于让弹道解算从枪口出发，
  // 彻底解决「枪口比相机高导致实弹偏高」的问题（随距离变化的角偏，pitch_offset 补不了）。
  if (yaml["muzzle_height"]) muzzle_height_ = yaml["muzzle_height"].as<double>();
}

io::Command Aimer::aim(
  const std::list<Target> & targets, std::chrono::steady_clock::time_point timestamp,
  double bullet_speed, bool to_now)
{
  auto publish_debug = [&](const AimPoint & ap) {
    std::lock_guard<std::mutex> lk(debug_mtx_);
    debug_aim_point = ap;
  };

  if (targets.empty()) {
    // 丢目标时清空跨帧滤波与限幅记忆，避免重新锁定新目标时继承旧高度/旧角度拖慢跟手
    has_z_lp_ = false;
    has_last_aim_time_ = false;
    was_static_ = false;
    is_spin_mode_ = false;
    lock_id_ = -1;
    vz_filtered_ = 0.0;
    has_last_cmd_ = false;
    publish_debug(AimPoint{});
    return {false, false, 0, 0};
  }
  const Target & target = targets.front();

  // 高度锚点：在【任何 predict 之前】给 EKF 状态拍个快照（2026-11-21）
  // 为什么不用 predict 出来的 z：那一步是 z += vz*dt，而 vz 的观测噪声
  // （装甲板只有 56mm 高，垂直方向像素少）峰值能到 1.5m/s，比真实垂直运动还大。
  // 一旦直接用它，会形成正反馈：
  //   z 偏 -> pitch 变大 -> fly_time 变长 -> 下一次 predict 的 dt 更大 -> z 更偏
  // 实测 aim_z 的 sigma 只有 1cm，峰峰值却有 38cm，而 EKF 的 z 只跳 1mm。
  // 所以 z 的基数一律取预测前的值，垂直提前量单独用滤波后的 vz 补（见下）。
  const Eigen::VectorXd ekf_x_before = target.ekf_x();
  const double z_anchor = ekf_x_before[4];
  const double h_anchor = ekf_x_before[10];

  // vz 的噪声处理（2026-11-21）
  // 观测噪声峰值能到 1.5m/s，比真实垂直运动（通常 <0.3m/s）还大。
  // 三层处理：
  //   ① 限幅：去掉物理上不可能的尖峰
  //   ② 静止判定：整体速度很小时，垂直提前量直接归零
  //      —— 静止目标本来就不需要提前量，此时 vz 的任何非零值都是噪声。
  //         实测低通后仍有 0.28m/s 残留，乘 fly_time 后是 2.8cm 抖动
  //         （在原图上约 33 像素，肉眼明显）。这一层把它彻底清零。
  //   ③ 一阶低通：目标在动时，把快变的观测噪声和慢变的真实运动分开
  constexpr double VZ_LIMIT = 0.8;      // m/s，车体垂直运动的物理上限
  constexpr double VZ_TAU = 0.05;       // s，低通时间常数
  constexpr double STATIC_SPEED = 0.2;  // m/s，进入静止的阈值
  constexpr double MOVING_SPEED = 0.3;  // m/s，退出静止的阈值（迟滞）

  double vz_raw = std::clamp(ekf_x_before[5], -VZ_LIMIT, VZ_LIMIT);

  // 静止判定只看水平速度：
  // 如果连 vz 一起算进来，单个观测尖峰（限幅后仍有 0.8）就会让判定变成"在动"，
  // 于是尖峰又进了滤波器 —— 那就白判了。而 RM 赛场上不存在"水平静止、垂直高速"
  // 的目标，所以只用 vx/vy 判断是安全的。
  //
  // 双阈值迟滞：已经静止就用 0.3 才退出，还没静止就用 0.2 才进入。
  // 单阈值会让速度刚好在 0.2 附近的目标在两种模式间反复切换，
  // 导致 vz_filtered 在 0 和真实值之间跳，反而制造新的抖动。
  const double vx_b = ekf_x_before[1], vy_b = ekf_x_before[3];
  const double speed2 = vx_b * vx_b + vy_b * vy_b;
  const double enter2 = STATIC_SPEED * STATIC_SPEED;
  const double exit2 = MOVING_SPEED * MOVING_SPEED;
  const bool is_static = was_static_ ? (speed2 < exit2) : (speed2 < enter2);
  was_static_ = is_static;

  auto now_tp = std::chrono::steady_clock::now();
  const double dt_f = has_last_aim_time_ ? tools::delta_time(now_tp, last_aim_time_) : 0.0;
  const bool dt_ok = (dt_f > 1e-4 && dt_f < 0.5);  // 间隔异常（重启/卡顿）时跳过

  // 静止时对中心高度做轻量低通，压掉毫米级微抖；
  // 一旦高度发生真实突变（超过 Z_SNAP=3cm），立刻直通跟随不拖尾。
  constexpr double Z_TAU = 0.06;   // s，轻量低通时间常数（原 0.2s 在突变时拖尾明显）
  constexpr double Z_SNAP = 0.03;  // m，高度跳变超过 3cm 视为真实变化，立即跟上
  double z_use = z_anchor;
  if (is_static) {
    if (has_z_lp_ && dt_ok && std::abs(z_anchor - z_lp_) <= Z_SNAP) {
      const double a_z = dt_f / (Z_TAU + dt_f);
      z_lp_ += a_z * (z_anchor - z_lp_);
    } else {
      z_lp_ = z_anchor;
      has_z_lp_ = true;
    }
    z_use = z_lp_;
  } else {
    z_lp_ = z_anchor;  // 运动时直接跟随
    has_z_lp_ = true;
  }

  if (is_static) {
    // 静止：垂直提前量直接清零，红框绝对不动
    vz_filtered_ = 0.0;
  } else if (has_last_aim_time_) {
    if (dt_ok) {
      double alpha = dt_f / (VZ_TAU + dt_f);
      vz_filtered_ += alpha * (vz_raw - vz_filtered_);
    }
  } else {
    vz_filtered_ = vz_raw;  // 首帧直接取原值
  }
  last_aim_time_ = now_tp;
  has_last_aim_time_ = true;

  // 高度还原 + 垂直提前量：z = 静止低通后的中心高度(+h) + 滤波后的 vz × 飞行时间
  //   0/2 号板 -> 基数 = 中心
  //   1/3 号板 -> 基数 = 中心 + h
  // 基数用预测前的 x[4]（静止时再过一层低通），避免把观测噪声引进来的 z 当基准（那会自证）。
  //
  // 垂直提前量限幅 ±MAX_Z_LEAD（2026-12-13）：
  //   原做法是迭代中高度偏离首帧 >5cm 就整体退回首帧结果，但首帧没有算子弹飞行时间，
  //   退回等于把水平提前量也一起丢掉，远距离运动目标的红框会在"有/无提前量"间来回跳。
  //   迭代里高度变化只来自 vz×飞行时间这一项，所以直接在这里限幅，水平提前量不受影响。
  constexpr double MAX_Z_LEAD = 0.05;  // m
  auto restore_z = [&](AimPoint & ap, double fly_time) {
    if (!ap.valid || ap.id < 0) return;
    const bool use_h = (ap.id == 1 || ap.id == 3);
    const double ft = std::min(fly_time, 0.5);  // 防止迭代里飞时长发散
    const double z_lead = std::clamp(vz_filtered_ * ft, -MAX_Z_LEAD, MAX_Z_LEAD);
    ap.xyza[2] = z_use + (use_h ? h_anchor : 0.0) + z_lead;
  };

  const int armor_num = std::max(1, target.armor_num());
  const bool target_jumped = target.jumped;
  const ArmorName target_name = target.name;
  const bool target_converged = target.is_converged();
  const auto target_t = target.last_time();

  double delay_time =
    std::abs(ekf_x_before[7]) > decision_speed_ ? high_speed_delay_time_ : low_speed_delay_time_;

  if (bullet_speed < 14) bullet_speed = 23;

  // 考虑 detector 和 tracker 所消耗的时间，此外假设 aimer 的用时可忽略不计
  auto future = timestamp;
  if (to_now) {
    const double dt = tools::delta_time(std::chrono::steady_clock::now(), timestamp) + delay_time;
    future += std::chrono::microseconds(static_cast<long long>(dt * 1e6));
  } else {
    const double dt = 0.005 + delay_time;  // detector-aimer 耗时 0.005 + 发弹延时
    future += std::chrono::microseconds(static_cast<long long>(dt * 1e6));
  }

  // 零拷贝 11 维线性外推：弹道迭代只用融合状态向量 x，无需拷贝含 6 个 EKF 的整套 Target 对象
  const double base_dt = std::max(0.0, tools::delta_time(future, target_t));
  auto predict_state = [&](double dt_s) -> Eigen::VectorXd {
    Eigen::VectorXd x = ekf_x_before;
    if (target_converged && target_name == ArmorName::outpost && std::abs(x[7]) > 2.0) {
      x[7] = (x[7] > 0.0) ? 2.51 : -2.51;
    }
    if (dt_s > 0.0) {
      x[0] += x[1] * dt_s;
      x[2] += x[3] * dt_s;
      x[4] += x[5] * dt_s;
      x[6] = tools::limit_rad(x[6] + x[7] * dt_s);
    }
    return x;
  };

  const Eigen::VectorXd x_future = predict_state(base_dt);
  AimPoint aim_point0 =
    choose_aim_point_state(x_future, armor_num, target_jumped, target_name, /*commit_state=*/false);
  restore_z(aim_point0, 0.0);  // 首帧还没有飞时长，先不加垂直提前量
  if (!aim_point0.valid) {
    publish_debug(aim_point0);
    return {false, false, 0, 0};
  }

  Eigen::Vector3d xyz0 = aim_point0.xyza.head(3);
  auto d0 = std::sqrt(xyz0[0] * xyz0[0] + xyz0[1] * xyz0[1]);
  // 枪口偏移修正：弹道 h 以枪口为出发点。枪口比相机高 muzzle_height_，
  // 目标相对枪口的竖直高度 = 目标相对相机 - muzzle_height_。
  tools::Trajectory trajectory0(bullet_speed, d0, xyz0[2] - muzzle_height_);
  if (trajectory0.unsolvable) {
    tools::logger()->debug(
      "[Aimer] Unsolvable trajectory0: {:.2f} {:.2f} {:.2f}", bullet_speed, d0, xyz0[2]);
    aim_point0.valid = false;
    publish_debug(aim_point0);
    return {false, false, 0, 0};
  }

  // 迭代求解飞行时间 (最多10次，收敛条件：相邻两次fly_time差 <0.001)
  double prev_fly_time = trajectory0.fly_time;
  tools::Trajectory current_traj = trajectory0;
  AimPoint best_aim_point = aim_point0;
  Eigen::VectorXd final_x = x_future;

  for (int iter = 0; iter < 10; ++iter) {
    // 预测目标在 future + prev_fly_time 时刻的位置（纯 11D 向量外推，零堆分配）
    const Eigen::VectorXd x_iter = predict_state(base_dt + prev_fly_time);
    AimPoint aim_point =
      choose_aim_point_state(x_iter, armor_num, target_jumped, target_name, /*commit_state=*/false);
    restore_z(aim_point, prev_fly_time);
    if (!aim_point.valid) {
      publish_debug(aim_point);
      return {false, false, 0, 0};
    }

    Eigen::Vector3d xyz = aim_point.xyza.head(3);
    double d = std::sqrt(xyz.x() * xyz.x() + xyz.y() * xyz.y());
    current_traj = tools::Trajectory(bullet_speed, d, xyz.z() - muzzle_height_);

    if (current_traj.unsolvable) {
      tools::logger()->debug(
        "[Aimer] Unsolvable trajectory in iter {}: speed={:.2f}, d={:.2f}, z={:.2f}", iter + 1,
        bullet_speed, d, xyz.z());
      aim_point.valid = false;
      publish_debug(aim_point);
      return {false, false, 0, 0};
    }

    best_aim_point = aim_point;
    final_x = x_iter;

    if (std::abs(current_traj.fly_time - prev_fly_time) < 0.001) {
      break;
    }
    prev_fly_time = current_traj.fly_time;
  }

  // 收敛后只提交一次选板迟滞状态（lock_id_ / is_spin_mode_），避免迭代中途来回污染状态
  best_aim_point =
    choose_aim_point_state(final_x, armor_num, target_jumped, target_name, /*commit_state=*/true);
  restore_z(best_aim_point, current_traj.fly_time);
  publish_debug(best_aim_point);

  // 计算最终角度（规范化到 [-π, π]）
  Eigen::Vector3d final_xyz = best_aim_point.xyza.head(3);
  double yaw = tools::limit_rad(std::atan2(final_xyz.y(), final_xyz.x()) + yaw_offset_);
  double pitch = -(current_traj.pitch + pitch_offset_);  //世界坐标系下pitch向上为负

  // 解析计算最终瞄准装甲板的世界系角速度（rad/s），用于速度前馈：
  // 直接由 EKF 车心速度 + 旋转切向速度解析求导，零微分噪点且切板瞬间无尖峰。
  double yaw_vel = 0.0;
  double pitch_vel = 0.0;
  {
    const Eigen::VectorXd & fx = final_x;
    const double fa = best_aim_point.xyza[3];
    const bool use_l = (armor_num == 4) && (best_aim_point.id == 1 || best_aim_point.id == 3);
    const double fr = use_l ? (fx[8] + fx[9]) : fx[8];
    // armor_x = xc - r cos(a), armor_y = yc - r sin(a) -> 导数如下
    const double vax = fx[1] + fr * fx[7] * std::sin(fa);
    const double vay = fx[3] - fr * fx[7] * std::cos(fa);
    const double vaz = vz_filtered_;  // 静止时已自动清零，避免垂直噪声前馈

    const double rho2 = final_xyz.x() * final_xyz.x() + final_xyz.y() * final_xyz.y();
    const double rho = std::sqrt(std::max(rho2, 1e-4));
    const double dz_m = final_xyz.z() - muzzle_height_;
    const double r3d2 = std::max(rho2 + dz_m * dz_m, 1e-4);

    const double yv = (final_xyz.x() * vay - final_xyz.y() * vax) / std::max(rho2, 1e-4);
    const double rho_dot = (final_xyz.x() * vax + final_xyz.y() * vay) / rho;
    const double pv = -(rho * vaz - dz_m * rho_dot) / r3d2;  // 世界系 pitch 下正上负
    if (std::isfinite(yv)) yaw_vel = std::clamp(yv, -10.0, 10.0);
    if (std::isfinite(pv)) pitch_vel = std::clamp(pv, -6.0, 6.0);
  }

  // 输出限幅（2026-11-21 加）
  constexpr double MAX_STEP = 8.0 / 57.3;  // rad
  if (has_last_cmd_) {
    double dyaw = tools::limit_rad(yaw - last_yaw_);
    if (std::abs(dyaw) > MAX_STEP) {
      yaw = tools::limit_rad(last_yaw_ + (dyaw > 0 ? MAX_STEP : -MAX_STEP));
    }
    double dpitch = pitch - last_pitch_;
    if (std::abs(dpitch) > MAX_STEP) pitch = last_pitch_ + (dpitch > 0 ? MAX_STEP : -MAX_STEP);
  }
  last_yaw_ = yaw;
  last_pitch_ = pitch;
  has_last_cmd_ = true;

  return {true, false, yaw, pitch, 0.0, yaw_vel, pitch_vel};
}

io::Command Aimer::aim(
  const std::list<Target> & targets, std::chrono::steady_clock::time_point timestamp,
  double bullet_speed, io::ShootMode shoot_mode, bool to_now)
{
  double yaw_offset;
  if (shoot_mode == io::left_shoot && left_yaw_offset_.has_value()) {
    yaw_offset = left_yaw_offset_.value();
  } else if (shoot_mode == io::right_shoot && right_yaw_offset_.has_value()) {
    yaw_offset = right_yaw_offset_.value();
  } else {
    yaw_offset = yaw_offset_;
  }

  auto command = aim(targets, timestamp, bullet_speed, to_now);
  command.yaw = tools::limit_rad(command.yaw - yaw_offset_ + yaw_offset);

  return command;
}

AimPoint Aimer::choose_aim_point_state(
  const Eigen::VectorXd & ekf_x, int armor_num, bool jumped, ArmorName name, bool commit_state)
{
  std::vector<Eigen::Vector4d> armor_xyza_list;
  armor_xyza_list.reserve(armor_num);
  for (int i = 0; i < armor_num; ++i) {
    const double angle = tools::limit_rad(ekf_x[6] + i * 2.0 * CV_PI / armor_num);
    const bool use_lh = (armor_num == 4) && (i == 1 || i == 3);
    const double r = use_lh ? (ekf_x[8] + ekf_x[9]) : ekf_x[8];
    const double ax = ekf_x[0] - r * std::cos(angle);
    const double ay = ekf_x[2] - r * std::sin(angle);
    const double az = use_lh ? (ekf_x[4] + ekf_x[10]) : ekf_x[4];
    armor_xyza_list.push_back({ax, ay, az, angle});
  }

  // 如果装甲板未发生过跳变，则只有当前装甲板的位置已知
  if (!jumped) return {true, armor_xyza_list[0], 0};

  // 整车旋转中心的球坐标yaw
  auto center_yaw = std::atan2(ekf_x[2], ekf_x[0]);

  // 如果delta_angle为0，则该装甲板中心和整车中心的连线在世界坐标系的xy平面过原点
  std::vector<double> delta_angle_list;
  delta_angle_list.reserve(armor_num);
  for (int i = 0; i < armor_num; i++) {
    auto delta_angle = tools::limit_rad(armor_xyza_list[i][3] - center_yaw);
    delta_angle_list.emplace_back(delta_angle);
  }

  // 小陀螺模式迟滞判定：|w| > 2.0 进入，|w| < 1.2 退出，避免在 2.0 附近反复横跳
  const double abs_w = std::abs(ekf_x[7]);
  bool spin_mode = is_spin_mode_;
  if (name == ArmorName::outpost) {
    spin_mode = true;
  } else {
    spin_mode = spin_mode ? (abs_w >= 1.2) : (abs_w > 2.0);
  }
  if (commit_state) is_spin_mode_ = spin_mode;

  // 不考虑小陀螺
  if (!spin_mode) {
    // 选择在可射击范围内的装甲板
    std::vector<int> id_list;
    for (int i = 0; i < armor_num; i++) {
      if (std::abs(delta_angle_list[i]) > 60 / 57.3) continue;
      id_list.push_back(i);
    }
    // 绝无可能
    if (id_list.empty()) {
      tools::logger()->warn("Empty id list!");
      return {false, armor_xyza_list[0], 0};
    }

    // 锁定模式：防止在两个都呈45度的装甲板之间来回切换
    if (id_list.size() > 1) {
      int id0 = id_list[0], id1 = id_list[1];
      int cur_lock = static_cast<int>(lock_id_);
      if (cur_lock != id0 && cur_lock != id1) {
        cur_lock = (std::abs(delta_angle_list[id0]) < std::abs(delta_angle_list[id1])) ? id0 : id1;
      }
      if (commit_state) lock_id_ = cur_lock;
      return {true, armor_xyza_list[cur_lock], cur_lock};
    }

    // 只有一个装甲板在可射击范围内时，退出锁定模式
    if (commit_state) lock_id_ = -1;
    return {true, armor_xyza_list[id_list[0]], id_list[0]};
  }

  double coming_angle, leaving_angle;
  if (name == ArmorName::outpost) {
    coming_angle = 70 / 57.3;
    leaving_angle = 30 / 57.3;
  } else {
    coming_angle = comming_angle_;
    leaving_angle = leaving_angle_;
  }

  // 在小陀螺时，一侧的装甲板不断出现，另一侧的装甲板不断消失，显然前者被打中的概率更高
  for (int i = 0; i < armor_num; i++) {
    if (std::abs(delta_angle_list[i]) > coming_angle) continue;
    if (ekf_x[7] > 0 && delta_angle_list[i] < leaving_angle)
      return {true, armor_xyza_list[i], i};
    if (ekf_x[7] < 0 && delta_angle_list[i] > -leaving_angle)
      return {true, armor_xyza_list[i], i};
  }

  return {false, armor_xyza_list[0], 0};
}

}  // namespace auto_aim