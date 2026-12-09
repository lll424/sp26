#include "cboard.hpp"

#include <algorithm>
#include <cctype>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <string>

#include "tools/math_tools.hpp"
#include "tools/yaml.hpp"

namespace io
{
CBoard::CBoard(const std::string & config_path)
: bullet_speed(0),
  mode(Mode::auto_aim),
  shoot_mode(ShootMode::left_shoot),
  ft_angle(0),
  queue_(5000)
{
  auto yaml = tools::load(config_path);

  auto rd = [&](const char * key, double def) {
    return yaml[key] ? yaml[key].as<double>() : def;
  };

  // ----- 串口参数 -----
  serial_port_ = tools::read<std::string>(yaml, "serial_port");
  serial_baud_ = yaml["serial_baud"] ? yaml["serial_baud"].as<int>() : 115200;

  // ----- 弹速兜底（关键） -----
  // new_detect_test 风格的简易舵机云台只回传 yaw/pitch，没有裁判系统的弹速帧。
  // 但 sp26 的弹道解算（trajectory.cpp）必须要弹速，否则 v0<1 会判 unsolvable，永远不出瞄准角。
  // 因此这里给一个可配置的默认弹速；反馈帧若带了 speed 字段会覆盖它。
  // ⚠️ 必须按真车实测弹速改这个值（RoboMaster 常见 15/18/25/30 m/s）。
  bullet_speed = rd("default_bullet_speed", 15.0);

  // ----- PID 参数（默认值参考 new_detect_test 的 SerialPidConfig） -----
  // yaw: kp 0.42 ki 0.05 kd 0.010 i_zone 3.0 i_max 1.0 deadband 0.12 max_out 30.0
  // pitch: kp 0.38 ki 0.00 kd 0.008 i_zone 2.0 i_max 0.5 deadband 0.12 max_out 10.0
  yaw_kp_ = rd("pid_yaw_kp", 0.42);
  yaw_ki_ = rd("pid_yaw_ki", 0.05);
  yaw_kd_ = rd("pid_yaw_kd", 0.010);
  yaw_i_zone_ = rd("pid_yaw_i_zone", 3.0);
  yaw_i_max_ = rd("pid_yaw_i_max", 1.0);
  yaw_deadband_ = rd("pid_yaw_deadband", 0.12);
  yaw_max_out_ = rd("pid_yaw_max_out", 30.0);
  pitch_kp_ = rd("pid_pitch_kp", 0.38);
  pitch_ki_ = rd("pid_pitch_ki", 0.00);
  pitch_kd_ = rd("pid_pitch_kd", 0.008);
  pitch_i_zone_ = rd("pid_pitch_i_zone", 2.0);
  pitch_i_max_ = rd("pid_pitch_i_max", 0.5);
  pitch_deadband_ = rd("pid_pitch_deadband", 0.12);
  pitch_max_out_ = rd("pid_pitch_max_out", 10.0);

  // ----- 打开串口 -----
  try {
    serial_ = std::make_unique<serial::Serial>(
      serial_port_, serial_baud_, serial::Timeout::simpleTimeout(100));
  } catch (const std::exception & e) {
    throw std::runtime_error("Cannot open serial port " + serial_port_ + ": " + e.what());
  }

  running_ = true;
  rx_thread_ = std::thread(&CBoard::rx_loop, this);

  // 阻塞等两帧反馈。原 CAN 版也是等 IMU 四元数（"Waiting for q..."）。
  // ⚠️ 联调前提：电控必须先上电并持续发反馈帧，否则视觉程序会卡在这里不启动。
  tools::logger()->info("[Cboard] Waiting for gimbal feedback...");
  queue_.pop(data_ahead_);
  queue_.pop(data_behind_);
  tools::logger()->info(
    "[Cboard] Opened. {} @ {}, default bullet speed {:.2f} m/s", serial_port_, serial_baud_,
    bullet_speed);
}

CBoard::~CBoard()
{
  running_ = false;
  if (rx_thread_.joinable()) rx_thread_.join();
}

// ---------------- 接收 ----------------

void CBoard::rx_loop()
{
  std::string buf;
  while (running_) {
    if (serial_->available()) {
      buf += serial_->read(serial_->available());
      // 按 '*' 分帧，与 new_detect_test 一致
      size_t pos;
      while ((pos = buf.find('*')) != std::string::npos) {
        parse_feedback(buf.substr(0, pos));
        buf.erase(0, pos + 1);
      }
      // 防止电控长时间不发 '*' 导致 buf 无限增长
      if (buf.size() > 1024) buf.erase(0, buf.size() - 512);
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(1));
  }
}

bool CBoard::parse_feedback(const std::string & pkt)
{
  // 兼容两种反馈帧（本函数收到的是去掉 '*' 的部分）：
  //   A. new_detect_test 原生最简帧:  "-12.35 3.80"
  //   B. 带标签的扩展帧:            "yaw -12.35 pitch 3.80 speed 15.00 mode 1 shoot_mode 0"
  // 做法：忽略所有非数字字符，依次提取浮点数，按位置分配含义，缺的字段保持默认。
  // 这样电控发最简帧就能跑通，发全字段也不会错位（"yaw"/"pitch"/"speed"/"mode"/
  // "shoot_mode" 这些标签里不含数字，会被自动跳过）。
  // ⚠️ 帧里不要塞时间戳/帧号等额外数字，否则会占用后面的位置。
  double nums[5] = {0.0, 0.0, 0.0, 0.0, 0.0};
  int count = 0;
  const char * p = pkt.c_str();
  const char * end = p + pkt.size();
  while (p < end && count < 5) {
    // 跳到下一个数字的起点（允许前置 +/-/.）
    while (p < end) {
      const unsigned char uc = static_cast<unsigned char>(*p);
      if (std::isdigit(uc)) break;
      if ((*p == '+' || *p == '-' || *p == '.') && (p + 1 < end) &&
          (std::isdigit(static_cast<unsigned char>(p[1])) || p[1] == '.'))
        break;
      ++p;
    }
    if (p >= end) break;
    char * next = nullptr;
    const double v = std::strtod(p, &next);
    if (next == p) {  // 没解析出数字，前进一格防止死循环
      ++p;
      continue;
    }
    p = next;
    if (!std::isfinite(v)) continue;
    nums[count++] = v;
  }
  if (count < 2) return false;

  const double yaw = nums[0];
  const double pitch = nums[1];
  if (count >= 3 && nums[2] > 1.0) bullet_speed = nums[2];  // 可选：弹速，覆盖默认值
  if (count >= 4) {
    const int md = static_cast<int>(nums[3]);
    if (md >= 0 && md <= 4) mode = Mode(md);
  }
  if (count >= 5) {
    const int sm = static_cast<int>(nums[4]);
    if (sm >= 0 && sm <= 2) shoot_mode = ShootMode(sm);
  }

  // 欧拉角 → 四元数（简易两轴云台没有 roll，按 0 处理）
  // 约定：世界系 x 前 / y 左 / z 上；yaw 绕 +z（左正），pitch 绕 +y（下正）。
  // 保持与原 CAN IMU 四元数 (w,x,y,z) 相同的接口，上层 aimer 无需改动。
  // ⚠️ 若联调发现云台往反方向转，优先核对这里的符号与电控发角的符号是否一致。
  constexpr double kDeg2Rad = 3.14159265358979323846 / 180.0;
  Eigen::Quaterniond q =
    Eigen::AngleAxisd(yaw * kDeg2Rad, Eigen::Vector3d::UnitZ()) *
    Eigen::AngleAxisd(-pitch * kDeg2Rad, Eigen::Vector3d::UnitY());
  q.normalize();

  IMUData d{q, yaw, pitch, std::chrono::steady_clock::now()};

  {
    std::lock_guard<std::mutex> lk(rx_mutex_);
    rx_history_.push_back(d);
    while (rx_history_.size() > 128) rx_history_.pop_front();
  }

  queue_.push(d);
  return true;
}

// ---------------- 姿态插值（接口不变，内部是构造出来的四元数） ----------------

Eigen::Quaterniond CBoard::imu_at(std::chrono::steady_clock::time_point timestamp)
{
  // 2026-12-09 关键修复：原实现用 queue_.pop()（无条件阻塞）消费姿态，
  // 在 CAN 时代电控高频灌四元数，pop 从不阻塞，没问题；
  // 改成串口后反馈帧率低（socat 模拟 100Hz / 真电控可能更低），
  // imu_at 每帧被主循环调用，队列被取空时会卡死等下一帧，把主循环拖慢，
  // 连带检测器 16 帧队列堆满 → 画面滞后约半秒。
  // 改为：先把队列里积压的帧全部排干（非阻塞），再按时间戳插值；
  // 若数据不足（<2 帧或时间戳没跨过目标时刻），直接返回最新可用一帧，
  // 绝不阻塞主循环。
  IMUData d;
  while (queue_.try_pop(d)) {
    if (d.timestamp <= timestamp) data_ahead_ = d;
    else {
      data_behind_ = d;
      break;
    }
  }

  // data_behind_ 是"第一个晚于 timestamp"的帧，data_ahead_ 是它前面最近的一帧
  if (data_behind_.timestamp <= timestamp) {
    // 没有足够新的数据，直接用最新一帧，不插值、不阻塞
    const IMUData & latest = (data_behind_.timestamp > data_ahead_.timestamp) ? data_behind_ : data_ahead_;
    if (latest.timestamp.time_since_epoch().count() == 0) return Eigen::Quaterniond::Identity();
    return latest.q.normalized();
  }

  Eigen::Quaterniond q_a = data_ahead_.q.normalized();
  Eigen::Quaterniond q_b = data_behind_.q.normalized();
  auto t_a = data_ahead_.timestamp;
  auto t_b = data_behind_.timestamp;
  auto t_c = timestamp;
  std::chrono::duration<double> t_ab = t_b - t_a;
  std::chrono::duration<double> t_ac = t_c - t_a;

  if (t_ab.count() <= 1e-9) return q_b;

  auto k = t_ac / t_ab;
  k = std::clamp(k, 0.0, 1.0);
  Eigen::Quaterniond q_c = q_a.slerp(k, q_b).normalized();

  return q_c;
}

// ---------------- PID 与发送 ----------------

CBoard::IMUData CBoard::latest_feedback() const
{
  std::lock_guard<std::mutex> lk(rx_mutex_);
  if (rx_history_.empty()) return IMUData{Eigen::Quaterniond::Identity(), 0, 0, {}};
  return rx_history_.back();
}

double CBoard::wrap_deg_180(double deg)
{
  while (deg > 180.0) deg -= 360.0;
  while (deg <= -180.0) deg += 360.0;
  return deg;
}

void CBoard::PidAxis::reset()
{
  integral = 0.0;
  has_prev_meas = false;
  prev_meas = 0.0;
  filt_d = 0.0;
}

double CBoard::PidAxis::step(
  double err_deg, bool has_meas, double meas_deg, double dt_s, double kp, double ki, double kd,
  double i_zone_deg, double i_max_deg, double deadband_deg, double max_out_deg)
{
  if (!std::isfinite(err_deg)) return 0.0;
  if (!std::isfinite(dt_s) || dt_s <= 1e-4 || dt_s > 0.5) dt_s = 0.02;

  const double eff_err = (std::abs(err_deg) < deadband_deg) ? 0.0 : err_deg;
  const double p_term = kp * eff_err;

  // 积分分离：误差在 i_zone 内才累积；出界就衰减
  double i_term = 0.0;
  if (ki > 0.0 && has_meas) {
    if (std::abs(err_deg) <= i_zone_deg) {
      integral += eff_err * dt_s;
      i_term = std::clamp(ki * integral, -i_max_deg, i_max_deg);
      integral = i_term / ki;
    } else {
      integral *= 0.90;
      i_term = std::clamp(ki * integral, -i_max_deg, i_max_deg);
    }
  } else {
    integral = 0.0;
  }

  // 微分用测量值（避免设定值突变导致微分冲击）
  double d_term = 0.0;
  if (has_meas && std::isfinite(meas_deg)) {
    if (!has_prev_meas) {
      prev_meas = meas_deg;
      filt_d = 0.0;
      has_prev_meas = true;
    } else {
      const double d_meas = CBoard::wrap_deg_180(meas_deg - prev_meas);
      prev_meas = meas_deg;
      const double meas_rate = std::clamp(d_meas / dt_s, -1000.0, 1000.0);
      filt_d = 0.9 * meas_rate + 0.1 * filt_d;
      d_term = -kd * filt_d;
    }
  } else {
    has_prev_meas = false;
    filt_d = 0.0;
  }

  const double u = std::clamp(p_term + i_term + d_term, -max_out_deg, max_out_deg);

  // 死区内积分衰减并输出 0
  if (std::abs(err_deg) < deadband_deg) {
    integral *= 0.90;
    return 0.0;
  }
  return u;
}

void CBoard::send(Command command)
{
  // sp26 的 command.yaw/pitch 是"世界系绝对目标角"（弧度，pitch 下正）。
  // 视觉侧做 PID：绝对目标角 - 电控反馈的当前角 = 误差，算出相对增量发给电控。
  // 电控只执行增量，不再做绝对角伺服（否则双环串联会震荡）。
  auto fb = latest_feedback();
  const bool has_fb = fb.timestamp.time_since_epoch().count() > 0;

  constexpr double kRad2Deg = 57.29577951308232;
  const double target_yaw_deg = command.yaw * kRad2Deg;
  const double target_pitch_deg = command.pitch * kRad2Deg;

  auto now = std::chrono::steady_clock::now();
  double dt = 0.01;
  if (has_last_pid_time_) dt = std::chrono::duration<double>(now - last_pid_time_).count();
  last_pid_time_ = now;
  has_last_pid_time_ = true;

  double dyaw = 0.0, dpitch = 0.0;
  if (command.control && has_fb) {
    const double err_yaw = wrap_deg_180(target_yaw_deg - fb.yaw_deg);
    const double err_pitch = target_pitch_deg - fb.pitch_deg;
    dyaw = pid_yaw_.step(
      err_yaw, true, fb.yaw_deg, dt, yaw_kp_, yaw_ki_, yaw_kd_, yaw_i_zone_, yaw_i_max_,
      yaw_deadband_, yaw_max_out_);
    dpitch = pid_pitch_.step(
      err_pitch, true, fb.pitch_deg, dt, pitch_kp_, pitch_ki_, pitch_kd_, pitch_i_zone_,
      pitch_i_max_, pitch_deadband_, pitch_max_out_);
  } else {
    // 未锁定目标 / 无反馈：发零增量让云台保持不动，并清掉积分防止复锁时冲一下
    pid_yaw_.reset();
    pid_pitch_.reset();
  }

  // 发送帧与 new_detect_test 完全一致：r <dyaw_deg> <dpitch_deg> #
  // （简易舵机云台只吃增量；射击/使能位后续若需要，在第 3 位扩展）
  char msg[64];
  const int n = std::snprintf(msg, sizeof(msg), "r %.2f %.2f #", dyaw, dpitch);
  if (n > 0 && n < (int)sizeof(msg)) {
    try {
      serial_->write(std::string(msg, n));
    } catch (const std::exception & e) {
      tools::logger()->warn("{}", e.what());
    }
  }
}

}  // namespace io
