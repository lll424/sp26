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
  serial_port_ = yaml["serial_port"] ? yaml["serial_port"].as<std::string>() : "mock";
  serial_baud_ = yaml["serial_baud"] ? yaml["serial_baud"].as<int>() : 115200;
  const bool allow_no_serial =
    yaml["allow_no_serial"] ? yaml["allow_no_serial"].as<bool>() : false;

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
  yaw_kff_ = rd("pid_yaw_kff", 0.0);
  yaw_ff_max_ = rd("pid_yaw_ff_max", 6.0);
  pitch_kp_ = rd("pid_pitch_kp", 0.38);
  pitch_ki_ = rd("pid_pitch_ki", 0.00);
  pitch_kd_ = rd("pid_pitch_kd", 0.008);
  pitch_i_zone_ = rd("pid_pitch_i_zone", 2.0);
  pitch_i_max_ = rd("pid_pitch_i_max", 0.5);
  pitch_deadband_ = rd("pid_pitch_deadband", 0.12);
  pitch_max_out_ = rd("pid_pitch_max_out", 10.0);
  pitch_kff_ = rd("pid_pitch_kff", 0.0);
  pitch_ff_max_ = rd("pid_pitch_ff_max", 3.0);

  // ----- 打开串口（支持 TTL / USB CDC 虚拟串口，也支持无电控纯相机模式） -----
  // 超时设 20ms：waitReadable() 有数据时微秒级立刻返回，无数据时 20ms 返回以便及时响应退出。
  auto enter_mock_mode = [&](const std::string & reason) {
    mock_mode_ = true;
    {
      std::lock_guard<std::mutex> lk(rx_mutex_);
      rx_history_.push_back(
        IMUData{Eigen::Quaterniond::Identity(), 0.0, 0.0, std::chrono::steady_clock::now()});
    }
    startup_done_.store(true, std::memory_order_release);
    tools::logger()->warn(
      "[Cboard] {} -> 纯相机无串口模式已启用（固定姿态 yaw=0°, pitch=0°, 仅运行视觉与预测，不发送串口指令；默认弹速 {:.2f} m/s）",
      reason, bullet_speed.load());
  };

  if (serial_port_.empty() || serial_port_ == "mock" || serial_port_ == "none") {
    enter_mock_mode("serial_port=" + (serial_port_.empty() ? std::string("\"\"") : serial_port_));
    return;
  }

  try {
    serial_ = std::make_unique<serial::Serial>(
      serial_port_, serial_baud_, serial::Timeout::simpleTimeout(20));
    serial_->flushInput();  // 清掉打开前内核缓冲里积压的历史旧帧
  } catch (const std::exception & e) {
    if (allow_no_serial) {
      enter_mock_mode("串口 " + serial_port_ + " 不可用 (" + e.what() + ")");
      return;
    }
    throw std::runtime_error("Cannot open serial port " + serial_port_ + ": " + e.what());
  }

  running_ = true;
  rx_thread_ = std::thread(&CBoard::rx_loop, this);

  // 阻塞等两帧反馈。原 CAN 版也是等 IMU 四元数（"Waiting for q..."）。
  // ⚠️ 联调前提：电控必须先上电并持续发反馈帧，否则视觉程序会卡在这里不启动。
  tools::logger()->info("[Cboard] Waiting for gimbal feedback...");
  queue_.pop(data_ahead_);
  queue_.pop(data_behind_);
  startup_done_.store(true, std::memory_order_release);
  tools::logger()->info(
    "[Cboard] Opened. {} @ {}, default bullet speed {:.2f} m/s", serial_port_, serial_baud_,
    bullet_speed.load());
}

CBoard::~CBoard()
{
  running_ = false;
  if (rx_thread_.joinable()) rx_thread_.join();
  if (serial_ && serial_->isOpen()) serial_->close();
}

// ---------------- 接收 ----------------

void CBoard::rx_loop()
{
  std::string buf;
  while (running_) {
    try {
      if (!serial_ || !serial_->isOpen()) {
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
        continue;
      }

      // 事件驱动阻塞等待（底层 pselect）：USB CDC 数据一到立刻唤醒，消除 1ms 轮询延迟；
      // 无数据时按 read_timeout_constant (20ms) 超时返回以检查 running_。
      if (!serial_->waitReadable()) continue;

      const size_t n = serial_->available();
      if (n > 0) {
        buf += serial_->read(n);
      } else {
        // USB 虚拟串口拔线时 pselect 会立即就绪但 available()==0；
        // 试读 1 字节用于检测断连或取走刚到的字节，防止 100% CPU 空转。
        std::string chunk = serial_->read(1);
        if (chunk.empty()) {
          std::this_thread::sleep_for(std::chrono::milliseconds(5));
          continue;
        }
        buf += chunk;
      }

      // 按 '*' 分帧，与 new_detect_test 一致
      size_t pos;
      while ((pos = buf.find('*')) != std::string::npos) {
        parse_feedback(buf.substr(0, pos));
        buf.erase(0, pos + 1);
      }
      // 防止电控长时间不发 '*' 导致 buf 无限增长
      if (buf.size() > 1024) buf.erase(0, buf.size() - 512);
    } catch (const std::exception & e) {
      tools::logger()->warn("[Cboard] Serial read error: {}", e.what());
      std::this_thread::sleep_for(std::chrono::milliseconds(50));
    }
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
  // 约定：世界系 x 前 / y 左 / z 上；yaw 绕 +z（左正），pitch 绕 +y（右手定则绕 +y 正转即向下压，下正）。
  // 2026-12-19 修复：原代码误写成 -pitch，导致云台俯仰变化 Δp 时世界系 z_p 反向放大 -2Δp（实测斜率 -2.20），
  // 造成 pitch 严重正反馈超调/震荡；去掉负号后世界系目标高度保持静止不变。
  constexpr double kDeg2Rad = 3.14159265358979323846 / 180.0;
  Eigen::Quaterniond q =
    Eigen::AngleAxisd(yaw * kDeg2Rad, Eigen::Vector3d::UnitZ()) *
    Eigen::AngleAxisd(pitch * kDeg2Rad, Eigen::Vector3d::UnitY());
  q.normalize();

  IMUData d{q, yaw, pitch, std::chrono::steady_clock::now()};

  {
    std::lock_guard<std::mutex> lk(rx_mutex_);
    rx_history_.push_back(d);
    // USB CDC 500~1000Hz 下保留最近 512 帧（约 0.5~1.0s）用于无损时间插值
    while (rx_history_.size() > 512) rx_history_.pop_front();
  }

  // 启动握手阶段向 queue_ 投递反馈帧，唤醒构造函数等待；启动后 imu_at 直接查询 rx_history_
  if (!startup_done_.load(std::memory_order_acquire)) {
    queue_.push(d);
  }
  return true;
}

// ---------------- 姿态插值（接口不变，基于滑动历史窗做无损 SLERP） ----------------

Eigen::Quaterniond CBoard::imu_at(std::chrono::steady_clock::time_point timestamp)
{
  // 直接在 rx_history_ 滑动窗口中二分查找夹住 timestamp 的前后两帧做 SLERP：
  //   1) 非破坏性查询：绝不会像 try_pop 抽空队列那样把姿态意外清零成 Identity()；
  //   2) 配合 USB CDC 500~1000Hz 反馈，512 帧窗口覆盖 0.5~1.0s，相机帧几乎总能精准插值；
  //   3) 若 timestamp 比最新反馈还新，平滑回退到最新真实姿态；永不阻塞主循环。
  std::lock_guard<std::mutex> lk(rx_mutex_);
  if (rx_history_.empty()) return Eigen::Quaterniond::Identity();

  if (timestamp <= rx_history_.front().timestamp) {
    return rx_history_.front().q.normalized();
  }
  if (timestamp >= rx_history_.back().timestamp) {
    return rx_history_.back().q.normalized();
  }

  auto it = std::lower_bound(
    rx_history_.begin(), rx_history_.end(), timestamp,
    [](const IMUData & item, const std::chrono::steady_clock::time_point & tp) {
      return item.timestamp < tp;
    });

  if (it == rx_history_.begin()) return it->q.normalized();
  const auto & b = *it;
  const auto & a = *std::prev(it);
  const double t_ab = std::chrono::duration<double>(b.timestamp - a.timestamp).count();
  if (t_ab <= 1e-9) return b.q.normalized();

  const double t_ac = std::chrono::duration<double>(timestamp - a.timestamp).count();
  const double k = std::clamp(t_ac / t_ab, 0.0, 1.0);
  return a.q.normalized().slerp(k, b.q.normalized()).normalized();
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
  if (!std::isfinite(deg)) return 0.0;
  double r = std::remainder(deg, 360.0);
  if (r <= -180.0) r += 360.0;
  return r;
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
  if (mock_mode_ || !serial_ || !serial_->isOpen()) return;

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
    const double pid_yaw_out = pid_yaw_.step(
      err_yaw, true, fb.yaw_deg, dt, yaw_kp_, yaw_ki_, yaw_kd_, yaw_i_zone_, yaw_i_max_,
      yaw_deadband_, yaw_max_out_);
    const double pid_pitch_out = pid_pitch_.step(
      err_pitch, true, fb.pitch_deg, dt, pitch_kp_, pitch_ki_, pitch_kd_, pitch_i_zone_,
      pitch_i_max_, pitch_deadband_, pitch_max_out_);

    // 解析目标角速度前馈：不增大 kp（避免静态震荡）即可大幅消除匀速/陀螺跟枪拖尾。
    // 带三重保护：一阶低通去噪 + 静止微速死区（<2°/s 清零）+ 切板反向抑制（防拖慢甩枪）。
    auto calc_ff = [&](double raw_vel_rad, double & vel_lp_deg, double err_deg, double kff,
                       double ff_max) -> double {
      if (kff <= 0.0 || !std::isfinite(raw_vel_rad)) {
        vel_lp_deg = 0.0;
        return 0.0;
      }
      const double vel_deg = raw_vel_rad * kRad2Deg;
      constexpr double kFfTau = 0.03;  // s，低通平滑时间常数
      if (dt > 1e-4 && dt < 0.2) {
        const double alpha = dt / (kFfTau + dt);
        vel_lp_deg += alpha * (vel_deg - vel_lp_deg);
      } else {
        vel_lp_deg = vel_deg;
      }
      // 静止/微速死区：目标几乎不动时前馈清零，保证静态零抖动
      constexpr double kVelDeadbandDeg = 2.0;
      if (std::abs(vel_lp_deg) < kVelDeadbandDeg) return 0.0;

      double ff = std::clamp(kff * vel_lp_deg, -ff_max, ff_max);
      // 切板反向抑制：误差 >5° 且前馈与误差反向时置零，误差从 5° 收敛到 2° 时线性淡入辅助刹停
      if (err_deg * ff < 0.0 && std::abs(err_deg) > 2.0) {
        const double scale = std::clamp((5.0 - std::abs(err_deg)) / 3.0, 0.0, 1.0);
        ff *= scale;
      }
      return ff;
    };

    const double ff_yaw =
      calc_ff(command.yaw_vel, ff_yaw_vel_lp_, err_yaw, yaw_kff_, yaw_ff_max_);
    const double ff_pitch =
      calc_ff(command.pitch_vel, ff_pitch_vel_lp_, err_pitch, pitch_kff_, pitch_ff_max_);

    dyaw = std::clamp(pid_yaw_out + ff_yaw, -yaw_max_out_, yaw_max_out_);
    dpitch = std::clamp(pid_pitch_out + ff_pitch, -pitch_max_out_, pitch_max_out_);
  } else {
    // 未锁定目标 / 无反馈：发零增量让云台保持不动，并清掉积分与前馈记忆防止复锁时冲一下
    pid_yaw_.reset();
    pid_pitch_.reset();
    ff_yaw_vel_lp_ = 0.0;
    ff_pitch_vel_lp_ = 0.0;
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
