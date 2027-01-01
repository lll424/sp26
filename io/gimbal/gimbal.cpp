#include "gimbal.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <vector>

#include "tools/logger.hpp"
#include "tools/math_tools.hpp"
#include "tools/yaml.hpp"

namespace io
{
namespace
{
std::string resolve_serial_port(const std::string & preferred)
{
  namespace fs = std::filesystem;
  std::error_code ec;
  if (!preferred.empty() && preferred != "auto" && fs::exists(preferred, ec)) {
    return preferred;
  }

  // 优先自动扫描 /dev/serial/by-id 下的 STM32 虚拟串口（支持换板/换工控机免改序列号）
  const fs::path by_id_dir("/dev/serial/by-id");
  if (fs::exists(by_id_dir, ec) && fs::is_directory(by_id_dir, ec)) {
    std::vector<std::string> matches;
    for (const auto & entry : fs::directory_iterator(by_id_dir, ec)) {
      const std::string name = entry.path().filename().string();
      if (
        name.find("STMicroelectronics") != std::string::npos ||
        name.find("STM32") != std::string::npos) {
        matches.push_back(entry.path().string());
      }
    }
    if (!matches.empty()) {
      std::sort(matches.begin(), matches.end());
      return matches.front();
    }
  }

  // 兜底扫描 /dev/ttyACM0..3
  for (int i = 0; i < 4; ++i) {
    const std::string dev = "/dev/ttyACM" + std::to_string(i);
    if (fs::exists(dev, ec)) return dev;
  }
  return preferred;
}
}  // namespace

Gimbal::Gimbal(const std::string & config_path)
{
  auto yaml = tools::load(config_path);
  configured_port_ = tools::read<std::string>(yaml, "com_port");
  const bool allow_no_serial =
    yaml["allow_no_serial"] ? yaml["allow_no_serial"].as<bool>() : false;
  const float default_bullet_speed =
    yaml["default_bullet_speed"] ? yaml["default_bullet_speed"].as<float>() : 25.0f;
  if (yaml["imu_time_offset_ms"]) {
    imu_time_offset_ms_ = yaml["imu_time_offset_ms"].as<double>();
  }
  if (yaml["enable_seq_echo"]) {
    enable_seq_echo_ = yaml["enable_seq_echo"].as<bool>();
  }
  comm_win_t0_ = std::chrono::steady_clock::now();

  auto enter_mock = [&](const std::string & reason) {
    mock_mode_ = true;
    mode_ = GimbalMode::AUTO_AIM;
    state_.bullet_speed = default_bullet_speed;
    tools::logger()->warn(
      "[Gimbal] {} -> 纯相机无串口模式已启用（固定单位四元数，默认 AUTO_AIM，默认弹速 {:.2f} m/s，不发送串口）",
      reason, default_bullet_speed);
  };

  if (configured_port_.empty() || configured_port_ == "mock" || configured_port_ == "none") {
    enter_mock("com_port=" + configured_port_);
    return;
  }

  const std::string com_port = resolve_serial_port(configured_port_);
  if (com_port != configured_port_) {
    tools::logger()->warn(
      "[Gimbal] 配置串口 {} 未找到，已自动切换至检测到的 STM32 串口 {}", configured_port_,
      com_port);
  }

  try {
    serial_.setPort(com_port);
    serial_.setBaudrate(115200);
    auto timeout = serial::Timeout::simpleTimeout(5);
    serial_.setTimeout(timeout);
    serial_.open();
  } catch (const std::exception & e) {
    if (allow_no_serial) {
      enter_mock("串口 " + com_port + " 不可用 (" + e.what() + ")");
      return;
    }
    tools::logger()->error("[Gimbal] Failed to open serial: {}", e.what());
    exit(1);
  }

  thread_ = std::thread(&Gimbal::read_thread, this);

  {
    std::unique_lock<std::mutex> lk(rx_mutex_);
    int wait_sec = 0;
    while (rx_history_.empty() && !quit_.load()) {
      if (rx_cv_.wait_for(lk, std::chrono::seconds(1), [this] {
            return !rx_history_.empty() || quit_.load();
          })) {
        break;
      }
      if (++wait_sec % 3 == 0) {
        tools::logger()->warn(
          "[Gimbal] Still waiting for first valid IMU packet on {} ({}s)...", com_port, wait_sec);
      }
    }
  }
  tools::logger()->info(
    "[Gimbal] First q received. (imu_time_offset_ms={:.1f} ms, seq_echo={})",
    imu_time_offset_ms_, enable_seq_echo_ ? "ON (TX=20B, RX=26B)" : "OFF (TX=18B, RX=22B)");
}

Gimbal::~Gimbal()
{
  quit_ = true;
  rx_cv_.notify_all();
  if (thread_.joinable()) thread_.join();
  if (enable_seq_echo_ && tot_tx_pkts_ > 0) {
    const double loss_pct =
      (tot_ack_span_ > 0) ? (100.0 * tot_lost_ / static_cast<double>(tot_ack_span_)) : 0.0;
    tools::logger()->info(
      "[COMM TOTAL] tx={} | mcu_rx={} | ack_span={} | lost={} ({:.2f}%)",
      tot_tx_pkts_, tot_mcu_rx_, tot_ack_span_, tot_lost_, loss_pct);
  }
  std::lock_guard<std::mutex> tx_lk(serial_tx_mutex_);
  if (!mock_mode_ && serial_.isOpen()) serial_.close();
}

GimbalMode Gimbal::mode() const
{
  std::lock_guard<std::mutex> lock(mutex_);
  return mode_;
}

GimbalState Gimbal::state() const
{
  std::lock_guard<std::mutex> lock(mutex_);
  return state_;
}

std::string Gimbal::str(GimbalMode mode) const
{
  switch (mode) {
    case GimbalMode::IDLE:
      return "IDLE";
    case GimbalMode::AUTO_AIM:
      return "AUTO_AIM";
    case GimbalMode::SMALL_BUFF:
      return "SMALL_BUFF";
    case GimbalMode::BIG_BUFF:
      return "BIG_BUFF";
    default:
      return "INVALID";
  }
}

Eigen::Quaterniond Gimbal::q(std::chrono::steady_clock::time_point t)
{
  if (mock_mode_) return Eigen::Quaterniond::Identity();

  // 补偿相机取图时间戳相对真实曝光的传输延迟：查 t - imu_time_offset_ms
  const auto offset_us =
    std::chrono::microseconds(static_cast<int64_t>(std::llround(imu_time_offset_ms_ * 1000.0)));
  const auto t_query = t - offset_us;

  // 非破坏性滑窗二分 SLERP：避免旧版 pop() 抽空/溢出丢包及同时间戳除零问题
  std::lock_guard<std::mutex> lk(rx_mutex_);
  if (rx_history_.empty()) return Eigen::Quaterniond::Identity();

  if (t_query <= rx_history_.front().timestamp) {
    return rx_history_.front().q;
  }
  if (t_query >= rx_history_.back().timestamp) {
    return rx_history_.back().q;
  }

  auto it = std::lower_bound(
    rx_history_.begin(), rx_history_.end(), t_query,
    [](const ImuSample & item, const std::chrono::steady_clock::time_point & tp) {
      return item.timestamp < tp;
    });

  if (it == rx_history_.begin()) return it->q;
  const auto & b = *it;
  const auto & a = *std::prev(it);
  const double t_ab = std::chrono::duration<double>(b.timestamp - a.timestamp).count();
  if (t_ab <= 1e-9) return b.q;

  const double k = std::clamp(
    std::chrono::duration<double>(t_query - a.timestamp).count() / t_ab, 0.0, 1.0);
  return a.q.slerp(k, b.q).normalized();
}

void Gimbal::send(io::VisionToGimbal vision_to_gimbal)
{
  if (mock_mode_) return;
  io::VisionToGimbal pkt;
  pkt.head = 's';
  const bool finite_ok = std::isfinite(vision_to_gimbal.yaw) &&
                         std::isfinite(vision_to_gimbal.yaw_vel) &&
                         std::isfinite(vision_to_gimbal.pitch) &&
                         std::isfinite(vision_to_gimbal.pitch_vel);
  if (finite_ok) {
    pkt.mode = vision_to_gimbal.mode;
    pkt.yaw = vision_to_gimbal.yaw;
    pkt.yaw_vel = vision_to_gimbal.yaw_vel;
    pkt.pitch = vision_to_gimbal.pitch;
    pkt.pitch_vel = vision_to_gimbal.pitch_vel;
  } else {
    pkt.mode = 0;
  }

  std::lock_guard<std::mutex> lk(serial_tx_mutex_);
  if (!serial_.isOpen()) return;
  try {
    if (enable_seq_echo_) {
      VisionToGimbalSeq spkt;
      spkt.base = pkt;
      const auto t_tx = std::chrono::steady_clock::now();
      {
        std::lock_guard<std::mutex> slk(seq_mutex_);
        tx_seq_ = static_cast<uint16_t>(tx_seq_ + 1U);
        if (tx_seq_ == 0U) tx_seq_ = 1U;
        spkt.seq = tx_seq_;
        tx_stamps_[spkt.seq & 0xFFU] = {spkt.seq, t_tx};
        win_tx_pkts_++;
        tot_tx_pkts_++;
      }
      serial_.write(reinterpret_cast<const uint8_t *>(&spkt), sizeof(spkt));
    } else {
      serial_.write(reinterpret_cast<const uint8_t *>(&pkt), sizeof(pkt));
    }
  } catch (const std::exception & e) {
    tools::logger()->warn("[Gimbal] Failed to write serial: {}", e.what());
  }
}

void Gimbal::send(
  bool control, bool fire, float yaw, float yaw_vel, float /*yaw_acc*/, float pitch,
  float pitch_vel, float /*pitch_acc*/)
{
  if (mock_mode_) return;
  VisionToGimbal pkt;
  pkt.head = 's';
  const bool finite_ok =
    std::isfinite(yaw) && std::isfinite(yaw_vel) && std::isfinite(pitch) && std::isfinite(pitch_vel);
  if (control && finite_ok) {
    pkt.mode = fire ? 2 : 1;
    pkt.yaw = yaw;
    pkt.yaw_vel = yaw_vel;
    pkt.pitch = pitch;
    pkt.pitch_vel = pitch_vel;
  } else {
    pkt.mode = 0;
  }

  std::lock_guard<std::mutex> lk(serial_tx_mutex_);
  if (!serial_.isOpen()) return;
  try {
    if (enable_seq_echo_) {
      VisionToGimbalSeq spkt;
      spkt.base = pkt;
      const auto t_tx = std::chrono::steady_clock::now();
      {
        std::lock_guard<std::mutex> slk(seq_mutex_);
        tx_seq_ = static_cast<uint16_t>(tx_seq_ + 1U);
        if (tx_seq_ == 0U) tx_seq_ = 1U;
        spkt.seq = tx_seq_;
        tx_stamps_[spkt.seq & 0xFFU] = {spkt.seq, t_tx};
        win_tx_pkts_++;
        tot_tx_pkts_++;
      }
      serial_.write(reinterpret_cast<const uint8_t *>(&spkt), sizeof(spkt));
    } else {
      serial_.write(reinterpret_cast<const uint8_t *>(&pkt), sizeof(pkt));
    }
  } catch (const std::exception & e) {
    tools::logger()->warn("[Gimbal] Failed to write serial: {}", e.what());
  }
}

bool Gimbal::read(uint8_t * buffer, size_t size)
{
  try {
    return serial_.read(buffer, size) == size;
  } catch (const std::exception & e) {
    // tools::logger()->warn("[Gimbal] Failed to read serial: {}", e.what());
    return false;
  }
}

void Gimbal::read_thread()
{
  tools::logger()->info("[Gimbal] read_thread started.");
  int error_count = 0;

  const size_t kPktSize = enable_seq_echo_ ? sizeof(GimbalToVisionSeq) : sizeof(GimbalToVision);
  std::vector<uint8_t> buf;
  buf.reserve(256);
  std::vector<GimbalToVisionSeq> batch;
  batch.reserve(16);
  uint8_t tmp[64];

  bool has_last_ypr = false;
  double last_yaw = 0.0;
  double last_pitch = 0.0;
  auto last_t = std::chrono::steady_clock::now();

  while (!quit_) {
    if (error_count > 1000) {
      error_count = 0;
      buf.clear();
      tools::logger()->warn("[Gimbal] Too many errors, attempting to reconnect...");
      reconnect();
      continue;
    }

    size_t nread = 0;
    try {
      const size_t avail = serial_.available();
      const size_t want = (avail > 0) ? std::min(avail, sizeof(tmp)) : kPktSize;
      nread = serial_.read(tmp, want);
    } catch (const std::exception & e) {
      error_count++;
      if (!serial_.isOpen()) std::this_thread::sleep_for(std::chrono::milliseconds(5));
      continue;
    }

    if (nread == 0) {
      error_count++;
      continue;
    }

    const auto t_now = std::chrono::steady_clock::now();
    buf.insert(buf.end(), tmp, tmp + nread);
    if (buf.size() > 512) {
      buf.erase(buf.begin(), buf.end() - 256);
    }

    batch.clear();
    while (buf.size() >= kPktSize) {
      // 滑窗查找单字节帧头 's'
      size_t head_pos = 0;
      while (head_pos < buf.size() && buf[head_pos] != static_cast<uint8_t>('s')) {
        ++head_pos;
      }
      if (head_pos > 0) {
        buf.erase(buf.begin(), buf.begin() + static_cast<std::ptrdiff_t>(head_pos));
      }
      if (buf.size() < kPktSize) break;

      GimbalToVisionSeq spkt{};
      if (enable_seq_echo_) {
        std::memcpy(&spkt, buf.data(), sizeof(GimbalToVisionSeq));
      } else {
        std::memcpy(&spkt.base, buf.data(), sizeof(GimbalToVision));
      }
      const GimbalToVision & pkt = spkt.base;

      // 多重软校验：过滤浮点载荷里偶发出现的假 's' (0x73) 字节，确保滑窗自动同步
      const bool mode_ok = (pkt.mode <= 3U);
      const bool finite_ok = std::isfinite(pkt.q[0]) && std::isfinite(pkt.q[1]) &&
                             std::isfinite(pkt.q[2]) && std::isfinite(pkt.q[3]) &&
                             std::isfinite(pkt.bullet_speed);
      const double q_norm2 = static_cast<double>(pkt.q[0]) * pkt.q[0] +
                             static_cast<double>(pkt.q[1]) * pkt.q[1] +
                             static_cast<double>(pkt.q[2]) * pkt.q[2] +
                             static_cast<double>(pkt.q[3]) * pkt.q[3];
      const bool q_ok = finite_ok && (q_norm2 > 0.90 && q_norm2 < 1.10);
      const bool speed_ok = finite_ok && (pkt.bullet_speed >= 0.0f && pkt.bullet_speed <= 40.0f);

      if (!mode_ok || !q_ok || !speed_ok) {
        // 假帧头：左移 1 字节继续滑窗
        buf.erase(buf.begin());
        continue;
      }

      buf.erase(buf.begin(), buf.begin() + static_cast<std::ptrdiff_t>(kPktSize));
      batch.push_back(spkt);
    }

    if (batch.empty()) {
      error_count++;
      continue;
    }
    error_count = 0;

    // 突发合包时按 500Hz(2ms) 向前均匀回推时间轴，保持时间戳严格单调、SLERP 平滑无台阶
    constexpr auto kNominalStep = std::chrono::microseconds(2000);
    constexpr auto kMinStep = std::chrono::microseconds(100);
    const size_t n_batch = batch.size();
    for (size_t i = 0; i < n_batch; ++i) {
      const auto & spkt = batch[i];
      const auto & pkt = spkt.base;
      auto t_pkt = t_now - kNominalStep * static_cast<int64_t>(n_batch - 1 - i);
      if (has_last_ypr && t_pkt <= last_t) {
        t_pkt = last_t + kMinStep;
      }

      if (enable_seq_echo_) {
        std::lock_guard<std::mutex> slk(seq_mutex_);
        win_rx_imu_++;
        if (spkt.ack_seq != 0U || spkt.rx_cnt != 0U) {
          if (!has_ack_) {
            has_ack_ = true;
            last_ack_seq_ = spkt.ack_seq;
            last_rx_cnt_ = spkt.rx_cnt;
            last_ack_time_ = t_pkt;
          } else if (spkt.ack_seq != last_ack_seq_ || spkt.rx_cnt != last_rx_cnt_) {
            // 视觉 seq 跳过 0 (1..65535 循环)，计算跨度时扣除回绕 0
            uint16_t d_seq = static_cast<uint16_t>(spkt.ack_seq - last_ack_seq_);
            if (spkt.ack_seq < last_ack_seq_ && last_ack_seq_ > 60000U && spkt.ack_seq < 5000U) {
              d_seq = static_cast<uint16_t>(d_seq - 1U);
            }
            const uint16_t d_rx = static_cast<uint16_t>(spkt.rx_cnt - last_rx_cnt_);
            if (d_seq > 500U || d_rx > 500U) {
              tools::logger()->warn(
                "[COMM] seq/rx_cnt jump reset (ack {}->{}, rx_cnt {}->{})",
                last_ack_seq_, spkt.ack_seq, last_rx_cnt_, spkt.rx_cnt);
            } else {
              win_ack_span_ += static_cast<int>(d_seq);
              win_mcu_rx_ += static_cast<int>(d_rx);
              const int lost = (d_seq > d_rx) ? static_cast<int>(d_seq - d_rx) : 0;
              win_lost_ += lost;
              tot_ack_span_ += d_seq;
              tot_mcu_rx_ += d_rx;
              tot_lost_ += lost;

              const double gap_ms = tools::delta_time(t_pkt, last_ack_time_) * 1000.0;
              if (gap_ms > win_max_gap_ms_) win_max_gap_ms_ = gap_ms;

              const auto & stamp = tx_stamps_[spkt.ack_seq & 0xFFU];
              if (stamp.seq == spkt.ack_seq) {
                const double rtt_ms = tools::delta_time(t_pkt, stamp.t) * 1000.0;
                if (rtt_ms >= 0.0 && rtt_ms < 500.0) {
                  win_rtt_sum_ms_ += rtt_ms;
                  win_rtt_cnt_++;
                  if (rtt_ms > win_rtt_max_ms_) win_rtt_max_ms_ = rtt_ms;
                }
              }
            }
            last_ack_seq_ = spkt.ack_seq;
            last_rx_cnt_ = spkt.rx_cnt;
            last_ack_time_ = t_pkt;
          }
        }
      }

      rx_data_ = pkt;
      Eigen::Quaterniond q(pkt.q[0], pkt.q[1], pkt.q[2], pkt.q[3]);
      q.normalize();

      const Eigen::Vector3d ypr = tools::eulers(q, 2, 1, 0);
      double yaw_vel = 0.0;
      double pitch_vel = 0.0;
      if (has_last_ypr) {
        const double dt = tools::delta_time(t_pkt, last_t);
        if (dt >= 5e-4 && dt < 0.2) {
          yaw_vel = tools::limit_rad(ypr[0] - last_yaw) / dt;
          pitch_vel = (ypr[1] - last_pitch) / dt;
        }
      }
      last_yaw = ypr[0];
      last_pitch = ypr[1];
      last_t = t_pkt;
      has_last_ypr = true;

      // 先更新 state_ / mode_ 再唤醒构造函数 rx_cv_，消除启动竞态
      {
        std::lock_guard<std::mutex> lock(mutex_);
        state_.yaw = static_cast<float>(ypr[0]);
        state_.yaw_vel = static_cast<float>(yaw_vel);
        state_.pitch = static_cast<float>(ypr[1]);
        state_.pitch_vel = static_cast<float>(pitch_vel);
        state_.bullet_speed = pkt.bullet_speed;
        state_.bullet_count = 0;

        switch (pkt.mode) {
          case 0:
            mode_ = GimbalMode::IDLE;
            break;
          case 1:
            mode_ = GimbalMode::AUTO_AIM;
            break;
          case 2:
            mode_ = GimbalMode::SMALL_BUFF;
            break;
          case 3:
            mode_ = GimbalMode::BIG_BUFF;
            break;
          default:
            mode_ = GimbalMode::IDLE;
            break;
        }
      }

      {
        std::lock_guard<std::mutex> lk(rx_mutex_);
        const bool was_empty = rx_history_.empty();
        rx_history_.push_back({q, t_pkt});
        while (rx_history_.size() > 1024) rx_history_.pop_front();
        if (was_empty) rx_cv_.notify_all();
      }
    }

    if (enable_seq_echo_) {
      const double win_dt = tools::delta_time(t_now, comm_win_t0_);
      if (win_dt >= 1.0) {
        std::lock_guard<std::mutex> slk(seq_mutex_);
        const double loss_pct =
          (win_ack_span_ > 0) ? (100.0 * win_lost_ / static_cast<double>(win_ack_span_)) : 0.0;
        const double rtt_avg = (win_rtt_cnt_ > 0) ? (win_rtt_sum_ms_ / win_rtt_cnt_) : 0.0;
        const double stale_ms = has_ack_ ? (tools::delta_time(t_now, last_ack_time_) * 1000.0) : -1.0;
        const double imu_hz = win_rx_imu_ / win_dt;
        tools::logger()->info(
          "[COMM] tx={} | mcu_rx={} (span={}, lost={}, {:.1f}%) | ack_seq={} (stale={:.0f}ms) | rtt={:.1f}ms (max={:.1f}ms) | max_gap={:.1f}ms | imu={:.0f}Hz",
          win_tx_pkts_, win_mcu_rx_, win_ack_span_, win_lost_, loss_pct, last_ack_seq_, stale_ms,
          rtt_avg, win_rtt_max_ms_, win_max_gap_ms_, imu_hz);
        comm_win_t0_ = t_now;
        win_tx_pkts_ = win_rx_imu_ = win_ack_span_ = win_mcu_rx_ = win_lost_ = win_rtt_cnt_ = 0;
        win_rtt_sum_ms_ = win_rtt_max_ms_ = win_max_gap_ms_ = 0.0;
      }
    }
  }

  tools::logger()->info("[Gimbal] read_thread stopped.");
}

void Gimbal::reconnect()
{
  // 断线立即回退 IDLE，防止上位机在无新姿态期间维持 AUTO_AIM 盲发控制指令
  {
    std::lock_guard<std::mutex> lock(mutex_);
    mode_ = GimbalMode::IDLE;
  }

  int max_retry_count = 10;
  for (int i = 0; i < max_retry_count && !quit_; ++i) {
    tools::logger()->warn("[Gimbal] Reconnecting serial, attempt {}/{}...", i + 1, max_retry_count);
    {
      std::lock_guard<std::mutex> tx_lk(serial_tx_mutex_);
      try {
        if (serial_.isOpen()) serial_.close();
      } catch (...) {
      }
    }

    std::this_thread::sleep_for(std::chrono::seconds(1));
    if (quit_) break;

    try {
      const std::string resolved = resolve_serial_port(configured_port_);
      {
        std::lock_guard<std::mutex> tx_lk(serial_tx_mutex_);
        if (!resolved.empty()) serial_.setPort(resolved);
        serial_.open();  // 尝试重新打开（支持断电重枚举后的新设备路径）
      }
      {
        std::lock_guard<std::mutex> lk(rx_mutex_);
        rx_history_.clear();
      }
      tools::logger()->info("[Gimbal] Reconnected serial successfully on {}.", resolved);
      break;
    } catch (const std::exception & e) {
      tools::logger()->warn("[Gimbal] Reconnect failed: {}", e.what());
    }
  }
}

}  // namespace io