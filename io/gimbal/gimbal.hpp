#ifndef IO__GIMBAL_HPP
#define IO__GIMBAL_HPP

#include <Eigen/Geometry>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <deque>
#include <mutex>
#include <string>
#include <thread>
#include <tuple>

#include "serial/serial.h"

namespace io
{
// 与 27_Infantary/Common/BSP/Comms/Src/vision.c 严格对齐的二进制协议：
//   - 帧头：单字节 's' (0x73)，无帧尾/无软件 CRC（依赖 USB-FS 硬件校验 + 上位机滑窗软校验）
//   - 电控 -> 视觉：22 字节（500 Hz）
//   - 视觉 -> 电控：18 字节
struct __attribute__((packed)) GimbalToVision
{
  uint8_t head = 's';
  uint8_t mode = 0;                // 0: 空闲, 1: 自瞄, 2: 小符, 3: 大符
  float q[4] = {1.0f, 0, 0, 0};    // wxyz 顺序，枪管标准系单位四元数
  float bullet_speed = 25.0f;      // m/s
};

static_assert(sizeof(GimbalToVision) == 22);

struct __attribute__((packed)) VisionToGimbal
{
  uint8_t head = 's';
  uint8_t mode = 0;                // 0: 不控制, 1: 控制云台但不开火, 2: 控制云台且开火
  float yaw = 0.0f;                // rad
  float yaw_vel = 0.0f;            // rad/s
  float pitch = 0.0f;              // rad
  float pitch_vel = 0.0f;          // rad/s
};

static_assert(sizeof(VisionToGimbal) == 18);

// 带序号回传校验的扩展协议（configs/*.yaml 设 enable_seq_echo: true 且电控同步升级后生效）：
//   - 电控 -> 视觉：26 字节（原 22B + uint16_t ack_seq + uint16_t rx_cnt）
//   - 视觉 -> 电控：20 字节（原 18B + uint16_t seq）
struct __attribute__((packed)) GimbalToVisionSeq
{
  GimbalToVision base;
  uint16_t ack_seq = 0;  // 电控最近一次成功解码到的视觉包 seq
  uint16_t rx_cnt = 0;   // 电控累计成功解码的视觉包总数（区分“真丢包”与“USB合包”）
};

static_assert(sizeof(GimbalToVisionSeq) == 26);

struct __attribute__((packed)) VisionToGimbalSeq
{
  VisionToGimbal base;
  uint16_t seq = 0;      // 视觉发包递增序号（1..65535 循环，0 保留为未收到）
};

static_assert(sizeof(VisionToGimbalSeq) == 20);

enum class GimbalMode
{
  IDLE,        // 空闲
  AUTO_AIM,    // 自瞄
  SMALL_BUFF,  // 小符
  BIG_BUFF     // 大符
};

struct GimbalState
{
  float yaw = 0.0f;
  float yaw_vel = 0.0f;
  float pitch = 0.0f;
  float pitch_vel = 0.0f;
  float bullet_speed = 25.0f;
  uint16_t bullet_count = 0;
};

class Gimbal
{
public:
  Gimbal(const std::string & config_path);

  ~Gimbal();

  GimbalMode mode() const;
  GimbalState state() const;
  std::string str(GimbalMode mode) const;
  Eigen::Quaterniond q(std::chrono::steady_clock::time_point t);

  void send(
    bool control, bool fire, float yaw, float yaw_vel, float yaw_acc, float pitch, float pitch_vel,
    float pitch_acc);

  void send(io::VisionToGimbal VisionToGimbal);

private:
  struct ImuSample
  {
    Eigen::Quaterniond q;
    std::chrono::steady_clock::time_point timestamp;
  };

  serial::Serial serial_;
  std::string configured_port_;

  std::thread thread_;
  std::atomic<bool> quit_ = false;
  bool mock_mode_ = false;
  bool enable_seq_echo_ = false;
  double imu_time_offset_ms_ = 0.0;
  mutable std::mutex mutex_;
  mutable std::mutex serial_tx_mutex_;

  // 通信序号回传与丢包/RTT 统计（enable_seq_echo_ == true 时启用）
  struct TxStamp
  {
    uint16_t seq = 0;
    std::chrono::steady_clock::time_point t{};
  };
  mutable std::mutex seq_mutex_;
  uint16_t tx_seq_ = 0;
  TxStamp tx_stamps_[256];
  bool has_ack_ = false;
  uint16_t last_ack_seq_ = 0;
  uint16_t last_rx_cnt_ = 0;
  std::chrono::steady_clock::time_point last_ack_time_{};
  std::chrono::steady_clock::time_point comm_win_t0_{};
  int win_tx_pkts_ = 0;
  int win_rx_imu_ = 0;
  int win_ack_span_ = 0;
  int win_mcu_rx_ = 0;
  int win_lost_ = 0;
  int win_rtt_cnt_ = 0;
  double win_rtt_sum_ms_ = 0.0;
  double win_rtt_max_ms_ = 0.0;
  double win_max_gap_ms_ = 0.0;
  long long tot_tx_pkts_ = 0;
  long long tot_ack_span_ = 0;
  long long tot_mcu_rx_ = 0;
  long long tot_lost_ = 0;

  GimbalToVision rx_data_;

  GimbalMode mode_ = GimbalMode::IDLE;
  GimbalState state_;

  mutable std::mutex rx_mutex_;
  std::condition_variable rx_cv_;
  std::deque<ImuSample> rx_history_;

  bool read(uint8_t * buffer, size_t size);
  void read_thread();
  void reconnect();
};

}  // namespace io

#endif  // IO__GIMBAL_HPP