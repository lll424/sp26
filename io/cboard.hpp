#ifndef IO__CBOARD_HPP
#define IO__CBOARD_HPP

#include <serial/serial.h>

#include <Eigen/Geometry>
#include <atomic>
#include <chrono>
#include <cmath>
#include <deque>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "io/command.hpp"
#include "tools/logger.hpp"
#include "tools/thread_safe_queue.hpp"

// 原 socketcan.hpp 在全局作用域提供了这句 using，本工程多处源码直接用 chrono 字面量
// （1ms / 10us 等）依赖它。删除 CAN 后必须保留，否则 handeye_test.cpp 等会因
// 找不到 operator""ms 而编译失败。此处恢复与改动前一致的行为。
using namespace std::chrono_literals;

namespace io
{
enum Mode
{
  idle,
  auto_aim,
  small_buff,
  big_buff,
  outpost
};
const std::vector<std::string> MODES = {"idle", "auto_aim", "small_buff", "big_buff", "outpost"};

// 哨兵专有
enum ShootMode
{
  left_shoot,
  right_shoot,
  both_shoot
};
const std::vector<std::string> SHOOT_MODES = {"left_shoot", "right_shoot", "both_shoot"};

// 2026-12-09：从 SocketCAN 换成 TTL 串口（对接只能吃增量的简易舵机电控）
// 帧格式与 new_detect_test 完全一致：
//   云台 → 视觉（反馈，ASCII，'*' 结尾）：yaw <deg> pitch <deg> *
//     最简帧就是两个浮点数 "-12.35 3.80 *"；也兼容带标签的扩展帧
//     "yaw -12.35 pitch 3.80 speed 15.00 mode 1 shoot_mode 0 *"（按位置取数）。
//   视觉 → 云台（增量指令，ASCII，'#' 结尾）：r <dyaw_deg> <dpitch_deg> #
//   符号：yaw 左+右-，pitch 下+上-，单位一律是度。
// 分工：视觉侧做 PID（把绝对目标角误差换算成相对增量），电控只负责执行增量。
//   ⚠️ 这和 CAN 方案相反，电控那边绝对不能再做伺服，否则双环串联会震荡。
//   ⚠️ 简易云台没有弹速帧，弹速由 yaml 的 default_bullet_speed 兜底（弹道解算必需）。
class CBoard
{
public:
  std::atomic<double> bullet_speed{0.0};
  std::atomic<Mode> mode{Mode::auto_aim};
  std::atomic<ShootMode> shoot_mode{ShootMode::left_shoot};
  double ft_angle;  //无人机专有

  CBoard(const std::string & config_path);
  ~CBoard();

  Eigen::Quaterniond imu_at(std::chrono::steady_clock::time_point timestamp);

  void send(Command command);  // PID 有内部状态，不能是 const

private:
  struct IMUData
  {
    Eigen::Quaterniond q = Eigen::Quaterniond::Identity();
    double yaw_deg = 0.0;
    double pitch_deg = 0.0;
    std::chrono::steady_clock::time_point timestamp{};
  };

  // 单轴 PID 状态，实现参考 new_detect_test/include/tav_pose/ttl_serial.hpp 的 PidAxisState
  struct PidAxis
  {
    double integral = 0.0;
    bool has_prev_meas = false;
    double prev_meas = 0.0;
    double filt_d = 0.0;

    void reset();
    double step(
      double err_deg, bool has_meas, double meas_deg, double dt_s, double kp, double ki, double kd,
      double i_zone_deg, double i_max_deg, double deadband_deg, double max_out_deg);
  };

  void rx_loop();
  bool parse_feedback(const std::string & pkt);
  IMUData latest_feedback() const;
  static double wrap_deg_180(double deg);

  tools::ThreadSafeQueue<IMUData> queue_;
  std::deque<IMUData> rx_history_;   // 增量闭环取最新一帧
  mutable std::mutex rx_mutex_;

  std::unique_ptr<serial::Serial> serial_;
  bool mock_mode_ = false;
  std::atomic<bool> running_{false};
  std::atomic<bool> startup_done_{false};
  std::thread rx_thread_;

  IMUData data_ahead_;
  IMUData data_behind_;

  PidAxis pid_yaw_;
  PidAxis pid_pitch_;
  double ff_yaw_vel_lp_ = 0.0;
  double ff_pitch_vel_lp_ = 0.0;
  std::chrono::steady_clock::time_point last_pid_time_;
  bool has_last_pid_time_ = false;

  std::string serial_port_;
  int serial_baud_;
  // yaw 轴 PID + 速度前馈
  double yaw_kp_, yaw_ki_, yaw_kd_;
  double yaw_i_zone_, yaw_i_max_, yaw_deadband_, yaw_max_out_;
  double yaw_kff_ = 0.0, yaw_ff_max_ = 6.0;
  // pitch 轴 PID + 速度前馈
  double pitch_kp_, pitch_ki_, pitch_kd_;
  double pitch_i_zone_, pitch_i_max_, pitch_deadband_, pitch_max_out_;
  double pitch_kff_ = 0.0, pitch_ff_max_ = 3.0;
};

}  // namespace io

#endif  // IO__CBOARD_HPP
