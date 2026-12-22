#include "commandgener.hpp"

#include "tools/math_tools.hpp"

namespace auto_aim
{
namespace multithread
{

CommandGener::CommandGener(
  auto_aim::Shooter & shooter, auto_aim::Aimer & aimer, io::CBoard & cboard,
  tools::Plotter & plotter, bool debug)
: shooter_(shooter), aimer_(aimer), cboard_(cboard), plotter_(plotter), stop_(false), debug_(debug)
{
  thread_ = std::thread(&CommandGener::generate_command, this);
}

CommandGener::~CommandGener()
{
  {
    std::lock_guard<std::mutex> lock(mtx_);
    stop_.store(true, std::memory_order_release);
  }
  cv_.notify_all();
  if (thread_.joinable()) thread_.join();
}

void CommandGener::push(
  const std::list<auto_aim::Target> & targets, const std::chrono::steady_clock::time_point & t,
  double bullet_speed, const Eigen::Vector3d & gimbal_pos)
{
  {
    std::lock_guard<std::mutex> lock(mtx_);
    latest_ = {targets, t, bullet_speed, gimbal_pos};
    ++version_;
  }
  cv_.notify_one();
}

void CommandGener::generate_command()
{
  auto t0 = std::chrono::steady_clock::now();
  // 固定 400Hz (2.5ms) 节拍：与实机增量 PID / 前馈标定节拍（原 ~383Hz, p50=2.48ms）对齐，
  // 避免 Aimer 提速后发包频率飙升 ~25% 导致增量环路等效增益 kp/kff 被静默放大而发抖
  constexpr auto kPeriod = std::chrono::microseconds(2500);
  auto next_tick = t0 + kPeriod;
  std::optional<Input> cached;
  uint64_t cached_version = 0;

  while (!stop_.load(std::memory_order_acquire)) {
    {
      std::lock_guard<std::mutex> lock(mtx_);
      if (version_ != cached_version) {
        cached = latest_;
        cached_version = version_;
      }
    }

    if (cached && tools::delta_time(std::chrono::steady_clock::now(), cached->t) < 0.2) {
      auto command = aimer_.aim(cached->targets_, cached->t, cached->bullet_speed);
      command.shoot = shooter_.shoot(command, aimer_, cached->targets_, cached->gimbal_pos);
      command.horizon_distance = cached->targets_.empty()
                                   ? 0
                                   : std::sqrt(
                                       tools::square(cached->targets_.front().ekf_x()[0]) +
                                       tools::square(cached->targets_.front().ekf_x()[2]));
      cboard_.send(command);
      if (debug_) {
        nlohmann::json data;
        // 注意：这里不要用 "t"！主循环也往 9870 发一帧数据且用了 "t"（含义是单圈耗时），
        // 本线程的 t 是"线程启动至今的秒数"，两者混在一起会让监视器读到无意义的均值。
        data["src"] = 2;  // 1 = 主循环，2 = 本线程
        data["cmd_t"] = tools::delta_time(std::chrono::steady_clock::now(), t0);
        data["cmd_yaw"] = command.yaw * 57.3;
        data["cmd_pitch"] = command.pitch * 57.3;
        data["cmd_yaw_vel"] = command.yaw_vel * 57.3;
        data["cmd_pitch_vel"] = command.pitch_vel * 57.3;
        data["shoot"] = command.shoot;
        data["horizon_distance"] = command.horizon_distance;
        plotter_.plot(data);
      }
    }

    auto now = std::chrono::steady_clock::now();
    if (next_tick < now) {
      // VM 调度偶发卡顿时跳过过期节拍，防止连续突发补发多包增量冲击云台
      next_tick = now + kPeriod;
    }
    std::this_thread::sleep_until(next_tick);
    next_tick += kPeriod;
  }
}

}  // namespace multithread

}  // namespace auto_aim