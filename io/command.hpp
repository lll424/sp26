#ifndef IO__COMMAND_HPP
#define IO__COMMAND_HPP

namespace io
{
struct Command
{
  bool control;
  bool shoot;
  double yaw;
  double pitch;
  double horizon_distance = 0;  //无人机专有
  double yaw_vel = 0;           // 瞄准点世界系角速度（rad/s，左正右负），供速度前馈用
  double pitch_vel = 0;         // 瞄准点世界系角速度（rad/s，下正上负），供速度前馈用
};

}  // namespace io

#endif  // IO__COMMAND_HPP