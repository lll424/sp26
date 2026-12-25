#ifndef TOOLS__TRAJECTORY_HPP
#define TOOLS__TRAJECTORY_HPP

namespace tools
{
struct Trajectory
{
  bool unsolvable;
  double fly_time;
  double pitch;  // 抬头为正

  // 考虑水平空气阻力的弹道解算（k <= 0 时退化为无阻力真空模型）
  // v0 子弹初速度大小，单位：m/s
  // d  目标水平距离，单位：m
  // h  目标竖直高度，单位：m
  // k  水平空气阻力系数，单位：1/m（17mm 弹丸标准值约 0.019，42mm 约 0.0056）
  Trajectory(const double v0, const double d, const double h, const double k = 0.019);
};

}  // namespace tools

#endif  // TOOLS__TRAJECTORY_HPP