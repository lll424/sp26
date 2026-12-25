#include "trajectory.hpp"

#include <cmath>

namespace tools
{
constexpr double g = 9.7833;

Trajectory::Trajectory(const double v0, const double d, const double h, const double k)
{
  // 弹速与参数异常保护（2026-11-21 加）
  // v0 = 0 时 a = g*d²/(2v0²) 会变成 inf/nan，后面的 `if (delta < 0)` 对 nan
  // 判为 false，会继续算出 nan 的 pitch；转成 int16 发到 CAN 就是任意值，
  // 云台会暴冲。弹速没收到（cboard 初始值 0）或解析失败时都可能触发。
  if (
    !std::isfinite(v0) || !std::isfinite(d) || !std::isfinite(h) || !std::isfinite(k) ||
    v0 < 1.0 || d < 1e-4) {
    unsolvable = true;
    pitch = 0.0;
    fly_time = 0.0;
    return;
  }

  // 水平二次空气阻力解析模型：
  //   x(t) = ln(1 + k * v0 * cos(theta) * t) / k  =>  t = ((exp(k*d) - 1) / k) / (v0 * cos(theta))
  // 令 d_eff = (exp(k*d) - 1) / k（k <= 0 时退化为 d），代入 z(t) = v0*sin(theta)*t - 0.5*g*t^2 = h
  // 并利用 1/cos^2(theta) = 1 + tan^2(theta)，可直接得到关于 tan(theta) 的精确解析二次方程，
  // 无需迭代、无收敛风险且计算开销与无阻力版本相同。
  double d_eff = d;
  if (k > 1e-9) {
    const double kd = k * d;
    if (kd > 10.0) {
      unsolvable = true;
      pitch = 0.0;
      fly_time = 0.0;
      return;
    }
    d_eff = std::expm1(kd) / k;
  }

  auto a = g * d_eff * d_eff / (2 * v0 * v0);
  auto b = -d_eff;
  auto c = a + h;
  auto delta = b * b - 4 * a * c;

  if (!std::isfinite(delta) || delta < 0) {
    unsolvable = true;
    pitch = 0.0;
    fly_time = 0.0;
    return;
  }

  unsolvable = false;
  auto tan_pitch_1 = (-b + std::sqrt(delta)) / (2 * a);
  auto tan_pitch_2 = (-b - std::sqrt(delta)) / (2 * a);
  auto pitch_1 = std::atan(tan_pitch_1);
  auto pitch_2 = std::atan(tan_pitch_2);
  auto t_1 = d_eff / (v0 * std::cos(pitch_1));
  auto t_2 = d_eff / (v0 * std::cos(pitch_2));

  pitch = (t_1 < t_2) ? pitch_1 : pitch_2;
  fly_time = (t_1 < t_2) ? t_1 : t_2;
}

}  // namespace tools