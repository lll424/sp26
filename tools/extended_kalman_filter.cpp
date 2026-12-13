#include "extended_kalman_filter.hpp"

#include <algorithm>
#include <cmath>
#include <numeric>

namespace tools
{
namespace
{
// 卡方分布的 95% 分位数（Wilson-Hilferty 近似，误差 < 0.5%）
// NIS 的自由度 = 观测维数，NEES 的自由度 = 状态维数
// 参考值：dof=4 -> 9.49，dof=11 -> 19.68
double chi2_95(int dof)
{
  const double k = static_cast<double>(dof);
  const double a = 2.0 / (9.0 * k);
  return k * std::pow(1.0 - a + 1.6448536 * std::sqrt(a), 3.0);
}
}  // namespace

ExtendedKalmanFilter::ExtendedKalmanFilter(
  const Eigen::VectorXd & x0, const Eigen::MatrixXd & P0,
  std::function<Eigen::VectorXd(const Eigen::VectorXd &, const Eigen::VectorXd &)> x_add)
: x(x0), P(P0), I(Eigen::MatrixXd::Identity(x0.rows(), x0.rows())), x_add(x_add)
{
  data["residual_yaw"] = 0.0;
  data["residual_pitch"] = 0.0;
  data["residual_distance"] = 0.0;
  data["residual_angle"] = 0.0;
  data["nis"] = 0.0;
  data["nees"] = 0.0;
  data["nis_fail"] = 0.0;
  data["nees_fail"] = 0.0;
  data["recent_nis_failures"] = 0.0;
  data["q_scale"] = 1.0;
  data["r_scale"] = 1.0;
  data["nis_ema"] = 1.0;
}

void ExtendedKalmanFilter::set_adaptive_config(const AdaptiveConfig & cfg)
{
  adaptive_cfg_ = cfg;
  q_scale_ = std::clamp(cfg.q_scale_init, cfg.q_scale_min, cfg.q_scale_max);
  nis_ema_ = 1.0;
  data["q_scale"] = q_scale_;
  data["nis_ema"] = nis_ema_;
}

Eigen::VectorXd ExtendedKalmanFilter::predict(const Eigen::MatrixXd & F, const Eigen::MatrixXd & Q)
{
  return predict(F, Q, [&](const Eigen::VectorXd & x) { return F * x; });
}

Eigen::VectorXd ExtendedKalmanFilter::predict(
  const Eigen::MatrixXd & F, const Eigen::MatrixXd & Q,
  std::function<Eigen::VectorXd(const Eigen::VectorXd &)> f)
{
  if (adaptive_cfg_.enable_adaptive_q) {
    P = F * P * F.transpose() + q_scale_ * Q;
  } else {
    P = F * P * F.transpose() + Q;
  }
  P = 0.5 * (P + P.transpose());
  x = f(x);
  return x;
}

Eigen::VectorXd ExtendedKalmanFilter::update(
  const Eigen::VectorXd & z, const Eigen::MatrixXd & H, const Eigen::MatrixXd & R,
  std::function<Eigen::VectorXd(const Eigen::VectorXd &, const Eigen::VectorXd &)> z_subtract)
{
  return update(z, H, R, [&](const Eigen::VectorXd & x) { return H * x; }, z_subtract);
}

Eigen::VectorXd ExtendedKalmanFilter::update(
  const Eigen::VectorXd & z, const Eigen::MatrixXd & H, const Eigen::MatrixXd & R,
  std::function<Eigen::VectorXd(const Eigen::VectorXd &)> h,
  std::function<Eigen::VectorXd(const Eigen::VectorXd &, const Eigen::VectorXd &)> z_subtract)
{
  const Eigen::VectorXd x_prior = x;
  const Eigen::VectorXd residual_prior = z_subtract(z, h(x_prior));  // 先验残差，卡方检验唯一正确的输入
  const Eigen::MatrixXd HP = H * P;
  const Eigen::MatrixXd S_prior = HP * H.transpose() + R;  // 先验创新协方差

  // 用 LDLT 求解先验 NIS，数值上比直接求逆更稳定
  const Eigen::LDLT<Eigen::MatrixXd> S_prior_ldlt(S_prior);
  const double nis = residual_prior.dot(S_prior_ldlt.solve(residual_prior));

  // 卡方检验阈值：取 95% 置信水平，自由度由维度自动确定
  const int z_dof = static_cast<int>(z.rows());
  const int x_dof = static_cast<int>(x.rows());
  const double nis_threshold = chi2_95(z_dof);
  const double nees_threshold = chi2_95(x_dof);

  // 抗单帧野值（Huber-like 测量噪声膨胀）：
  // 仅在单帧 NIS 远超门限、非装甲板切换帧、且尚未进入持续高机动状态时触发，
  // 防止偶发 PnP 跳变瞬间把速度/角速度拽飞，同时不阻塞真实持续机动。
  double r_scale = 1.0;
  const bool suppress_r = suppress_robust_r_once_;
  suppress_robust_r_once_ = false;
  if (adaptive_cfg_.enable_robust_r && !suppress_r) {
    const double r_gate = adaptive_cfg_.r_gate_scale * nis_threshold;
    if (nis > r_gate && nis_ema_ < adaptive_cfg_.nis_norm_high) {
      r_scale = std::min(nis / r_gate, adaptive_cfg_.r_scale_max);
    }
  }

  const Eigen::MatrixXd R_eff = (r_scale > 1.0) ? (r_scale * R) : R;
  Eigen::MatrixXd K;
  if (r_scale > 1.0) {
    const Eigen::MatrixXd S_eff = HP * H.transpose() + R_eff;
    K = S_eff.ldlt().solve(HP).transpose();
  } else {
    K = S_prior_ldlt.solve(HP).transpose();
  }

  // Stable Computation of the Posterior Covariance (Joseph form)
  // https://github.com/rlabbe/Kalman-and-Bayesian-Filters-in-Python/blob/master/07-Kalman-Filter-Math.ipynb
  const Eigen::MatrixXd I_KH = I - K * H;
  P = I_KH * P * I_KH.transpose() + K * R_eff * K.transpose();
  P = 0.5 * (P + P.transpose());

  x = x_add(x_prior, K * residual_prior);

  const Eigen::VectorXd dx = x - x_prior;
  const double nees = dx.dot(P.ldlt().solve(dx));

  // 自适应 Q 缩放：用非对称 EMA 跟踪归一化 NIS（稳态均值 ≈ 1.0）
  // 持续机动时快速放大 Q 消除滞后，恢复稳态时平滑降低 Q 压制抖动
  if (adaptive_cfg_.enable_adaptive_q) {
    const double nis_norm = nis / std::max(1, z_dof);
    const double nis_norm_clamped = std::min(nis_norm, 2.0 * adaptive_cfg_.nis_norm_high);
    double alpha = (nis_norm_clamped > nis_ema_) ? adaptive_cfg_.ema_alpha_up
                                                 : adaptive_cfg_.ema_alpha_down;
    // 若本帧触发了野值抑制，降低对 EMA 的拉升幅度，避免单帧野值误抬 Q
    if (r_scale > 1.0) alpha *= 0.25;
    nis_ema_ = (1.0 - alpha) * nis_ema_ + alpha * nis_norm_clamped;

    const double span = std::max(1e-6, adaptive_cfg_.nis_norm_high - adaptive_cfg_.nis_norm_low);
    const double t = std::clamp((nis_ema_ - adaptive_cfg_.nis_norm_low) / span, 0.0, 1.0);
    // 方差按对数空间插值，使 q_scale_min -> 1 -> q_scale_max 对称平滑
    q_scale_ =
      adaptive_cfg_.q_scale_min * std::pow(adaptive_cfg_.q_scale_max / adaptive_cfg_.q_scale_min, t);
  }

  const bool nis_failed = nis > nis_threshold;
  const bool nees_failed = nees > nees_threshold;
  if (nis_failed) nis_count_++;
  if (nees_failed) nees_count_++;
  data["nis_fail"] = nis_failed ? 1.0 : 0.0;
  data["nees_fail"] = nees_failed ? 1.0 : 0.0;
  total_count_++;
  last_nis = nis;

  recent_nis_failures.push_back(nis_failed ? 1 : 0);

  if (recent_nis_failures.size() > window_size) {
    recent_nis_failures.pop_front();
  }

  const int recent_failures =
    std::accumulate(recent_nis_failures.begin(), recent_nis_failures.end(), 0);
  const double recent_rate = static_cast<double>(recent_failures) / recent_nis_failures.size();

  if (residual_prior.rows() >= 4) {
    data["residual_yaw"] = residual_prior[0];
    data["residual_pitch"] = residual_prior[1];
    data["residual_distance"] = residual_prior[2];
    data["residual_angle"] = residual_prior[3];
  }
  data["nis"] = nis;
  data["nees"] = nees;
  data["recent_nis_failures"] = recent_rate;
  data["q_scale"] = q_scale_;
  data["r_scale"] = r_scale;
  data["nis_ema"] = nis_ema_;

  return x;
}

}  // namespace tools