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
}

Eigen::VectorXd ExtendedKalmanFilter::predict(const Eigen::MatrixXd & F, const Eigen::MatrixXd & Q)
{
  return predict(F, Q, [&](const Eigen::VectorXd & x) { return F * x; });
}

Eigen::VectorXd ExtendedKalmanFilter::predict(
  const Eigen::MatrixXd & F, const Eigen::MatrixXd & Q,
  std::function<Eigen::VectorXd(const Eigen::VectorXd &)> f)
{
  P = F * P * F.transpose() + Q;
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
  std::function<Eigen::VectorXd(const Eigen::VectorXd &, const Eigen::VectorXd &)> z_subtract,
  double nis_gate, double geom_gamma, const Eigen::MatrixXd * R_nis, double height_gamma)
{
  Eigen::VectorXd x_prior = x;
  Eigen::MatrixXd S_pred = H * P * H.transpose();
  const Eigen::MatrixXd & R_eval = (R_nis != nullptr) ? *R_nis : R;
  Eigen::MatrixXd S_eval = 0.5 * (S_pred + R_eval + (S_pred + R_eval).transpose());
  Eigen::LDLT<Eigen::MatrixXd> S_eval_ldlt(S_eval);
  Eigen::VectorXd residual_prior = z_subtract(z, h(x_prior));  // 先验残差，卡方检验唯一正确的输入

  /// 卡方检验（先算先验 NIS，再决定是否门控拒收）
  // 必须用先验残差与先验创新协方差：若用后验量，残差已被卡尔曼增益吸收，
  // nis 会系统性趋近 0（实测恒为 0.00），一致性检验彻底失效
  double nis = residual_prior.dot(S_eval_ldlt.solve(residual_prior));

  // 先验创新协方差的对数行列式 log|S|，供多模型 IMM 计算观测对数似然使用
  double log_det_s = 0.0;
  bool s_pos_def = (S_eval_ldlt.info() == Eigen::Success);
  if (s_pos_def) {
    const auto d_vec = S_eval_ldlt.vectorD();
    for (Eigen::Index i = 0; i < d_vec.size(); ++i) {
      if (d_vec[i] > 1e-18 && std::isfinite(d_vec[i])) {
        log_det_s += std::log(d_vec[i]);
      } else {
        s_pos_def = false;
        break;
      }
    }
  }
  last_log_det_s = s_pos_def ? log_det_s : 0.0;

  // 卡方检验阈值：取 95% 置信水平，自由度由维度自动确定
  const double nis_threshold = chi2_95(static_cast<int>(z.rows()));
  const bool nis_failed = !s_pos_def || !std::isfinite(nis) || nis < 0.0 || nis > nis_threshold;
  if (nis_failed) nis_count_++;
  data["nis_fail"] = nis_failed ? 1.0 : 0.0;
  total_count_++;
  last_nis = nis;

  recent_nis_failures.push_back(nis_failed ? 1 : 0);
  if (recent_nis_failures.size() > window_size) {
    recent_nis_failures.pop_front();
  }

  int recent_failures = std::accumulate(recent_nis_failures.begin(), recent_nis_failures.end(), 0);
  double recent_rate = static_cast<double>(recent_failures) / recent_nis_failures.size();

  if (residual_prior.size() > 0) data["residual_yaw"] = residual_prior[0];
  if (residual_prior.size() > 1) data["residual_pitch"] = residual_prior[1];
  if (residual_prior.size() > 2) data["residual_distance"] = residual_prior[2];
  if (residual_prior.size() > 3) data["residual_angle"] = residual_prior[3];
  data["nis"] = nis;
  data["recent_nis_failures"] = recent_rate;

  // 单帧 NIS 异常值门控：极度离群或非正定创新协方差不更新状态与协方差，防止把速度拽飞
  if (!s_pos_def || !std::isfinite(nis) || nis < 0.0 || (nis_gate > 0.0 && nis > nis_gate)) {
    last_update_rejected = true;
    data["nees"] = 0.0;
    data["nees_fail"] = 0.0;
    return x;
  }

  Eigen::MatrixXd K;
  if (R_nis == nullptr) {
    K = S_eval_ldlt.solve(H * P).transpose();
  } else {
    Eigen::MatrixXd S_upd = 0.5 * (S_pred + R + (S_pred + R).transpose());
    Eigen::LDLT<Eigen::MatrixXd> S_upd_ldlt(S_upd);
    bool s_upd_ok = (S_upd_ldlt.info() == Eigen::Success);
    if (s_upd_ok) {
      const auto d_upd = S_upd_ldlt.vectorD();
      for (Eigen::Index i = 0; i < d_upd.size(); ++i) {
        if (!(d_upd[i] > 1e-18 && std::isfinite(d_upd[i]))) {
          s_upd_ok = false;
          break;
        }
      }
    }
    if (!s_upd_ok) {
      last_update_rejected = true;
      return x;
    }
    K = S_upd_ldlt.solve(H * P).transpose();
  }
  if (!K.allFinite()) {
    last_update_rejected = true;
    return x;
  }
  last_update_rejected = false;

  // 刚体几何软阻尼：水平半径/长短轴 (r, l) 与竖直高差 h 独立缩放，
  // 避免水平门控误冻结正交的竖直高差 h 学习；配合 Joseph 形式协方差更新严格保持 P 对称半正定
  if (K.rows() >= 11) {
    const double g_rl = std::clamp(geom_gamma, 0.0, 1.0);
    const double g_h = std::clamp((height_gamma >= 0.0) ? height_gamma : geom_gamma, 0.0, 1.0);
    if (g_rl < 1.0) {
      K.row(8) *= g_rl;
      K.row(9) *= g_rl;
    }
    if (g_h < 1.0) {
      K.row(10) *= g_h;
    }
  }

  Eigen::VectorXd dx = K * residual_prior;

  // Stable Compution of the Posterior Covariance
  // https://github.com/rlabbe/Kalman-and-Bayesian-Filters-in-Python/blob/master/07-Kalman-Filter-Math.ipynb
  Eigen::MatrixXd I_KH = I - K * H;
  P = I_KH * P * I_KH.transpose() + K * R * K.transpose();
  P = 0.5 * (P + P.transpose());

  x = x_add(x_prior, dx);

  // 状态更新量直接取 dx = K * residual_prior（避免角度跨 ±π 时 x - x_prior 跳变 2π）；
  // 对对称半正定矩阵 P 用特征分解做广义逆，避免前哨站/基地等零方差冻结维度导致 P.inverse() 出 NaN。
  double nees = 0.0;
  int eff_dof = 0;
  Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> es(P);
  if (es.info() == Eigen::Success) {
    const auto & evals = es.eigenvalues();
    const auto & evecs = es.eigenvectors();
    const double max_eval = evals.size() > 0 ? evals.maxCoeff() : 0.0;
    const double tol = std::max(1e-12, max_eval * 1e-9);
    const Eigen::VectorXd proj = evecs.transpose() * dx;
    for (Eigen::Index i = 0; i < evals.size(); ++i) {
      if (evals[i] > tol) {
        nees += (proj[i] * proj[i]) / evals[i];
        eff_dof++;
      }
    }
  }

  const double nees_threshold = eff_dof > 0 ? chi2_95(eff_dof) : 0.0;
  const bool nees_failed = eff_dof > 0 && nees > nees_threshold;
  if (nees_failed) nees_count_++;
  data["nees"] = nees;
  data["nees_fail"] = nees_failed ? 1.0 : 0.0;

  return x;
}

}  // namespace tools