#ifndef TOOLS__EXTENDED_KALMAN_FILTER_HPP
#define TOOLS__EXTENDED_KALMAN_FILTER_HPP

#include <Eigen/Dense>
#include <deque>
#include <functional>
#include <map>

namespace tools
{
class ExtendedKalmanFilter
{
public:
  Eigen::VectorXd x;
  Eigen::MatrixXd P;

  ExtendedKalmanFilter() = default;

  ExtendedKalmanFilter(
    const Eigen::VectorXd & x0, const Eigen::MatrixXd & P0,
    std::function<Eigen::VectorXd(const Eigen::VectorXd &, const Eigen::VectorXd &)> x_add =
      [](const Eigen::VectorXd & a, const Eigen::VectorXd & b) { return a + b; });

  Eigen::VectorXd predict(const Eigen::MatrixXd & F, const Eigen::MatrixXd & Q);

  Eigen::VectorXd predict(
    const Eigen::MatrixXd & F, const Eigen::MatrixXd & Q,
    std::function<Eigen::VectorXd(const Eigen::VectorXd &)> f);

  Eigen::VectorXd update(
    const Eigen::VectorXd & z, const Eigen::MatrixXd & H, const Eigen::MatrixXd & R,
    std::function<Eigen::VectorXd(const Eigen::VectorXd &, const Eigen::VectorXd &)> z_subtract =
      [](const Eigen::VectorXd & a, const Eigen::VectorXd & b) { return a - b; });

  Eigen::VectorXd update(
    const Eigen::VectorXd & z, const Eigen::MatrixXd & H, const Eigen::MatrixXd & R,
    std::function<Eigen::VectorXd(const Eigen::VectorXd &)> h,
    std::function<Eigen::VectorXd(const Eigen::VectorXd &, const Eigen::VectorXd &)> z_subtract =
      [](const Eigen::VectorXd & a, const Eigen::VectorXd & b) { return a - b; });

  // 自适应噪声配置（默认关闭，保持 auto_buff 等其他调用方行为不变）
  struct AdaptiveConfig
  {
    bool enable_adaptive_q = false;  // 基于 NIS 平滑值动态缩放过程噪声 Q
    bool enable_robust_r = false;    // 基于单帧马氏距离（Huber-like）膨胀异常观测噪声 R
    double q_scale_min = 0.25;       // 稳态时 Q 缩放下限（降抖）
    double q_scale_max = 3.0;        // 机动时 Q 缩放上限（抗滞后）
    double q_scale_init = 1.0;       // 初始 Q 缩放因子
    double ema_alpha_up = 0.25;      // 机动触发时 NIS EMA 上升速率（过滤单帧抖动，3~4帧响应真机动）
    double ema_alpha_down = 0.18;    // 恢复稳态时 NIS EMA 下降速率（机动结束迅速回稳）
    double nis_norm_low = 1.5;       // 归一化 NIS <= 此值视为稳态（4维下对应 NIS <= 6.0）
    double nis_norm_high = 5.0;      // 归一化 NIS >= 此值达到最大 Q 缩放（4维下对应 NIS >= 20.0）
    double r_gate_scale = 2.0;       // 触发 R 膨胀的门限倍率（相对于 chi2_95）
    double r_scale_max = 25.0;       // 单帧 R 膨胀上限
  };

  void set_adaptive_config(const AdaptiveConfig & cfg);
  double q_scale() const { return q_scale_; }
  void set_suppress_robust_r_once(bool suppress) { suppress_robust_r_once_ = suppress; }

  std::map<std::string, double> data;  //卡方检验数据
  std::deque<int> recent_nis_failures{0};
  size_t window_size = 100;
  double last_nis = 0.0;

private:
  Eigen::MatrixXd I;
  std::function<Eigen::VectorXd(const Eigen::VectorXd &, const Eigen::VectorXd &)> x_add;

  AdaptiveConfig adaptive_cfg_;
  double q_scale_ = 1.0;
  double nis_ema_ = 1.0;
  bool suppress_robust_r_once_ = false;

  int nees_count_ = 0;
  int nis_count_ = 0;
  int total_count_ = 0;
};

}  // namespace tools

#endif  // TOOLS__EXTENDED_KALMAN_FILTER_HPP