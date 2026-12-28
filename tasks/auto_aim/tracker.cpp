#include "tracker.hpp"

#include <yaml-cpp/yaml.h>

#include <tuple>

#include "tools/logger.hpp"
#include "tools/math_tools.hpp"

namespace auto_aim
{
Tracker::Tracker(const std::string & config_path, Solver & solver)
: solver_{solver},
  detect_count_(0),
  temp_lost_count_(0),
  state_{"lost"},
  pre_state_{"lost"},
  last_timestamp_(std::chrono::steady_clock::now()),
  omni_target_priority_{ArmorPriority::fifth}
{
  auto yaml = YAML::LoadFile(config_path);
  enemy_color_ = (yaml["enemy_color"].as<std::string>() == "red") ? Color::red : Color::blue;
  min_detect_count_ = yaml["min_detect_count"].as<int>();
  max_temp_lost_count_ = yaml["max_temp_lost_count"].as<int>();
  outpost_max_temp_lost_count_ = yaml["outpost_max_temp_lost_count"].as<int>();
  normal_temp_lost_count_ = max_temp_lost_count_;
  // 单板调试模式（可选配置，缺省关闭）
  // 用途：测试环境只有 1 块装甲板时，4 板模型会预测出 3 块幻影板，
  // 且 id 会在 0~3 之间乱跳（jumped 恒为真），a 被来回拽，w 完全不可信。
  single_armor_test_ = yaml["single_armor_test"] ? yaml["single_armor_test"].as<bool>() : false;

  // 图像中心取相机主点 (cx, cy)，不再写死 1440×1080（迈德威视是 1280×1024）
  img_center_ = cv::Point2f(1440 / 2, 1080 / 2);
  if (yaml["camera_matrix"]) {
    auto camera_matrix = yaml["camera_matrix"].as<std::vector<double>>();
    if (camera_matrix.size() >= 6) img_center_ = cv::Point2f(camera_matrix[2], camera_matrix[5]);
  }
}

std::string Tracker::state() const { return state_; }

bool Tracker::predict_armor_priors(
  std::chrono::steady_clock::time_point t, ArmorName & out_name,
  std::vector<Eigen::Vector4d> & out_xyza) const
{
  const bool valid_state =
    (state_ == "tracking") || (state_ == "temp_lost" && temp_lost_count_ <= 15);
  if (!valid_state || !target_.is_converged() || target_.diverged()) return false;
  const double dt = tools::delta_time(t, target_.last_time());
  if (dt < 0.0 || dt > 0.2) return false;
  Target copy = target_;
  copy.predict(t);
  out_name = copy.name;
  out_xyza = copy.armor_xyza_list();
  return !out_xyza.empty();
}

std::list<Target> Tracker::track(
  std::list<Armor> & armors, std::chrono::steady_clock::time_point t, bool use_enemy_color)
{
  auto dt = tools::delta_time(t, last_timestamp_);
  last_timestamp_ = t;

  // 时间间隔过长，说明可能发生了相机离线（放宽至 0.2s，兼容虚拟机 CPU 偶发 110~150ms 卡顿）
  if (state_ != "lost" && dt > 0.2) {
    tools::logger()->warn("[Tracker] Large dt: {:.3f}s", dt);
    state_ = "lost";
  }

  // 过滤掉非敌方装甲板（防止全向感知重载误锁队友）
  if (use_enemy_color) {
    armors.remove_if([&](const auto_aim::Armor & a) { return a.color != enemy_color_; });
  }
  // 过滤掉非敌方装甲板
  if (use_enemy_color) {
    armors.remove_if([&](const auto_aim::Armor & a) { return a.color != enemy_color_; });
  }

  // 过滤前哨站顶部装甲板
  // armors.remove_if([this](const auto_aim::Armor & a) {
  //   return a.name == ArmorName::outpost &&
  //          solver_.oupost_reprojection_error(a, 27.5 * CV_PI / 180.0) <
  //            solver_.oupost_reprojection_error(a, -15 * CV_PI / 180.0);
  // });

  // 优先选择靠近图像中心的装甲板
  armors.sort([this](const Armor & a, const Armor & b) {
    auto distance_1 = cv::norm(a.center - img_center_);
    auto distance_2 = cv::norm(b.center - img_center_);
    return distance_1 < distance_2;
  });

  // 按优先级排序，优先级最高在首位(优先级越高数字越小，1的优先级最高)
  armors.sort(
    [](const auto_aim::Armor & a, const auto_aim::Armor & b) { return a.priority < b.priority; });

  bool found;
  if (state_ == "lost") {
    found = set_target(armors, t);
  }

  else {
    found = update_target(armors, t);
  }

  state_machine(found);

  // 发散检测
  if (state_ != "lost" && target_.diverged()) {
    tools::logger()->debug("[Tracker] Target diverged!");
    state_ = "lost";
    return {};
  }

  // 收敛效果检测：
  if (
    state_ != "lost" &&
    std::accumulate(
      target_.ekf().recent_nis_failures.begin(), target_.ekf().recent_nis_failures.end(), 0) >=
      (0.4 * target_.ekf().window_size)) {
    tools::logger()->debug("[Target] Bad Converge Found!");
    state_ = "lost";
    return {};
  }

  if (state_ == "lost") return {};

  std::list<Target> targets = {target_};
  return targets;
}

std::tuple<omniperception::DetectionResult, std::list<Target>> Tracker::track(
  const std::vector<omniperception::DetectionResult> & detection_queue, std::list<Armor> & armors,
  std::chrono::steady_clock::time_point t, bool use_enemy_color)
{
  omniperception::DetectionResult switch_target{std::list<Armor>(), t, 0, 0};
  omniperception::DetectionResult temp_target{std::list<Armor>(), t, 0, 0};
  if (!detection_queue.empty()) {
    temp_target = detection_queue.front();
  }

  auto dt = tools::delta_time(t, last_timestamp_);
  last_timestamp_ = t;

  // 时间间隔过长，说明可能发生了相机离线（放宽至 0.2s，兼容虚拟机 CPU 偶发 110~150ms 卡顿）
  if (state_ != "lost" && dt > 0.2) {
    tools::logger()->warn("[Tracker] Large dt: {:.3f}s", dt);
    state_ = "lost";
  }

  // 过滤掉非敌方装甲板（防止全向感知重载误锁队友）
  if (use_enemy_color) {
    armors.remove_if([&](const auto_aim::Armor & a) { return a.color != enemy_color_; });
  }

  // 优先选择靠近图像中心的装甲板
  armors.sort([this](const Armor & a, const Armor & b) {
    auto distance_1 = cv::norm(a.center - img_center_);
    auto distance_2 = cv::norm(b.center - img_center_);
    return distance_1 < distance_2;
  });

  // 按优先级排序，优先级最高在首位(优先级越高数字越小，1的优先级最高)
  armors.sort([](const Armor & a, const Armor & b) { return a.priority < b.priority; });

  bool found;
  if (state_ == "lost") {
    found = set_target(armors, t);
  }

  // 此时主相机画面中出现了优先级更高的装甲板，切换目标
  else if (state_ == "tracking" && !armors.empty() && armors.front().priority < target_.priority) {
    found = set_target(armors, t);
    tools::logger()->debug("auto_aim switch target to {}", ARMOR_NAMES[armors.front().name]);
  }

  // 此时全向感知相机画面中出现了优先级更高的装甲板，切换目标
  else if (
    state_ == "tracking" && !temp_target.armors.empty() &&
    temp_target.armors.front().priority < target_.priority && target_.convergened()) {
    state_ = "switching";
    temp_lost_count_ = 0;
    switch_target = omniperception::DetectionResult{
      temp_target.armors, t, temp_target.delta_yaw, temp_target.delta_pitch};
    omni_target_priority_ = temp_target.armors.front().priority;
    found = false;
    tools::logger()->debug("omniperception find higher priority target");
  }

  else if (state_ == "switching") {
    found = !armors.empty() && armors.front().priority == omni_target_priority_;
  }

  else if (state_ == "detecting" && pre_state_ == "switching") {
    found = set_target(armors, t);
  }

  else {
    found = update_target(armors, t);
  }

  pre_state_ = state_;
  // 更新状态机
  state_machine(found);

  // 发散检测
  if (state_ != "lost" && target_.diverged()) {
    tools::logger()->debug("[Tracker] Target diverged!");
    state_ = "lost";
    return {switch_target, {}};  // 返回switch_target和空的targets
  }

  if (
    state_ != "lost" &&
    std::accumulate(
      target_.ekf().recent_nis_failures.begin(), target_.ekf().recent_nis_failures.end(), 0) >=
      (0.4 * target_.ekf().window_size)) {
    tools::logger()->debug("[Target] Bad Converge Found!");
    state_ = "lost";
    return {switch_target, {}};
  }

  if (state_ == "lost") return {switch_target, {}};  // 返回switch_target和空的targets

  std::list<Target> targets = {target_};
  return {switch_target, targets};
}

void Tracker::state_machine(bool found)
{
  if (state_ == "lost") {
    if (!found) return;

    state_ = "detecting";
    detect_count_ = 1;
  }

  else if (state_ == "detecting") {
    if (found) {
      detect_count_++;
      if (detect_count_ >= min_detect_count_) state_ = "tracking";
    } else {
      detect_count_ = 0;
      state_ = "lost";
    }
  }

  else if (state_ == "tracking") {
    if (found) return;

    temp_lost_count_ = 1;
    state_ = "temp_lost";
  }

  else if (state_ == "switching") {
    if (found) {
      state_ = "detecting";
      detect_count_ = 0;
    } else {
      temp_lost_count_++;
      if (temp_lost_count_ > 200) state_ = "lost";
    }
  }

  else if (state_ == "temp_lost") {
    if (found) {
      state_ = "tracking";
    } else {
      temp_lost_count_++;
      if (target_.name == ArmorName::outpost)
        //前哨站的temp_lost_count需要设置的大一些
        max_temp_lost_count_ = outpost_max_temp_lost_count_;
      else
        max_temp_lost_count_ = normal_temp_lost_count_;

      if (temp_lost_count_ > max_temp_lost_count_) state_ = "lost";
    }
  }
}

bool Tracker::set_target(std::list<Armor> & armors, std::chrono::steady_clock::time_point t)
{
  if (armors.empty()) return false;

  auto & armor = armors.front();
  solver_.solve(armor);

  // 根据兵种优化初始化参数
  auto is_balance = (armor.type == ArmorType::big) &&
                    (armor.name == ArmorName::three || armor.name == ArmorName::four ||
                     armor.name == ArmorName::five);

  if (is_balance) {
    Eigen::VectorXd P0_dig{{1, 64, 1, 64, 1, 64, 0.4, 100, 1, 1, 1}};
    target_ = Target(armor, t, 0.2, 2, P0_dig);
  }

  else if (armor.name == ArmorName::outpost) {
    Eigen::VectorXd P0_dig{{1, 64, 1, 64, 1, 81, 0.4, 100, 1e-4, 0, 0}};
    target_ = Target(armor, t, 0.2765, 3, P0_dig);
  }

  else if (armor.name == ArmorName::base) {
    Eigen::VectorXd P0_dig{{1, 64, 1, 64, 1, 64, 0.4, 100, 1e-4, 0, 0}};
    target_ = Target(armor, t, 0.3205, 3, P0_dig);
  }

  else {
    // 2026-11-18: r 的先验方差 1 -> 1e-4，把半径钉在初始值上。
    // 原因：单块装甲板可见时，"中心不动+半径r+转角a" 与 "半径≈0+转角不变+中心绕圈平移"
    // 是数学等价的两个解（残差都是 0，nis 也正常）。r 的先验给 σ=1m 时，
    // 滤波器会滑进退化解：实测旋转时 r 从 0.18 崩到 0.13±0.06，绿框表现为平移而非绕转。
    // 前哨站/基地分支本来就用 1e-4，此处对齐。
    //
    // 初值 0.2 -> 0.3：卷尺实测本车"转轴中心到装甲板面"= 0.30 m。
    // 之前滤波器给出的 0.18~0.19 是欠定问题的任意解，不是测量值——
    // 目标静止时 r 不可观测（armor = center - r·u(a) 只有 2 个方程却有 4 个未知量），
    // 0.19 和 0.30 在观测上完全等价，滤波器没有绝对参照去发现错误。
    // 结论：几何量信卷尺，不要信静止状态下的估计值。
    //
    // 2026-11-21: l 和 h 的先验方差 1 -> 1e-2。
    //   l = 1/3 号板半径 − 0/2 号板半径，h = 两者的高度差。
    //   这两个是【真实存在、可能几十厘米】的物理量：
    //     - 车体是矩形时，左右板到中心距离 ≠ 前后板，l 可能有几十毫米
    //     - 装甲板不等高时，h 可能是几十毫米
    //   所以不能钉死为 0，必须让滤波器能学到。
    //
    //   但原来给 1（σ=1m）又太放开了：只要 id 在 1/3 之间跳，
    //   滤波器就会把 l 拽到任意值去拟合同一块板的观测。实测跑出过 l=-8.479
    //   （当时 r 只有 0.275），r+l 直接变负数，撞上 diverged() 判据，
    //   目标被丢弃 —— 这就是"预测其他装甲板不准"的直接原因。
    //
    //   σ=10cm 的理由：3σ = ±30cm，覆盖矩形车体的半径差与常见高度差，
    //   同时挡住 1 米级的失控漂移。
    if (single_armor_test_) {
      Eigen::VectorXd P0_dig{{1, 64, 1, 64, 1, 64, 0.4, 100, 1e-4, 1e-2, 1e-2}};
      target_ = Target(armor, t, 0.3, 1, P0_dig);
      tools::logger()->warn("[Tracker] single_armor_test 开启：按 1 块装甲板建模（仅供联调）");
    } else {
      // 多半径 IMM（5 档并行子模型）：无缝覆盖 [0.13, 0.47]m 任意敌车/靶架半径。
      // 每个子模型半径仅保留 σ=2cm 微调余量（4e-4），彻底避免单板退化塌陷，
      // 见双板或切板时按先验观测似然自动收敛到真实半径，无需手动写死半径初值。
      const std::vector<double> candidate_radii = {0.18, 0.23, 0.28, 0.33, 0.38};
      // P0_vz = 0.01 压制虚假竖直速度；P0_l = 2.5e-3 (σ=5cm) 适配未知矩形长短轴；P0_h = 1e-2 (σ=10cm) 适配未知高低板差
      Eigen::VectorXd P0_dig{{1, 9, 1, 9, 1, 0.01, 0.4, 25, 4e-4, 2.5e-3, 1e-2}};
      target_ = Target(armor, t, candidate_radii, 4, P0_dig);
    }
  }

  return true;
}

bool Tracker::update_target(std::list<Armor> & armors, std::chrono::steady_clock::time_point t)
{
  target_.predict(t);

  // 同帧多块装甲板使用同一份预测先验求解 PnP，再以单步联合观测（4D/8D）送入滤波器
  const auto pred_xyza = target_.armor_xyza_list();
  std::vector<Armor> matched_armors;
  matched_armors.reserve(2);
  for (auto & armor : armors) {
    if (armor.name != target_.name || armor.type != target_.armor_type) continue;
    solver_.solve(armor, pred_xyza);
    matched_armors.push_back(armor);
  }

  if (matched_armors.empty()) return false;

  return target_.update_batch(matched_armors);
}

}  // namespace auto_aim