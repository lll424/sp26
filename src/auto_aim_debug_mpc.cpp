#include <fmt/core.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <memory>
#include <nlohmann/json.hpp>
#include <opencv2/opencv.hpp>
#include <thread>
#include <yaml-cpp/yaml.h>

#include "io/camera.hpp"
#include "io/gimbal/gimbal.hpp"
#include "tasks/auto_aim/multithread/mt_detector.hpp"
#include "tasks/auto_aim/planner/planner.hpp"
#include "tasks/auto_aim/pure_m1_detector.hpp"
#include "tasks/auto_aim/solver.hpp"
#include "tasks/auto_aim/tracker.hpp"
#include "tools/exiter.hpp"
#include "tools/img_tools.hpp"
#include "tools/logger.hpp"
#include "tools/math_tools.hpp"
#include "tools/plotter.hpp"
#include "tools/thread_safe_queue.hpp"

using namespace std::chrono_literals;

const std::string keys =
  "{help h usage ? |                            | 输出命令行参数说明}"
  "{@config-path   | configs/infantry_mpc.yaml  | 位置参数，yaml配置文件路径 }";

int main(int argc, char * argv[])
{
  tools::Exiter exiter;
  tools::Plotter plotter;

  cv::CommandLineParser cli(argc, argv, keys);
  auto config_path = cli.get<std::string>(0);
  if (cli.has("help") || config_path.empty()) {
    cli.printMessage();
    return 0;
  }

  io::Gimbal gimbal(config_path);
  io::Camera camera(config_path);

  auto yaml = YAML::LoadFile(config_path);
  const std::string detector_type =
    yaml["detector_type"] ? yaml["detector_type"].as<std::string>() : "yolo";
  const bool use_pure_m1 = (detector_type == "pure_m1");

  std::unique_ptr<auto_aim::multithread::MultiThreadDetector> yolo_detector;
  std::unique_ptr<auto_aim::PureM1Detector> m1_detector;
  if (use_pure_m1) {
    m1_detector = std::make_unique<auto_aim::PureM1Detector>(config_path, true);
  } else {
    yolo_detector = std::make_unique<auto_aim::multithread::MultiThreadDetector>(config_path, false);
  }

  auto_aim::Solver solver(config_path);
  if (use_pure_m1) solver.set_undistorted_input(m1_detector->use_undistort());
  auto_aim::Tracker tracker(config_path, solver);
  auto_aim::Planner planner(config_path);

  tools::ThreadSafeQueue<std::optional<auto_aim::Target>, true> target_queue(1);
  target_queue.push(std::nullopt);

  std::atomic<bool> quit = false;
  std::atomic<bool> is_center_aim = false;
  auto detect_thread = std::thread([&]() {
    cv::Mat cap_img;
    std::chrono::steady_clock::time_point cap_t;
    while (!quit && !exiter.exit()) {
      const bool ready =
        use_pure_m1 ? m1_detector->wait_for_slot() : yolo_detector->wait_for_slot();
      if (!ready) break;
      camera.read(cap_img, cap_t);
      if (quit || exiter.exit() || cap_img.empty()) break;
      if (use_pure_m1) {
        m1_detector->push(std::move(cap_img), cap_t);
      } else {
        yolo_detector->push(std::move(cap_img), cap_t);
      }
    }
    if (m1_detector) m1_detector->stop();
    if (yolo_detector) yolo_detector->stop();
  });

  auto plan_thread = std::thread([&]() {
    auto t0 = std::chrono::steady_clock::now();
    constexpr auto kPeriod = 10ms;  // 100 Hz 确定性发包节拍
    auto next_tick = std::chrono::steady_clock::now();
    uint16_t last_bullet_count = 0;

    bool was_firing = false;
    int err_y_bad_ticks = 0;
    double filt_lag_comp_y = 0.0;
    double filt_lag_comp_p = 0.0;

    // 1Hz 火控发弹统计（自动写入 logs/YYYY-MM-DD_HH-MM-SS.log）
    auto fire_win_t0 = std::chrono::steady_clock::now();
    int win_ticks = 0;
    int win_ctrl = 0;
    int win_pfire = 0;
    int win_sfire = 0;
    int win_bursts = 0;
    int win_blk_y = 0;
    int win_blk_p = 0;
    int win_blk_t = 0;
    double win_err_y_sum = 0.0;
    double win_w_sum = 0.0;
    int win_center = 0;

    long long tot_ctrl_ticks = 0;
    long long tot_pfire_ticks = 0;
    long long tot_sfire_ticks = 0;
    long long tot_bursts = 0;

    while (!quit) {
      auto target = target_queue.front();
      if (target.has_value() &&
          tools::delta_time(std::chrono::steady_clock::now(), target->last_time()) > 0.25) {
        target = std::nullopt;
      }
      auto gs = gimbal.state();
      auto plan = planner.plan(target, gs.bullet_speed);

      // 真机闭环开火门控（按实测 32ms*vel+0.50° 云台滞后模型 + 进门轨迹检查 + 20ms err_y 防频闪）
      bool safe_fire = false;
      double cur_err_y_deg = 0.0;
      bool blk_y = false, blk_p = false, blk_t = false;
      if (plan.control && target.has_value() && target->is_converged()) {
        const auto & x = target->ekf_x();
        const double dist = std::max(std::hypot(x[0], x[2]), 0.5);
        const double face_dist = std::max(dist - std::clamp(x[8], 0.15, 0.45), 0.45);
        const double half_w = (target->armor_type == auto_aim::ArmorType::big) ? 0.115 : 0.0675;
        const double max_yaw_tol = (target->armor_type == auto_aim::ArmorType::big) ? 0.140 : 0.110;
        const double yaw_tol_on = std::clamp(std::atan2(1.05 * half_w, face_dist), 0.022, max_yaw_tol);
        const double pitch_tol_on = std::clamp(std::atan2(1.25 * 0.028, face_dist), 0.020, 0.075);
        constexpr double kGimbalFollowLag = 0.032;              // s，实测带前馈云台速度斜率 (~31.7ms)
        constexpr double kGimbalStaticLagRad = 0.50 / 57.2957795;  // rad，实测静摩擦/死区截距 (~0.56°)
        const double raw_lag_comp_y = std::clamp(
          plan.yaw_vel * kGimbalFollowLag + kGimbalStaticLagRad * std::tanh(plan.yaw_vel / 0.25),
          -0.095, 0.095);
        const double raw_lag_comp_p = std::clamp(plan.pitch_vel * kGimbalFollowLag, -0.045, 0.045);
        // 匹配云台机械惯量/前馈低通时间常数(~30ms)，消除切板过零换向时 expected_yaw 瞬间跳变 1° 导致把单板连发窗劈成两段
        filt_lag_comp_y += 0.28 * (raw_lag_comp_y - filt_lag_comp_y);
        filt_lag_comp_p += 0.28 * (raw_lag_comp_p - filt_lag_comp_p);
        const double expected_yaw = tools::limit_rad(plan.yaw - filt_lag_comp_y);
        const double expected_pitch = plan.pitch - filt_lag_comp_p;
        const double err_y = std::abs(tools::limit_rad(gs.yaw - expected_yaw));
        const double err_p = std::abs(gs.pitch - expected_pitch);
        const double traj_err_y = static_cast<double>(plan.fire_traj_err_yaw);
        cur_err_y_deg = err_y * 57.2957795;

        if (!was_firing) {
          safe_fire = plan.fire && (traj_err_y < yaw_tol_on) && (err_y < yaw_tol_on) &&
                      (err_p < pitch_tol_on);
          err_y_bad_ticks = 0;
          if (plan.fire && !safe_fire) {
            blk_y = (err_y >= yaw_tol_on);
            blk_p = (err_p >= pitch_tol_on);
            blk_t = (traj_err_y >= yaw_tol_on);
          }
        } else {
          // 切板前 plan.fire 一旦置 0 立即干脆收火；跟踪中容忍 <=40ms 的小幅换向抖动(<2.2x)，彻底杜绝把单板 190ms 窗劈成两段短脉冲
          const bool err_y_hard_bad = (err_y >= 2.2 * yaw_tol_on);
          err_y_bad_ticks = (err_y < 1.35 * yaw_tol_on) ? 0 : std::min(err_y_bad_ticks + 1, 99);
          const bool err_y_ok = plan.center_aim ? (err_y < 1.35 * yaw_tol_on)
                                                : (!err_y_hard_bad && err_y_bad_ticks <= 4);
          safe_fire = plan.fire && (traj_err_y < 1.35 * yaw_tol_on) && err_y_ok &&
                      (err_p < 1.35 * pitch_tol_on);
          if (plan.fire && !safe_fire) {
            blk_y = !err_y_ok;
            blk_p = (err_p >= 1.35 * pitch_tol_on);
            blk_t = (traj_err_y >= 1.35 * yaw_tol_on);
          }
        }
      } else {
        err_y_bad_ticks = 99;
        filt_lag_comp_y = 0.0;
        filt_lag_comp_p = 0.0;
      }

      if (safe_fire && !was_firing) {
        win_bursts++;
        tot_bursts++;
      }
      was_firing = safe_fire;
      is_center_aim.store(plan.center_aim, std::memory_order_relaxed);

      win_ticks++;
      if (plan.control) {
        win_ctrl++;
        tot_ctrl_ticks++;
        win_err_y_sum += cur_err_y_deg;
        if (target.has_value()) win_w_sum += target->ekf_x()[7];
      }
      if (plan.fire) {
        win_pfire++;
        tot_pfire_ticks++;
      }
      if (safe_fire) {
        win_sfire++;
        tot_sfire_ticks++;
      }
      if (plan.center_aim) win_center++;
      if (blk_y) win_blk_y++;
      if (blk_p) win_blk_p++;
      if (blk_t) win_blk_t++;

      const auto now_fire = std::chrono::steady_clock::now();
      if (tools::delta_time(now_fire, fire_win_t0) >= 1.0) {
        const double avg_ey = (win_ctrl > 0) ? (win_err_y_sum / win_ctrl) : 0.0;
        const double avg_w = (win_ctrl > 0) ? (win_w_sum / win_ctrl) : 0.0;
        const int fire_ms = win_sfire * 10;
        const int avg_burst_ms = (win_bursts > 0) ? (fire_ms / win_bursts) : 0;
        const double est_shots_s = (fire_ms * 0.001) * 25.0;  // 15000RPM 实测3600°/格 稳态 25.0发/s
        tools::logger()->info(
          "[FIRE] mode={} | w={:+.2f} | ctrl={}/{} | pfire={} | send_fire={} ({}ms, bursts={}, avg={}ms, est~{:.1f}发) | blk(y/p/t)={}/{}/{} | |err_y|={:.2f}deg",
          (win_center > win_ticks / 2) ? "CENTER" : "TRACK", avg_w, win_ctrl, win_ticks, win_pfire,
          win_sfire, fire_ms, win_bursts, avg_burst_ms, est_shots_s, win_blk_y, win_blk_p,
          win_blk_t, avg_ey);
        fire_win_t0 = now_fire;
        win_ticks = win_ctrl = win_pfire = win_sfire = win_bursts = 0;
        win_blk_y = win_blk_p = win_blk_t = win_center = 0;
        win_err_y_sum = win_w_sum = 0.0;
      }

      gimbal.send(
        plan.control, safe_fire, plan.yaw, plan.yaw_vel, plan.yaw_acc, plan.pitch, plan.pitch_vel,
        plan.pitch_acc);

      auto fired = gs.bullet_count > last_bullet_count;
      last_bullet_count = gs.bullet_count;

      nlohmann::json data;
      data["t"] = tools::delta_time(std::chrono::steady_clock::now(), t0);

      data["gimbal_yaw"] = gs.yaw;
      data["gimbal_yaw_vel"] = gs.yaw_vel;
      data["gimbal_pitch"] = gs.pitch;
      data["gimbal_pitch_vel"] = gs.pitch_vel;

      data["target_yaw"] = plan.target_yaw;
      data["target_pitch"] = plan.target_pitch;

      data["plan_yaw"] = plan.yaw;
      data["plan_yaw_vel"] = plan.yaw_vel;
      data["plan_yaw_acc"] = plan.yaw_acc;

      data["plan_pitch"] = plan.pitch;
      data["plan_pitch_vel"] = plan.pitch_vel;
      data["plan_pitch_acc"] = plan.pitch_acc;

      data["fire"] = safe_fire ? 1 : 0;
      data["plan_fire"] = plan.fire ? 1 : 0;
      data["center_aim"] = plan.center_aim ? 1 : 0;
      data["fired"] = fired ? 1 : 0;
      data["bullet_speed"] = gs.bullet_speed;

      if (target.has_value()) {
        const auto & ex = target->ekf_x();
        data["dist"] = std::hypot(ex[0], ex[2]);
        data["target_z"] = ex[4];
        data["target_vz"] = ex[5];
        data["w"] = ex[7];
        data["r"] = ex[8];
        data["l"] = ex[9];
        data["h"] = ex[10];
        data["plate_id"] = target->last_id;
        const auto & ekf_data = target->ekf().data;
        if (ekf_data.count("r_locked")) data["r_locked"] = ekf_data.at("r_locked");
        if (ekf_data.count("imm_best_r")) data["imm_best_r"] = ekf_data.at("imm_best_r");
        if (ekf_data.count("imm_best_w")) data["imm_best_w"] = ekf_data.at("imm_best_w");
        if (ekf_data.count("nis")) data["nis"] = ekf_data.at("nis");
      } else {
        data["w"] = 0.0;
        data["r"] = 0.0;
        data["l"] = 0.0;
        data["h"] = 0.0;
        data["r_locked"] = 0.0;
      }

      plotter.plot(data);

      next_tick += kPeriod;
      auto now = std::chrono::steady_clock::now();
      if (now > next_tick + 20ms) next_tick = now;
      std::this_thread::sleep_until(next_tick);
    }
    tools::logger()->info(
      "[FIRE TOTAL] ctrl={} ticks ({:.2f}s) | pfire={} ({:.1f}%) | send_fire={} ({:.2f}s, {:.1f}%) | bursts={} | avg_burst={}ms | est_shots~{:.1f}发",
      tot_ctrl_ticks, tot_ctrl_ticks * 0.01, tot_pfire_ticks,
      tot_ctrl_ticks > 0 ? (100.0 * tot_pfire_ticks / tot_ctrl_ticks) : 0.0, tot_sfire_ticks,
      tot_sfire_ticks * 0.01, tot_ctrl_ticks > 0 ? (100.0 * tot_sfire_ticks / tot_ctrl_ticks) : 0.0,
      tot_bursts, tot_bursts > 0 ? (tot_sfire_ticks * 10 / tot_bursts) : 0,
      (tot_sfire_ticks * 0.01) * 25.0);
  });

  auto fps_window_start = std::chrono::steady_clock::now();
  int fps_frames = 0;
  int m1_raw_frames = 0;
  int m1_pass_frames = 0;
  int m1_enemy_frames = 0;
  int m1_swaps = 0;
  int m1_rej = 0;
  int m1_cls_sum[3] = {0, 0, 0};
  double m1_dist_sum = 0.0;
  int m1_dist_cnt = 0;
  int trk_ok_frames = 0;
  double age_sum_ms = 0.0;
  double current_fps = 0.0;

  while (!exiter.exit()) {
    cv::Mat img;
    std::list<auto_aim::Armor> armors;
    std::chrono::steady_clock::time_point t;
    Eigen::Quaterniond q;

    if (use_pure_m1) {
      std::vector<tav_pose::Detection> dets;
      const auto st = m1_detector->pop_detections_for(img, dets, t, 100);
      if (st == auto_aim::PureM1Detector::PopStatus::Stopped) break;
      if (st == auto_aim::PureM1Detector::PopStatus::Timeout || img.empty()) {
        if (cv::waitKey(1) == 'q') break;
        continue;
      }
      q = gimbal.q(t);
      solver.set_R_gimbal2world(q);

      auto_aim::ArmorName prior_name = auto_aim::ArmorName::not_armor;
      std::vector<Eigen::Vector4d> prior_xyza;
      const bool has_prior = tracker.predict_armor_priors(t, prior_name, prior_xyza);
      armors = m1_detector->solve_poses(
        img, dets, solver.R_gimbal2world(),
        has_prior ? std::optional<auto_aim::ArmorName>(prior_name) : std::nullopt,
        has_prior ? &prior_xyza : nullptr);
      const auto diag = m1_detector->last_diag();
      if (diag.raw_dets > 0) m1_raw_frames++;
      if (diag.gate_passed > 0) m1_pass_frames++;
      if (diag.color_enemy > 0) m1_enemy_frames++;
      m1_swaps += diag.mirror_swaps;
      m1_rej += diag.phys_rejected;
      for (int c = 0; c < 3; ++c) m1_cls_sum[c] += diag.cls_counts[c];
      if (diag.mean_dist_m > 0.0) {
        m1_dist_sum += diag.mean_dist_m;
        m1_dist_cnt++;
      }
    } else {
      const int st = yolo_detector->debug_pop_for(100, img, armors, t);
      if (st < 0) break;
      if (st == 0 || img.empty()) {
        if (cv::waitKey(1) == 'q') break;
        continue;
      }
      q = gimbal.q(t);
      solver.set_R_gimbal2world(q);
    }

    auto targets = tracker.track(armors, t);
    if (tracker.state() == "tracking") trk_ok_frames++;
    if (!targets.empty())
      target_queue.push(targets.front());
    else
      target_queue.push(std::nullopt);

    const auto t_now = std::chrono::steady_clock::now();
    fps_frames++;
    age_sum_ms += tools::delta_time(t_now, t) * 1000.0;
    const double fps_elapsed = tools::delta_time(t_now, fps_window_start);
    if (fps_elapsed >= 1.0) {
      current_fps = fps_frames / fps_elapsed;
      if (use_pure_m1) {
        const double avg_d = (m1_dist_cnt > 0) ? (m1_dist_sum / m1_dist_cnt) : 0.0;
        const auto gs_log = gimbal.state();
        tools::logger()->info(
          "[FPS] {:.1f} fps | age: {:.1f} ms | state: {} (trk={}/{}) | v0={:.1f} | det: pure_m1 "
          "(raw={}, m1={}, col={}, c1/3/s={}/{}/{}, swap={}, rej={}, d={:.2f}m)",
          current_fps, age_sum_ms / fps_frames, tracker.state(), trk_ok_frames, fps_frames,
          gs_log.bullet_speed, m1_raw_frames, m1_pass_frames, m1_enemy_frames, m1_cls_sum[0],
          m1_cls_sum[1], m1_cls_sum[2], m1_swaps, m1_rej, avg_d);
      } else {
        tools::logger()->info(
          "[FPS] {:.1f} fps | age: {:.1f} ms | state: {} | det: yolo", current_fps,
          age_sum_ms / fps_frames, tracker.state());
      }
      fps_window_start = t_now;
      fps_frames = 0;
      m1_raw_frames = 0;
      m1_pass_frames = 0;
      m1_enemy_frames = 0;
      m1_swaps = 0;
      m1_rej = 0;
      m1_cls_sum[0] = m1_cls_sum[1] = m1_cls_sum[2] = 0;
      m1_dist_sum = 0.0;
      m1_dist_cnt = 0;
      trk_ok_frames = 0;
      age_sum_ms = 0.0;
    }

    // 绘制当前帧检出的装甲板（青色框 + 类别与3D测距）便于核对 Pure-M1 对齐度与分类稳定性
    for (const auto & a : armors) {
      if (a.points.size() == 4) tools::draw_points(img, a.points, {255, 255, 0});
      if (a.has_direct_pose) {
        tools::draw_text(
          img, fmt::format("{} {:.2f}m", auto_aim::ARMOR_NAMES[a.name], a.xyz_in_camera.norm()),
          {static_cast<int>(a.box.x), std::max(25, static_cast<int>(a.box.y) - 8)}, {255, 255, 0});
      }
    }

    if (!targets.empty()) {
      auto target = targets.front();

      // 每 1.0s 记录一次 EKF 核心几何/状态，便于排查切板跳变
      static auto last_ekf_log = std::chrono::steady_clock::now();
      const auto now_ekf = std::chrono::steady_clock::now();
      if (tools::delta_time(now_ekf, last_ekf_log) >= 1.0) {
        const auto & ex = target.ekf_x();
        const auto & ed = target.ekf().data;
        const double mw = ed.count("imm_best_w") ? ed.at("imm_best_w") : 1.0;
        const double rlk = ed.count("r_locked") ? ed.at("r_locked") : 0.0;
        const double nis = ed.count("nis") ? ed.at("nis") : 0.0;
        const double gg = ed.count("geom_gamma") ? ed.at("geom_gamma") : 0.0;
        const double meas_z = armors.empty() ? 0.0 : armors.front().xyz_in_world[2];
        const double meas_d = armors.empty() ? 0.0 : armors.front().ypd_in_world[2];
        tools::logger()->info(
          "[EKF] id={} n_det={} | z={:+.3f} vz={:+.3f} meas_z={:+.3f} | r={:.3f} r2={:.3f} h={:+.3f} | w={:+.2f} | mw={:.2f} lock={} gg={:.2f} nis={:.1f} d={:.2f}",
          target.last_id, armors.size(), ex[4], ex[5], meas_z, ex[8], ex[8] + ex[9], ex[10], ex[7],
          mw, static_cast<int>(rlk), gg, nis, meas_d);
        last_ekf_log = now_ekf;
      }

      // 当前帧target更新后（绿色框 + 标注每块装甲板 id=0..3，当前匹配主槽位标亮黄色带 *）
      std::vector<Eigen::Vector4d> armor_xyza_list = target.armor_xyza_list();
      for (size_t id = 0; id < armor_xyza_list.size(); ++id) {
        const auto & xyza = armor_xyza_list[id];
        auto image_points =
          solver.reproject_armor(xyza.head(3), xyza[3], target.armor_type, target.name);
        tools::draw_points(img, image_points, {0, 255, 0});
        if (!image_points.empty()) {
          cv::Point2f center(0.f, 0.f);
          for (const auto & pt : image_points) center += pt;
          center *= (1.0f / static_cast<float>(image_points.size()));
          if (center.x >= 0 && center.x < img.cols && center.y >= 0 && center.y < img.rows) {
            const bool is_cur = (static_cast<int>(id) == target.last_id);
            tools::draw_text(
              img, is_cur ? fmt::format("id:{}*", id) : fmt::format("id:{}", id),
              {static_cast<int>(center.x) - 24, static_cast<int>(center.y) + 10},
              is_cur ? cv::Scalar{0, 255, 255} : cv::Scalar{0, 255, 0}, 1.1, 3);
          }
        }
      }

      Eigen::Vector4d aim_xyza = planner.get_debug_xyza();
      auto image_points =
        solver.reproject_armor(aim_xyza.head(3), aim_xyza[3], target.armor_type, target.name);
      tools::draw_points(img, image_points, {0, 0, 255});
    }

    tools::draw_text(
      img,
      fmt::format(
        "FPS: {:.1f}  state: {}  [{}]", current_fps, tracker.state(),
        use_pure_m1 ? "Pure-M1" : "YOLO"),
      {20, 40}, {0, 255, 255});

    if (!targets.empty()) {
      const auto & ex = targets.front().ekf_x();
      const double w_rad = ex[7];
      const double w_rpm = w_rad * (60.0 / (2.0 * M_PI));
      const bool center_on = is_center_aim.load(std::memory_order_relaxed);
      tools::draw_text(
        img,
        fmt::format(
          "w: {:+.2f} rad/s ({:+.1f} rpm)  r: {:.3f}m{}", w_rad, w_rpm, ex[8],
          center_on ? "  [CENTER]" : ""),
        {20, 80}, center_on ? cv::Scalar{0, 165, 255} : cv::Scalar{0, 255, 0});
    } else {
      tools::draw_text(img, "w: -- rad/s", {20, 80}, {180, 180, 180});
    }

    cv::resize(img, img, {}, 0.5, 0.5);  // 显示时缩小图片尺寸
    cv::imshow("reprojection", img);
    auto key = cv::waitKey(1);
    if (key == 'q') break;
  }

  quit = true;
  camera.stop();
  if (m1_detector) m1_detector->stop();
  if (yolo_detector) yolo_detector->stop();
  if (detect_thread.joinable()) detect_thread.join();
  if (plan_thread.joinable()) plan_thread.join();
  gimbal.send(false, false, 0, 0, 0, 0, 0, 0);

  return 0;
}