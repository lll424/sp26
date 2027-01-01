#include <fmt/chrono.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <memory>
#include <mutex>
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
#include "tasks/auto_buff/buff_aimer.hpp"
#include "tasks/auto_buff/buff_detector.hpp"
#include "tasks/auto_buff/buff_solver.hpp"
#include "tasks/auto_buff/buff_target.hpp"
#include "tasks/auto_buff/buff_type.hpp"
#include "tools/exiter.hpp"
#include "tools/logger.hpp"
#include "tools/math_tools.hpp"
#include "tools/recorder.hpp"

const std::string keys =
  "{help h usage ? |                           | 输出命令行参数说明}"
  "{@config-path   | configs/infantry_mpc.yaml | 位置参数，yaml配置文件路径 }";

using namespace std::chrono_literals;

int main(int argc, char * argv[])
{
  cv::CommandLineParser cli(argc, argv, keys);
  auto config_path = cli.get<std::string>(0);
  if (cli.has("help") || config_path.empty()) {
    cli.printMessage();
    return 0;
  }

  tools::Exiter exiter;

  auto yaml = YAML::LoadFile(config_path);
  const bool enable_recorder =
    yaml["enable_recorder"] ? yaml["enable_recorder"].as<bool>() : false;
  const bool enable_buff = yaml["enable_buff"] ? yaml["enable_buff"].as<bool>() : true;
  const std::string detector_type =
    yaml["detector_type"] ? yaml["detector_type"].as<std::string>() : "yolo";
  const bool use_pure_m1 = (detector_type == "pure_m1");
  const double yaw_vel_ff_scale =
    yaml["yaw_vel_ff_scale"] ? yaml["yaw_vel_ff_scale"].as<double>() : 1.0;
  const double yaw_acc_ff_gain =
    yaml["yaw_acc_ff_gain"] ? yaml["yaw_acc_ff_gain"].as<double>() : 0.0;
  const double yaw_ff_max_vel =
    yaml["yaw_ff_max_vel"] ? yaml["yaw_ff_max_vel"].as<double>() : 5.5;
  const double kGimbalFollowLag =
    yaml["gimbal_follow_lag_s"] ? yaml["gimbal_follow_lag_s"].as<double>() : 0.032;

  std::unique_ptr<tools::Recorder> recorder;
  if (enable_recorder) {
    recorder = std::make_unique<tools::Recorder>();
    tools::logger()->info("[SYS] Combat video recorder ENABLED.");
  }

  io::Gimbal gimbal(config_path);
  io::Camera camera(config_path);

  tools::logger()->info(
    "[SYS] standard_mpc started | det={} | buff={} | recorder={}",
    use_pure_m1 ? "pure_m1" : "yolo", enable_buff ? "ON" : "OFF",
    enable_recorder ? "ON" : "OFF");
  tools::logger()->info(
    "[FF] yaw_vel_ff_scale={:.2f} | yaw_acc_ff_gain={:.3f}s | max_vel={:.2f}rad/s | follow_lag={:.1f}ms",
    yaw_vel_ff_scale, yaw_acc_ff_gain, yaw_ff_max_vel, kGimbalFollowLag * 1000.0);

  std::unique_ptr<auto_aim::multithread::MultiThreadDetector> yolo_detector;
  std::unique_ptr<auto_aim::PureM1Detector> m1_detector;
  if (use_pure_m1) {
    m1_detector = std::make_unique<auto_aim::PureM1Detector>(config_path);
  } else {
    yolo_detector = std::make_unique<auto_aim::multithread::MultiThreadDetector>(config_path);
  }

  auto_aim::Solver solver(config_path);
  if (use_pure_m1) solver.set_undistorted_input(m1_detector->use_undistort());
  auto_aim::Tracker tracker(config_path, solver);
  auto_aim::Planner planner(config_path);

  tools::ThreadSafeQueue<std::optional<auto_aim::Target>, true> target_queue(1);
  target_queue.push(std::nullopt);
  std::mutex send_mtx;

  std::unique_ptr<auto_buff::Buff_Detector> buff_detector;
  std::unique_ptr<auto_buff::Solver> buff_solver;
  std::unique_ptr<auto_buff::SmallTarget> buff_small_target;
  std::unique_ptr<auto_buff::BigTarget> buff_big_target;
  std::unique_ptr<auto_buff::Aimer> buff_aimer;
  if (enable_buff) {
    buff_detector = std::make_unique<auto_buff::Buff_Detector>(config_path);
    buff_solver = std::make_unique<auto_buff::Solver>(config_path);
    buff_small_target = std::make_unique<auto_buff::SmallTarget>();
    buff_big_target = std::make_unique<auto_buff::BigTarget>();
    buff_aimer = std::make_unique<auto_buff::Aimer>(config_path);
  }

  cv::Mat img;
  std::chrono::steady_clock::time_point t;
  std::atomic<bool> quit = false;
  std::atomic<io::GimbalMode> mode{io::GimbalMode::IDLE};
  auto last_mode{io::GimbalMode::IDLE};

  auto detect_thread = std::thread([&]() {
    cv::Mat cap_img;
    std::chrono::steady_clock::time_point cap_t;
    while (!quit && !exiter.exit()) {
      if (gimbal.mode() == io::GimbalMode::AUTO_AIM) {
        const bool ready =
          use_pure_m1 ? m1_detector->wait_for_slot() : yolo_detector->wait_for_slot();
        if (!ready) break;
        if (gimbal.mode() != io::GimbalMode::AUTO_AIM) continue;
        camera.read(cap_img, cap_t);
        if (quit || exiter.exit() || cap_img.empty()) break;
        if (gimbal.mode() != io::GimbalMode::AUTO_AIM) continue;
        if (use_pure_m1) {
          m1_detector->push(std::move(cap_img), cap_t);
        } else {
          yolo_detector->push(std::move(cap_img), cap_t);
        }
      } else {
        std::this_thread::sleep_for(5ms);
      }
    }
    if (m1_detector) m1_detector->stop();
    if (yolo_detector) yolo_detector->stop();
  });

  auto plan_thread = std::thread([&]() {
    constexpr int kPeriodMs = 10;
    constexpr double kPeriodSec = kPeriodMs * 0.001;
    constexpr auto kPeriod = std::chrono::milliseconds(kPeriodMs);  // 100 Hz 确定性发包节拍
    auto next_tick = std::chrono::steady_clock::now();

    bool was_firing = false;
    bool was_pfire = false;
    int err_y_bad_ticks = 0;
    double filt_lag_comp_y = 0.0;
    double filt_lag_comp_p = 0.0;
    double filt_gs_yaw_vel = 0.0;
    double filt_yaw_acc = 0.0;
    double yaw_bias_est = 0.0;
    double prev_bias_w_sign = 0.0;

    // 1 Hz 火控诊断统计（工控机无屏幕实战可直接看 logs/ 排查状态）
    auto fire_win_t0 = std::chrono::steady_clock::now();
    int win_ticks = 0;
    int win_ctrl = 0;
    int win_pfire = 0;
    int win_pbursts = 0;
    int win_sfire = 0;
    int win_bursts = 0;
    int win_blk_y = 0;
    int win_blk_p = 0;
    int win_blk_t = 0;
    int win_blk_v = 0;
    double win_err_y_sum = 0.0;
    double win_err_y_signed_sum = 0.0;
    double win_w_sum = 0.0;
    int win_center = 0;
    int win_skip = 0;

    long long tot_ctrl_ticks = 0;
    long long tot_pfire_ticks = 0;
    long long tot_sfire_ticks = 0;
    long long tot_bursts = 0;

    while (!quit) {
      if (!target_queue.empty() && gimbal.mode() == io::GimbalMode::AUTO_AIM) {
        auto target = target_queue.front();
        if (target.has_value() &&
            tools::delta_time(std::chrono::steady_clock::now(), target->last_time()) > 0.25) {
          target = std::nullopt;
        }
        auto gs = gimbal.state();
        if (std::isfinite(gs.yaw_vel)) {
          filt_gs_yaw_vel += 0.65 * (static_cast<double>(gs.yaw_vel) - filt_gs_yaw_vel);
        }
        auto plan = planner.plan(target, gs.bullet_speed);

        // 真机闭环开火门控（位置 + 提前枪兼容 + 真实云台角速度防 X 交错）+ 纯稳态偏置观测器
        bool safe_fire = false;
        double cur_err_y_deg = 0.0;
        double cur_err_y_signed_deg = 0.0;
        bool blk_y = false, blk_p = false, blk_t = false, blk_v = false;
        if (plan.control && target.has_value() && target->is_converged()) {
          const auto & x = target->ekf_x();
          const double dist = std::max(std::hypot(x[0], x[2]), 0.5);
          const double face_dist = std::max(dist - std::clamp(x[8], 0.15, 0.45), 0.45);
          const double half_w = (target->armor_type == auto_aim::ArmorType::big) ? 0.115 : 0.0675;
          const double max_yaw_tol = (target->armor_type == auto_aim::ArmorType::big) ? 0.140 : 0.110;
          const double yaw_tol_on =
            std::clamp(std::atan2(0.85 * half_w, face_dist), 0.019, max_yaw_tol);
          const double pitch_tol_on = std::clamp(std::atan2(1.25 * 0.028, face_dist), 0.020, 0.075);
          constexpr double kGimbalStaticLagRad = 0.20 / 57.2957795;
          const double raw_lag_comp_y = std::clamp(
            plan.yaw_vel * kGimbalFollowLag + kGimbalStaticLagRad * std::tanh(plan.yaw_vel / 0.25),
            -0.095, 0.095);
          const double raw_lag_comp_p =
            std::clamp(plan.pitch_vel * kGimbalFollowLag, -0.045, 0.045);
          filt_lag_comp_y += 0.28 * (raw_lag_comp_y - filt_lag_comp_y);
          filt_lag_comp_p += 0.28 * (raw_lag_comp_p - filt_lag_comp_p);
          const double expected_yaw = tools::limit_rad(plan.yaw - filt_lag_comp_y);
          const double expected_pitch = plan.pitch - filt_lag_comp_p;
          const double err_y_signed = tools::limit_rad(gs.yaw - expected_yaw);
          const double err_y = std::abs(err_y_signed);
          const double err_p = std::abs(gs.pitch - expected_pitch);
          const double traj_err_y = static_cast<double>(plan.fire_traj_err_yaw);
          cur_err_y_deg = err_y * 57.2957795;
          cur_err_y_signed_deg = err_y_signed * 57.2957795;

          const bool need_vel_gate =
            (!plan.center_aim) && (!plan.in_pre_fire) && (std::abs(plan.yaw_vel) > 0.15);
          const bool vel_ok_on = !need_vel_gate || (filt_gs_yaw_vel * plan.yaw_vel > -0.25);

          if (!was_firing) {
            safe_fire = plan.fire && vel_ok_on && (traj_err_y < yaw_tol_on) &&
                        (err_y < yaw_tol_on) && (err_p < pitch_tol_on);
            err_y_bad_ticks = 0;
            if (plan.fire && !safe_fire) {
              blk_y = (err_y >= yaw_tol_on);
              blk_p = (err_p >= pitch_tol_on);
              blk_t = (traj_err_y >= yaw_tol_on);
              blk_v = !vel_ok_on;
            }
          } else {
            const bool err_y_hard_bad = (err_y >= 2.4 * yaw_tol_on);
            err_y_bad_ticks =
              (err_y < 1.50 * yaw_tol_on) ? 0 : std::min(err_y_bad_ticks + 1, 99);
            const bool err_y_ok = plan.center_aim ? (err_y < 1.50 * yaw_tol_on)
                                                  : (!err_y_hard_bad && err_y_bad_ticks <= 4);
            safe_fire = plan.fire && (traj_err_y < 1.50 * yaw_tol_on) && err_y_ok &&
                        (err_p < 1.35 * pitch_tol_on);
            if (plan.fire && !safe_fire) {
              blk_y = !err_y_ok;
              blk_p = (err_p >= 1.35 * pitch_tol_on);
              blk_t = (traj_err_y >= 1.50 * yaw_tol_on);
            }
          }

          const double cur_w = x[7];
          const double cur_w_sign = (std::abs(cur_w) >= 1.0) ? ((cur_w > 0.0) ? 1.0 : -1.0) : 0.0;
          if (cur_w_sign == 0.0 || plan.center_aim) {
            yaw_bias_est *= 0.94;
            if (std::abs(yaw_bias_est) < 1e-4) yaw_bias_est = 0.0;
            prev_bias_w_sign = 0.0;
          } else {
            if (prev_bias_w_sign != 0.0 && cur_w_sign != prev_bias_w_sign) {
              yaw_bias_est = 0.0;
            }
            prev_bias_w_sign = cur_w_sign;
            constexpr double kBiasGainFast = 0.028;
            constexpr double kBiasGainSlow = 0.015;
            constexpr double kBiasFastThresh = 0.60 / 57.2957795;
            constexpr double kBiasStepMax = 1.5 / 57.2957795;
            constexpr double kBiasMax = 3.0 / 57.2957795;
            constexpr double kBiasUpdateErrMax = 3.2 / 57.2957795;
            if (plan.fire && !plan.in_pre_fire && vel_ok_on && err_y < kBiasUpdateErrMax) {
              const double gain = (err_y > kBiasFastThresh) ? kBiasGainFast : kBiasGainSlow;
              const double e_clamped = std::clamp(err_y_signed, -kBiasStepMax, kBiasStepMax);
              yaw_bias_est = std::clamp(yaw_bias_est + gain * e_clamped, -kBiasMax, kBiasMax);
            }
          }
        } else {
          err_y_bad_ticks = 99;
          filt_lag_comp_y = 0.0;
          filt_lag_comp_p = 0.0;
          filt_yaw_acc = 0.0;
          yaw_bias_est = 0.0;
          prev_bias_w_sign = 0.0;
        }

        if (plan.fire && !was_pfire) win_pbursts++;
        was_pfire = plan.fire;
        if (safe_fire && !was_firing) {
          win_bursts++;
          tot_bursts++;
        }
        was_firing = safe_fire;

        win_ticks++;
        if (plan.control) {
          win_ctrl++;
          tot_ctrl_ticks++;
          win_err_y_sum += cur_err_y_deg;
          win_err_y_signed_sum += cur_err_y_signed_deg;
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
        if (plan.skip_plate) win_skip++;
        if (blk_y) win_blk_y++;
        if (blk_p) win_blk_p++;
        if (blk_t) win_blk_t++;
        if (blk_v) win_blk_v++;

        const auto now_fire = std::chrono::steady_clock::now();
        if (tools::delta_time(now_fire, fire_win_t0) >= 1.0) {
          const double avg_ey = (win_ctrl > 0) ? (win_err_y_sum / win_ctrl) : 0.0;
          const double avg_ey_s = (win_ctrl > 0) ? (win_err_y_signed_sum / win_ctrl) : 0.0;
          const double avg_w = (win_ctrl > 0) ? (win_w_sum / win_ctrl) : 0.0;
          const int fire_ms = win_sfire * kPeriodMs;
          const int avg_burst_ms = (win_bursts > 0) ? (fire_ms / win_bursts) : 0;
          const char * mode_str =
            (win_center > win_ticks / 2) ? "CENTER" : ((win_skip > win_ticks / 2) ? "SKIP" : "TRACK");
          tools::logger()->info(
            "[FIRE] mode={} | w={:+.2f} | ctrl={}/{} | pfire={}/{}b | send_fire={} ({}ms, bursts={}, avg={}ms) | blk(y/p/t/v)={}/{}/{}/{} | |err_y|={:.2f}deg (s={:+.2f}, b={:+.2f})",
            mode_str, avg_w, win_ctrl, win_ticks, win_pfire, win_pbursts, win_sfire, fire_ms,
            win_bursts, avg_burst_ms, win_blk_y, win_blk_p, win_blk_t, win_blk_v, avg_ey, avg_ey_s,
            yaw_bias_est * 57.2957795);
          fire_win_t0 = now_fire;
          win_ticks = win_ctrl = win_pfire = win_pbursts = win_sfire = win_bursts = 0;
          win_blk_y = win_blk_p = win_blk_t = win_blk_v = win_center = win_skip = 0;
          win_err_y_sum = win_err_y_signed_sum = win_w_sum = 0.0;
        }

        double send_yaw_vel = static_cast<double>(plan.yaw_vel);
        double hold_phase_comp = 0.0;
        if (plan.control && target.has_value() && target->is_converged() && !plan.center_aim) {
          const double cur_w = target->ekf_x()[7];
          const double acc_scale = std::clamp((std::abs(cur_w) - 0.8) / 1.0, 0.0, 1.0);
          filt_yaw_acc += 0.55 * (static_cast<double>(plan.yaw_acc) - filt_yaw_acc);
          const double raw_ff_vel =
            yaw_vel_ff_scale * static_cast<double>(plan.yaw_vel) +
            (yaw_acc_ff_gain * acc_scale) * filt_yaw_acc;
          send_yaw_vel = std::clamp(raw_ff_vel, -yaw_ff_max_vel, yaw_ff_max_vel);
          hold_phase_comp = 0.004 * (send_yaw_vel - static_cast<double>(plan.yaw_vel));
        } else {
          filt_yaw_acc = 0.0;
        }

        {
          std::lock_guard<std::mutex> lk(send_mtx);
          if (gimbal.mode() == io::GimbalMode::AUTO_AIM) {
            const float send_yaw = static_cast<float>(
              tools::limit_rad(static_cast<double>(plan.yaw) - yaw_bias_est - hold_phase_comp));
            gimbal.send(
              plan.control, safe_fire, send_yaw, static_cast<float>(send_yaw_vel), plan.yaw_acc,
              plan.pitch, plan.pitch_vel, plan.pitch_acc);
          }
        }

        next_tick += kPeriod;
        auto now = std::chrono::steady_clock::now();
        if (now > next_tick + 2 * kPeriod) next_tick = now;
        std::this_thread::sleep_until(next_tick);
      } else {
        was_firing = false;
        was_pfire = false;
        err_y_bad_ticks = 99;
        filt_lag_comp_y = 0.0;
        filt_lag_comp_p = 0.0;
        filt_gs_yaw_vel = 0.0;
        filt_yaw_acc = 0.0;
        yaw_bias_est = 0.0;
        prev_bias_w_sign = 0.0;
        fire_win_t0 = std::chrono::steady_clock::now();
        win_ticks = win_ctrl = win_pfire = win_pbursts = win_sfire = win_bursts = 0;
        win_blk_y = win_blk_p = win_blk_t = win_blk_v = win_center = win_skip = 0;
        win_err_y_sum = win_err_y_signed_sum = win_w_sum = 0.0;
        std::this_thread::sleep_for(kPeriod);
        next_tick = std::chrono::steady_clock::now();
      }
    }

    if (tot_ctrl_ticks > 0) {
      tools::logger()->info(
        "[FIRE TOTAL] ctrl={} ticks ({:.2f}s) | pfire={} ({:.1f}%) | send_fire={} ({:.2f}s, {:.1f}%) | bursts={} | avg_burst={}ms",
        tot_ctrl_ticks, tot_ctrl_ticks * kPeriodSec, tot_pfire_ticks,
        100.0 * tot_pfire_ticks / tot_ctrl_ticks, tot_sfire_ticks, tot_sfire_ticks * kPeriodSec,
        100.0 * tot_sfire_ticks / tot_ctrl_ticks, tot_bursts,
        tot_bursts > 0 ? (tot_sfire_ticks * kPeriodMs / tot_bursts) : 0);
    }
  });

  auto fps_window_start = std::chrono::steady_clock::now();
  int fps_frames = 0;
  int m1_raw_frames = 0;
  int m1_pass_frames = 0;
  int m1_enemy_frames = 0;
  double m1_dist_sum = 0.0;
  int m1_dist_cnt = 0;
  int trk_ok_frames = 0;
  double age_sum_ms = 0.0;

  while (!exiter.exit()) {
    mode = gimbal.mode();

    if (last_mode != mode) {
      tools::logger()->info("Switch to {}", gimbal.str(mode));
      target_queue.push(std::nullopt);
      if (mode.load() == io::GimbalMode::AUTO_AIM) {
        if (m1_detector) m1_detector->flush();
        if (yolo_detector) yolo_detector->flush();
      }
      last_mode = mode.load();
    }

    /// 自瞄（多线程异步推理）
    if (mode.load() == io::GimbalMode::AUTO_AIM) {
      cv::Mat det_img;
      std::list<auto_aim::Armor> armors;
      std::chrono::steady_clock::time_point det_t;
      Eigen::Quaterniond q_aim;

      if (use_pure_m1) {
        std::vector<tav_pose::Detection> dets;
        const auto st = m1_detector->pop_detections_for(det_img, dets, det_t, 50);
        if (st == auto_aim::PureM1Detector::PopStatus::Stopped) break;
        if (st == auto_aim::PureM1Detector::PopStatus::Timeout || det_img.empty()) continue;
        if (tools::delta_time(std::chrono::steady_clock::now(), det_t) > 0.25) continue;
        q_aim = gimbal.q(det_t);
        if (recorder) recorder->record(det_img.clone(), q_aim, det_t);
        solver.set_R_gimbal2world(q_aim);

        auto_aim::ArmorName prior_name = auto_aim::ArmorName::not_armor;
        std::vector<Eigen::Vector4d> prior_xyza;
        const bool has_prior = tracker.predict_armor_priors(det_t, prior_name, prior_xyza);
        armors = m1_detector->solve_poses(
          det_img, dets, solver.R_gimbal2world(),
          has_prior ? std::optional<auto_aim::ArmorName>(prior_name) : std::nullopt,
          has_prior ? &prior_xyza : nullptr);
        const auto diag = m1_detector->last_diag();
        if (diag.raw_dets > 0) m1_raw_frames++;
        if (diag.gate_passed > 0) m1_pass_frames++;
        if (diag.color_enemy > 0) m1_enemy_frames++;
        if (diag.mean_dist_m > 0.0) {
          m1_dist_sum += diag.mean_dist_m;
          m1_dist_cnt++;
        }
      } else {
        const int st = yolo_detector->debug_pop_for(50, det_img, armors, det_t);
        if (st < 0) break;
        if (st == 0 || det_img.empty()) continue;
        if (tools::delta_time(std::chrono::steady_clock::now(), det_t) > 0.25) continue;
        q_aim = gimbal.q(det_t);
        if (recorder) recorder->record(det_img.clone(), q_aim, det_t);
        solver.set_R_gimbal2world(q_aim);
      }

      auto targets = tracker.track(armors, det_t);
      if (tracker.state() == "tracking") trk_ok_frames++;
      if (!targets.empty())
        target_queue.push(targets.front());
      else
        target_queue.push(std::nullopt);

      const auto t_now = std::chrono::steady_clock::now();
      fps_frames++;
      age_sum_ms += tools::delta_time(t_now, det_t) * 1000.0;
      const double fps_elapsed = tools::delta_time(t_now, fps_window_start);
      if (fps_elapsed >= 1.0) {
        if (use_pure_m1) {
          const double avg_d = (m1_dist_cnt > 0) ? (m1_dist_sum / m1_dist_cnt) : 0.0;
          const auto gs_log = gimbal.state();
          tools::logger()->info(
            "[FPS] {:.1f} fps | age: {:.1f} ms | state: {} (trk={}/{}) | v0={:.1f} | det: pure_m1 (raw={}, m1={}, col={}, d={:.2f}m)",
            fps_frames / fps_elapsed, age_sum_ms / fps_frames, tracker.state(), trk_ok_frames,
            fps_frames, gs_log.bullet_speed, m1_raw_frames, m1_pass_frames, m1_enemy_frames, avg_d);
        } else {
          tools::logger()->info(
            "[FPS] {:.1f} fps | age: {:.1f} ms | state: {} | det: yolo", fps_frames / fps_elapsed,
            age_sum_ms / fps_frames, tracker.state());
        }
        fps_window_start = t_now;
        fps_frames = 0;
        m1_raw_frames = m1_pass_frames = m1_enemy_frames = m1_dist_cnt = trk_ok_frames = 0;
        m1_dist_sum = 0.0;
        age_sum_ms = 0.0;
      }
    }

    /// 打符
    else if (
      enable_buff &&
      (mode.load() == io::GimbalMode::SMALL_BUFF || mode.load() == io::GimbalMode::BIG_BUFF)) {
      camera.read(img, t);
      if (img.empty()) continue;
      auto q_buff = gimbal.q(t);
      auto gs = gimbal.state();
      if (recorder) recorder->record(img.clone(), q_buff, t);
      buff_solver->set_R_gimbal2world(q_buff);

      auto power_runes = buff_detector->detect(img);
      buff_solver->solve(power_runes);

      auto_aim::Plan buff_plan{false};
      if (mode.load() == io::GimbalMode::SMALL_BUFF) {
        buff_small_target->get_target(power_runes, t);
        auto target_copy = *buff_small_target;
        buff_plan = buff_aimer->mpc_aim(target_copy, t, gs, true);
      } else if (mode.load() == io::GimbalMode::BIG_BUFF) {
        buff_big_target->get_target(power_runes, t);
        auto target_copy = *buff_big_target;
        buff_plan = buff_aimer->mpc_aim(target_copy, t, gs, true);
      }
      {
        std::lock_guard<std::mutex> lk(send_mtx);
        gimbal.send(
          buff_plan.control, buff_plan.fire, buff_plan.yaw, buff_plan.yaw_vel, buff_plan.yaw_acc,
          buff_plan.pitch, buff_plan.pitch_vel, buff_plan.pitch_acc);
      }

    } else {
      {
        std::lock_guard<std::mutex> lk(send_mtx);
        gimbal.send(false, false, 0, 0, 0, 0, 0, 0);
      }
      std::this_thread::sleep_for(10ms);
    }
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
