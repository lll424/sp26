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
#include "io/dm_imu/dm_imu.hpp"
#include "io/gimbal/gimbal.hpp"
#include "tasks/auto_aim/aimer.hpp"
#include "tasks/auto_aim/multithread/commandgener.hpp"
#include "tasks/auto_aim/multithread/mt_detector.hpp"
#include "tasks/auto_aim/planner/planner.hpp"
#include "tasks/auto_aim/pure_m1_detector.hpp"
#include "tasks/auto_aim/shooter.hpp"
#include "tasks/auto_aim/solver.hpp"
#include "tasks/auto_aim/tracker.hpp"
#include "tasks/auto_buff/buff_aimer.hpp"
#include "tasks/auto_buff/buff_detector.hpp"
#include "tasks/auto_buff/buff_solver.hpp"
#include "tasks/auto_buff/buff_target.hpp"
#include "tasks/auto_buff/buff_type.hpp"
#include "tools/exiter.hpp"
#include "tools/img_tools.hpp"
#include "tools/logger.hpp"
#include "tools/math_tools.hpp"
#include "tools/plotter.hpp"
#include "tools/recorder.hpp"

const std::string keys =
  "{help h usage ? | | 输出命令行参数说明}"
  "{@config-path   | | yaml配置文件路径 }";

using namespace std::chrono_literals;

int main(int argc, char * argv[])
{
  cv::CommandLineParser cli(argc, argv, keys);
  auto config_path = cli.get<std::string>("@config-path");
  if (cli.has("help") || !cli.has("@config-path")) {
    cli.printMessage();
    return 0;
  }

  tools::Exiter exiter;
  tools::Plotter plotter;
  tools::Recorder recorder;

  io::Gimbal gimbal(config_path);
  io::Camera camera(config_path);

  auto yaml = YAML::LoadFile(config_path);
  const std::string detector_type =
    yaml["detector_type"] ? yaml["detector_type"].as<std::string>() : "yolo";
  const bool use_pure_m1 = (detector_type == "pure_m1");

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

  auto_buff::Buff_Detector buff_detector(config_path);
  auto_buff::Solver buff_solver(config_path);
  auto_buff::SmallTarget buff_small_target;
  auto_buff::BigTarget buff_big_target;
  auto_buff::Aimer buff_aimer(config_path);

  cv::Mat img;
  Eigen::Quaterniond q;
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
    constexpr auto kPeriod = 10ms;  // 100 Hz 确定性发包节拍
    auto next_tick = std::chrono::steady_clock::now();

    bool was_firing = false;
    int err_y_bad_ticks = 0;
    double filt_lag_comp_y = 0.0;
    double filt_lag_comp_p = 0.0;

    while (!quit) {
      if (!target_queue.empty() && gimbal.mode() == io::GimbalMode::AUTO_AIM) {
        auto target = target_queue.front();
        if (target.has_value() &&
            tools::delta_time(std::chrono::steady_clock::now(), target->last_time()) > 0.25) {
          target = std::nullopt;
        }
        auto gs = gimbal.state();
        auto plan = planner.plan(target, gs.bullet_speed);

        // 真机闭环开火门控（按实测 32ms*vel+0.50° 云台滞后模型 + 进门轨迹检查 + 20ms err_y 防频闪）
        bool safe_fire = false;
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
          const double raw_lag_comp_p =
            std::clamp(plan.pitch_vel * kGimbalFollowLag, -0.045, 0.045);
          filt_lag_comp_y += 0.28 * (raw_lag_comp_y - filt_lag_comp_y);
          filt_lag_comp_p += 0.28 * (raw_lag_comp_p - filt_lag_comp_p);
          const double expected_yaw = tools::limit_rad(plan.yaw - filt_lag_comp_y);
          const double expected_pitch = plan.pitch - filt_lag_comp_p;
          const double err_y = std::abs(tools::limit_rad(gs.yaw - expected_yaw));
          const double err_p = std::abs(gs.pitch - expected_pitch);
          const double traj_err_y = static_cast<double>(plan.fire_traj_err_yaw);

          if (!was_firing) {
            safe_fire = plan.fire && (traj_err_y < yaw_tol_on) && (err_y < yaw_tol_on) &&
                        (err_p < pitch_tol_on);
            err_y_bad_ticks = 0;
          } else {
            const bool err_y_hard_bad = (err_y >= 2.2 * yaw_tol_on);
            err_y_bad_ticks =
              (err_y < 1.35 * yaw_tol_on) ? 0 : std::min(err_y_bad_ticks + 1, 99);
            const bool err_y_ok = plan.center_aim ? (err_y < 1.35 * yaw_tol_on)
                                                  : (!err_y_hard_bad && err_y_bad_ticks <= 4);
            safe_fire = plan.fire && (traj_err_y < 1.35 * yaw_tol_on) && err_y_ok &&
                        (err_p < 1.35 * pitch_tol_on);
          }
        } else {
          err_y_bad_ticks = 99;
          filt_lag_comp_y = 0.0;
          filt_lag_comp_p = 0.0;
        }
        was_firing = safe_fire;

        {
          std::lock_guard<std::mutex> lk(send_mtx);
          if (gimbal.mode() == io::GimbalMode::AUTO_AIM) {
            gimbal.send(
              plan.control, safe_fire, plan.yaw, plan.yaw_vel, plan.yaw_acc, plan.pitch,
              plan.pitch_vel, plan.pitch_acc);
          }
        }

        next_tick += kPeriod;
        auto now = std::chrono::steady_clock::now();
        if (now > next_tick + 20ms) next_tick = now;
        std::this_thread::sleep_until(next_tick);
      } else {
        was_firing = false;
        err_y_bad_ticks = 99;
        filt_lag_comp_y = 0.0;
        filt_lag_comp_p = 0.0;
        std::this_thread::sleep_for(10ms);
        next_tick = std::chrono::steady_clock::now();
      }
    }
  });

  auto fps_window_start = std::chrono::steady_clock::now();
  int fps_frames = 0;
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
        recorder.record(det_img.clone(), q_aim, det_t);
        solver.set_R_gimbal2world(q_aim);

        auto_aim::ArmorName prior_name = auto_aim::ArmorName::not_armor;
        std::vector<Eigen::Vector4d> prior_xyza;
        const bool has_prior = tracker.predict_armor_priors(det_t, prior_name, prior_xyza);
        armors = m1_detector->solve_poses(
          det_img, dets, solver.R_gimbal2world(),
          has_prior ? std::optional<auto_aim::ArmorName>(prior_name) : std::nullopt,
          has_prior ? &prior_xyza : nullptr);
      } else {
        const int st = yolo_detector->debug_pop_for(50, det_img, armors, det_t);
        if (st < 0) break;
        if (st == 0 || det_img.empty()) continue;
        if (tools::delta_time(std::chrono::steady_clock::now(), det_t) > 0.25) continue;
        q_aim = gimbal.q(det_t);
        recorder.record(det_img.clone(), q_aim, det_t);
        solver.set_R_gimbal2world(q_aim);
      }

      auto targets = tracker.track(armors, det_t);
      if (!targets.empty())
        target_queue.push(targets.front());
      else
        target_queue.push(std::nullopt);

      const auto t_now = std::chrono::steady_clock::now();
      fps_frames++;
      age_sum_ms += tools::delta_time(t_now, det_t) * 1000.0;
      const double fps_elapsed = tools::delta_time(t_now, fps_window_start);
      if (fps_elapsed >= 1.0) {
        tools::logger()->info(
          "[FPS] {:.1f} fps | age: {:.1f} ms | state: {} | det: {}", fps_frames / fps_elapsed,
          age_sum_ms / fps_frames, tracker.state(), use_pure_m1 ? "pure_m1" : "yolo");
        fps_window_start = t_now;
        fps_frames = 0;
        age_sum_ms = 0.0;
      }
    }

    /// 打符
    else if (mode.load() == io::GimbalMode::SMALL_BUFF || mode.load() == io::GimbalMode::BIG_BUFF) {
      camera.read(img, t);
      if (img.empty()) continue;
      auto q_buff = gimbal.q(t);
      auto gs = gimbal.state();
      recorder.record(img.clone(), q_buff, t);
      buff_solver.set_R_gimbal2world(q_buff);

      auto power_runes = buff_detector.detect(img);

      buff_solver.solve(power_runes);

      auto_aim::Plan buff_plan{false};
      if (mode.load() == io::GimbalMode::SMALL_BUFF) {
        buff_small_target.get_target(power_runes, t);
        auto target_copy = buff_small_target;
        buff_plan = buff_aimer.mpc_aim(target_copy, t, gs, true);
      } else if (mode.load() == io::GimbalMode::BIG_BUFF) {
        buff_big_target.get_target(power_runes, t);
        auto target_copy = buff_big_target;
        buff_plan = buff_aimer.mpc_aim(target_copy, t, gs, true);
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
      std::this_thread::sleep_for(5ms);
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