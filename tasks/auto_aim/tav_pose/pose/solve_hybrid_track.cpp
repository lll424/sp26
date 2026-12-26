#include "pose_internal.hpp"

namespace tav_pose {
using namespace pose_detail;

PoseResult SparseEdgePoseSolver::solve_cold_start_hybrid(const cv::Mat& gray,
                                                         const cv::Rect2f& box,
                                                         const CharTemplate& tpl,
                                                         const CameraIntrinsics& K,
                                                         const RoiCornerPrior* corner_prior,
                                                         int margin,
                                                         bool sparse_1d_raw,
                                                         const PosePrior* pose_prior) {
    if (!corner_prior || corner_prior->empty()) {
        return solve_cold_start(gray, box, tpl, K, margin, pose_prior);
    }
    using Clock = std::chrono::steady_clock;
    auto ms_between = [](Clock::time_point a, Clock::time_point b) {
        return std::chrono::duration<double, std::milli>(b - a).count();
    };
    const auto t_start = Clock::now();
    PoseResult res;
    if (gray.empty() || tpl.points.empty() || K.fx <= 1.0 || K.fy <= 1.0) return res;

    const cv::Mat gray1 = ensure_gray_u8(gray);
    auto fallback = [&]() {
        PoseResult fb = solve_cold_start(gray1, box, tpl, K, margin, pose_prior);
        if (fb.valid) {
            fb.used_fallback = true;
            fb.timing = res.timing;
            fb.solve_ms = ms_between(t_start, Clock::now());
        }
        return fb;
    };

    cv::Matx33d R_prior = cv::Matx33d::eye();
    cv::Vec3d t_prior(0.0, 0.0, 0.0);
    const bool has_prior = validate_pose_prior_for_box(pose_prior, box, K, R_prior, t_prior);

    const double hw = 0.5 * tpl.width_mm;
    const double hh = 0.5 * tpl.height_mm;
    const std::vector<cv::Point3d> rect3 = {
        cv::Point3d(-hw, -hh, 0.0),
        cv::Point3d( hw, -hh, 0.0),
        cv::Point3d( hw,  hh, 0.0),
        cv::Point3d(-hw,  hh, 0.0),
    };

    std::array<cv::Point2d, 4> p4{};
    const bool has_corners = corner_prior->predict(gray1, box, tpl.cls_id, p4);
    const auto t_corner = Clock::now();
    res.timing.corner_ms = ms_between(t_start, t_corner);
    if (!has_corners && !has_prior) {
        return fallback();
    }

    std::vector<cv::Mat> rvecs, tvecs;
    int n_sol = 0;
    if (has_corners) {
        const std::vector<cv::Point2d> img4(p4.begin(), p4.end());
        const cv::Mat K_mat = (cv::Mat_<double>(3, 3) <<
            K.fx, 0.0, K.cx,
            0.0, K.fy, K.cy,
            0.0, 0.0, 1.0);
        n_sol = cv::solvePnPGeneric(
            rect3, img4, K_mat, cv::noArray(), rvecs, tvecs, false, cv::SOLVEPNP_IPPE);
    }
    const auto t_ippe = Clock::now();
    res.timing.ippe_ms = ms_between(t_corner, t_ippe);
    if ((n_sol <= 0 || rvecs.empty() || tvecs.empty()) && !has_prior) {
        return fallback();
    }

    const int W_im = gray1.cols;
    const int H_im = gray1.rows;
    const double bx0 = box.x;
    const double by0 = box.y;
    const double bx1 = box.x + box.width;
    const double by1 = box.y + box.height;
    const double bw = std::max(bx1 - bx0, 4.0);
    const double bh = std::max(by1 - by0, 4.0);
    const double box_cx = bx0 + 0.5 * bw;
    const double box_cy = by0 + 0.5 * bh;

    cv::Mat gs;
    EdgeImgSource edge_src;
    CameraIntrinsics Kc = K;
    std::array<cv::Point2d, 4> pts_ref = p4;

    if (sparse_1d_raw) {
        edge_src.raw_u8 = &gray1;
        edge_src.ix0 = std::clamp(static_cast<int>(std::floor(bx0)), 0, W_im - 1);
        edge_src.iy0 = std::clamp(static_cast<int>(std::floor(by0)), 0, H_im - 1);
        edge_src.ix1 = std::clamp(static_cast<int>(std::ceil(bx1)), edge_src.ix0 + 1, W_im);
        edge_src.iy1 = std::clamp(static_cast<int>(std::ceil(by1)), edge_src.iy0 + 1, H_im);
        const cv::Mat core = gray1(cv::Rect(edge_src.ix0, edge_src.iy0,
                                            edge_src.ix1 - edge_src.ix0,
                                            edge_src.iy1 - edge_src.iy0));
        if (core.total() >= 16) {
            double bg_med = 0.0, p95_in = 0.0;
            compute_hist_percentiles_u8(core, bg_med, p95_in);
            edge_src.mask_led = true;
            edge_src.bg_med = static_cast<float>(bg_med);
            edge_src.led_thr = static_cast<float>(std::max(p95_in * 1.5, 80.0));
        }
    } else {
        double min_px = bx0, max_px = bx1, min_py = by0, max_py = by1;
        if (has_corners) {
            for (const auto& pt : p4) {
                min_px = std::min(min_px, pt.x);
                max_px = std::max(max_px, pt.x);
                min_py = std::min(min_py, pt.y);
                max_py = std::max(max_py, pt.y);
            }
        }
        if (has_prior) {
            for (int k = 0; k < 4; ++k) {
                const double X = R_prior(0, 0) * rect3[k].x + R_prior(0, 1) * rect3[k].y + t_prior[0];
                const double Y = R_prior(1, 0) * rect3[k].x + R_prior(1, 1) * rect3[k].y + t_prior[1];
                const double Z = std::max(R_prior(2, 0) * rect3[k].x + R_prior(2, 1) * rect3[k].y + t_prior[2], 1e-6);
                const double px = K.fx * (X / Z) + K.cx;
                const double py = K.fy * (Y / Z) + K.cy;
                min_px = std::min(min_px, px);
                max_px = std::max(max_px, px);
                min_py = std::min(min_py, py);
                max_py = std::max(max_py, py);
            }
        }
        const int roi_pad = std::max(margin, 18);
        const int x0 = std::max(0, static_cast<int>(std::floor(min_px)) - roi_pad);
        const int y0 = std::max(0, static_cast<int>(std::floor(min_py)) - roi_pad);
        const int x1 = std::min(W_im, static_cast<int>(std::ceil(max_px)) + roi_pad + 1);
        const int y1 = std::min(H_im, static_cast<int>(std::ceil(max_py)) + roi_pad + 1);
        if (x1 <= x0 + 2 || y1 <= y0 + 2) return fallback();

        const int ix0 = std::clamp(static_cast<int>(std::floor(bx0)), x0, x1 - 1);
        const int iy0 = std::clamp(static_cast<int>(std::floor(by0)), y0, y1 - 1);
        const int ix1 = std::clamp(static_cast<int>(std::ceil(bx1)), ix0 + 1, x1);
        const int iy1 = std::clamp(static_cast<int>(std::ceil(by1)), iy0 + 1, y1);
        const cv::Mat core = gray1(cv::Rect(ix0, iy0, ix1 - ix0, iy1 - iy0));

        cv::Mat sub;
        if (core.total() >= 16) {
            double bg_med = 0.0, p95_in = 0.0;
            compute_hist_percentiles_u8(core, bg_med, p95_in);
            const double led_thr = std::max(p95_in * 1.5, 80.0);
            sub = build_led_masked_sub_f32(gray1, ix0, iy0, ix1, iy1, x0, y0, x1, y1, led_thr, bg_med);
        } else {
            gray1(cv::Rect(x0, y0, x1 - x0, y1 - y0)).convertTo(sub, CV_32F);
        }
        cv::GaussianBlur(sub, gs, cv::Size(0, 0), 1.0);
        edge_src = EdgeImgSource::from_blur(gs);
        Kc.cx -= x0;
        Kc.cy -= y0;
        for (int k = 0; k < 4; ++k) {
            pts_ref[k] = cv::Point2d(p4[k].x - x0, p4[k].y - y0);
        }
    }
    const auto t_prep = Clock::now();
    res.timing.roi_prep_ms = ms_between(t_ippe, t_prep);

    const int r0 = std::clamp(static_cast<int>(std::round(0.035 * bh)), 4, 16);
    const int eval_rad = std::clamp(static_cast<int>(std::round(0.012 * bh)), 4, 8);
    const int edge_steps = (bh < 58.0) ? 1 : 3;
    const double r_mm = 0.5 * std::hypot(tpl.width_mm, tpl.height_mm);
    SolverWorkspace ws;
    ws.reserve(tpl.points.size());

    // When temporal prior is active, soften noisy RoiCornerPrior corner weight (60 -> 25) so
    // frame-to-frame corner jitter cannot override 64-point edge alignment + temporal continuity.
    const double corner_rep_w = has_prior ? 25.0 : 60.0;
    auto score_candidate = [&](const cv::Matx33d& R, const cv::Vec3d& t,
                               double phot, double med, double frac) -> double {
        double c_rep = 0.0;
        if (has_corners) {
            for (int k = 0; k < 4; ++k) {
                const double X = R(0, 0) * rect3[k].x + R(0, 1) * rect3[k].y + t[0];
                const double Y = R(1, 0) * rect3[k].x + R(1, 1) * rect3[k].y + t[1];
                const double Z = std::max(R(2, 0) * rect3[k].x + R(2, 1) * rect3[k].y + t[2], 1e-6);
                const double px = Kc.fx * (X / Z) + Kc.cx;
                const double py = Kc.fy * (Y / Z) + Kc.cy;
                c_rep += std::hypot(px - pts_ref[k].x, py - pts_ref[k].y);
            }
            c_rep *= 0.25;
        }
        double sc = phot * (frac * frac)
                  - 2.0 * std::max(med - 0.5, 0.0)
                  - corner_rep_w * (c_rep / std::max(bh, 20.0));
        if (has_prior) {
            sc -= prior_continuity_penalty(R, t, R_prior, t_prior, *pose_prior);
        }
        return sc;
    };

    std::vector<RefinedCand> refined;
    refined.reserve(3);
    const int n_try = std::min(n_sol, 2);
    for (int si = 0; si < n_try; ++si) {
        cv::Mat rm = rvecs[si].isContinuous() ? rvecs[si] : rvecs[si].clone();
        cv::Mat tm = tvecs[si].isContinuous() ? tvecs[si] : tvecs[si].clone();
        if (rm.depth() != CV_64F) rm.convertTo(rm, CV_64F);
        if (tm.depth() != CV_64F) tm.convertTo(tm, CV_64F);
        if (rm.total() < 3 || tm.total() < 3) continue;

        const double* rp = rm.ptr<double>();
        const double* tp = tm.ptr<double>();
        cv::Matx33d R = exp_so3(rp[0], rp[1], rp[2]);
        cv::Vec3d t(tp[0], tp[1], tp[2]);
        if (!is_finite_pose(R, t)) continue;

        double med = 0.0, frac = 0.0, phot = 0.0;
        refine_edges_lie_adaptive(edge_src, R, t, tpl, Kc, edge_steps, r0, ws, r_mm, med, frac, phot, eval_rad);
        if (!std::isfinite(med) || !std::isfinite(phot) || !is_finite_pose(R, t)) continue;

        const double sc = score_candidate(R, t, phot, med, frac);
        refined.push_back({R, t, sc, phot, med, frac});
    }

    // Seed an additional Lie-edge refinement directly from the temporal prior so IFL-Net box /
    // corner-net jitter cannot disturb an already-locked pose, while still verifying box proximity.
    if (has_prior) {
        cv::Matx33d R = R_prior;
        cv::Vec3d t = t_prior;
        double med = 0.0, frac = 0.0, phot = 0.0;
        const int prior_steps = std::max(edge_steps, 2);
        refine_edges_lie_adaptive(edge_src, R, t, tpl, Kc, prior_steps, r0, ws, r_mm, med, frac, phot, eval_rad);
        if (std::isfinite(med) && std::isfinite(phot) && is_finite_pose(R, t) && t[2] > 50.0) {
            const double pu = K.fx * (t[0] / t[2]) + K.cx;
            const double pv = K.fy * (t[1] / t[2]) + K.cy;
            if (std::hypot(pu - box_cx, pv - box_cy) <= 0.75 * std::max(bw, bh) + 12.0) {
                const double sc = score_candidate(R, t, phot, med, frac);
                refined.push_back({R, t, sc, phot, med, frac});
            }
        }
    }
    const auto t_edge = Clock::now();
    res.timing.edge_ms = ms_between(t_prep, t_edge);

    if (refined.empty()) return fallback();

    std::sort(refined.begin(), refined.end(),
              [](const RefinedCand& a, const RefinedCand& b) { return a.score > b.score; });
    const auto& best = refined[0];
    const double med_gate = std::max(0.70, 0.0025 * bh);
    if (best.med > med_gate || best.frac < 0.58) {
        return fallback();
    }

    res.valid = true;
    res.used_fallback = false;
    res.rvec = mat_to_rvec(best.R);
    res.tvec = best.t;
    res.euler_yxz_deg = rvec_to_euler_yxz_deg(res.rvec);
    res.edge_med_px = best.med;
    res.edge_frac = best.frac;
    res.phot_contrast = best.phot;
    res.mirror_gap = std::numeric_limits<double>::infinity();
    for (size_t i = 1; i < refined.size(); ++i) {
        if (rot_err_deg(best.R, refined[i].R) > 10.0) {
            res.mirror_gap = (best.phot - refined[i].phot) / std::max(std::abs(best.phot), 1.0);
            res.has_alt = true;
            res.alt_rvec = mat_to_rvec(refined[i].R);
            res.alt_tvec = refined[i].t;
            res.alt_edge_med_px = refined[i].med;
            res.alt_edge_frac = refined[i].frac;
            res.alt_phot_contrast = refined[i].phot;
            break;
        }
    }
    res.solve_ms = ms_between(t_start, Clock::now());
    return res;
}

PoseResult SparseEdgePoseSolver::solve_tracking(const cv::Mat& gray,
                                                const cv::Vec3d& prev_rvec,
                                                const cv::Vec3d& prev_tvec,
                                                const CharTemplate& tpl,
                                                const CameraIntrinsics& K,
                                                int margin) {
    const auto t_start = std::chrono::steady_clock::now();
    PoseResult res;
    if (gray.empty() || tpl.points.empty()) return res;

    auto pts = project_points(tpl, prev_rvec, prev_tvec, K);
    double min_x = 1e9, max_x = -1e9, min_y = 1e9, max_y = -1e9;
    for (const auto& p : pts) {
        if (!std::isfinite(p.x) || !std::isfinite(p.y)) return res;
        min_x = std::min(min_x, p.x);
        max_x = std::max(max_x, p.x);
        min_y = std::min(min_y, p.y);
        max_y = std::max(max_y, p.y);
    }
    if (min_x > max_x || min_y > max_y || K.fx <= 1.0 || K.fy <= 1.0) return res;
    const int x0 = std::clamp(static_cast<int>(std::floor(min_x)) - margin, 0, gray.cols - 1);
    const int y0 = std::clamp(static_cast<int>(std::floor(min_y)) - margin, 0, gray.rows - 1);
    const int x1 = std::clamp(static_cast<int>(std::ceil(max_x)) + margin + 1, x0 + 1, gray.cols);
    const int y1 = std::clamp(static_cast<int>(std::ceil(max_y)) + margin + 1, y0 + 1, gray.rows);
    if (x1 <= x0 + 1 || y1 <= y0 + 1) return res;

    cv::Mat sub, gs;
    gray(cv::Rect(x0, y0, x1 - x0, y1 - y0)).convertTo(sub, CV_32F);
    cv::GaussianBlur(sub, gs, cv::Size(0, 0), 1.0);

    CameraIntrinsics Kc = K;
    Kc.cx -= x0;
    Kc.cy -= y0;

    cv::Matx33d R = exp_so3(prev_rvec[0], prev_rvec[1], prev_rvec[2]);
    cv::Vec3d t = prev_tvec;
    SolverWorkspace ws;
    ws.reserve(tpl.points.size());
    const double r_mm = 0.5 * std::hypot(tpl.width_mm, tpl.height_mm);
    double med = 0.0, frac = 0.0;
    refine_edges_lie(gs, R, t, tpl, Kc, {4, 2, 2}, ws, r_mm, med, frac, 1.5);
    if (!std::isfinite(med) || !is_finite_pose(R, t)) return res;

    res.valid = true;
    res.rvec = mat_to_rvec(R);
    res.tvec = t;
    res.euler_yxz_deg = rvec_to_euler_yxz_deg(res.rvec);
    res.edge_med_px = med;
    res.edge_frac = frac;
    res.phot_contrast = boundary_phot_contrast(gs, tpl, R, t, Kc, ws);
    res.mirror_gap = std::numeric_limits<double>::infinity();
    const auto t_end = std::chrono::steady_clock::now();
    res.solve_ms = std::chrono::duration<double, std::milli>(t_end - t_start).count();
    return res;
}



}  // namespace tav_pose
