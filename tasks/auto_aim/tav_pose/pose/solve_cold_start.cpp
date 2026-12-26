#include "pose_internal.hpp"

namespace tav_pose {
using namespace pose_detail;

PoseResult SparseEdgePoseSolver::solve_cold_start(const cv::Mat& gray,
                                                  const cv::Rect2f& box,
                                                  const CharTemplate& tpl,
                                                  const CameraIntrinsics& K,
                                                  int margin,
                                                  const PosePrior* pose_prior) {
    const auto t_start = std::chrono::steady_clock::now();
    PoseResult res;
    if (gray.empty() || tpl.points.empty()) return res;

    const int W_im = gray.cols;
    const int H_im = gray.rows;
    const double bx0 = box.x;
    const double by0 = box.y;
    const double bx1 = box.x + box.width;
    const double by1 = box.y + box.height;
    const double bw = std::max(bx1 - bx0, 4.0);
    const double bh = std::max(by1 - by0, 4.0);

    const int ix0 = std::clamp(static_cast<int>(std::floor(bx0)), 0, W_im - 1);
    const int iy0 = std::clamp(static_cast<int>(std::floor(by0)), 0, H_im - 1);
    const int ix1 = std::clamp(static_cast<int>(std::ceil(bx1)), ix0 + 1, W_im);
    const int iy1 = std::clamp(static_cast<int>(std::ceil(by1)), iy0 + 1, H_im);
    const cv::Mat core = gray(cv::Rect(ix0, iy0, ix1 - ix0, iy1 - iy0));
    if (core.total() < 16) return res;

    double bg_med = 0.0, p95_in = 0.0;
    compute_hist_percentiles_u8(core, bg_med, p95_in);
    const double led_thr = std::max(p95_in * 1.5, 80.0);

    // Padded segmentation ROI with bright external LED bars masked out
    const int pad_x = std::max(4, static_cast<int>(0.08 * bw));
    const int pad_y = std::max(4, static_cast<int>(0.08 * bh));
    const int rx0 = std::max(0, ix0 - pad_x);
    const int ry0 = std::max(0, iy0 - pad_y);
    const int rx1 = std::min(W_im, ix1 + pad_x);
    const int ry1 = std::min(H_im, iy1 + pad_y);

    cv::Mat roi_seg = gray(cv::Rect(rx0, ry0, rx1 - rx0, ry1 - ry0)).clone();
    const uchar bg_u8 = static_cast<uchar>(std::clamp(std::round(bg_med), 0.0, 255.0));
    const int in_y0 = iy0 - ry0, in_y1 = iy1 - ry0;
    const int in_x0 = ix0 - rx0, in_x1 = ix1 - rx0;
    for (int y = 0; y < roi_seg.rows; ++y) {
        uchar* row = roi_seg.ptr<uchar>(y);
        const bool y_out = (y < in_y0 || y >= in_y1);
        for (int x = 0; x < roi_seg.cols; ++x) {
            if ((y_out || x < in_x0 || x >= in_x1) && row[x] > led_thr) {
                row[x] = bg_u8;
            }
        }
    }

    const bool solid_target = (tpl.height_mm / std::max(tpl.width_mm, 1e-6)) >= 1.25;
    cv::Mat tight, bin;
    cv::GaussianBlur(roi_seg, tight, cv::Size(3, 3), 0.0);
    cv::threshold(tight, bin, 0, 1, cv::THRESH_BINARY | cv::THRESH_OTSU);
    if (solid_target && std::min(bin.rows, bin.cols) >= 16) {
        cv::morphologyEx(bin, bin, cv::MORPH_OPEN,
                         cv::getStructuringElement(cv::MORPH_RECT, cv::Size(3, 3)));
    }

    std::vector<std::vector<cv::Point>> cnts;
    std::vector<cv::Vec4i> hier;
    cv::findContours(bin, cnts, hier, cv::RETR_CCOMP, cv::CHAIN_APPROX_NONE);
    if (cnts.empty()) return res;

    std::vector<double> areas(cnts.size(), 0.0);
    auto in_core = [&](const std::vector<cv::Point>& c) {
        const cv::Rect bb = cv::boundingRect(c);
        const double mx = bb.x + 0.5 * bb.width;
        const double my = bb.y + 0.5 * bb.height;
        return mx >= (in_x0 - 2) && mx <= (in_x1 + 2) &&
               my >= (in_y0 - 2) && my <= (in_y1 + 2);
    };

    std::vector<int> top_inner;
    for (size_t i = 0; i < cnts.size(); ++i) {
        areas[i] = cv::contourArea(cnts[i]);
        const bool is_top = (hier.size() != cnts.size()) || (hier[i][3] < 0);
        if (is_top && in_core(cnts[i])) {
            top_inner.push_back(static_cast<int>(i));
        }
    }
    if (top_inner.empty()) {
        for (size_t i = 0; i < cnts.size(); ++i) {
            const bool is_top = (hier.size() != cnts.size()) || (hier[i][3] < 0);
            if (is_top) top_inner.push_back(static_cast<int>(i));
        }
    }
    if (top_inner.empty()) return res;

    int k_max = top_inner[0];
    double max_area = areas[k_max];
    for (int idx : top_inner) {
        if (areas[idx] > max_area) {
            max_area = areas[idx];
            k_max = idx;
        }
    }
    if (max_area < 16.0) return res;

    std::vector<cv::Point2d> cnt;
    double min_cx = 1e9, max_cx = -1e9, min_cy = 1e9, max_cy = -1e9;
    auto push_cnt = [&](const std::vector<cv::Point>& pts_local) {
        for (const auto& pt : pts_local) {
            const double gx = pt.x + rx0;
            const double gy = pt.y + ry0;
            cnt.emplace_back(gx, gy);
            min_cx = std::min(min_cx, gx);
            max_cx = std::max(max_cx, gx);
            min_cy = std::min(min_cy, gy);
            max_cy = std::max(max_cy, gy);
        }
    };
    for (int oi : top_inner) {
        if (oi == k_max || areas[oi] >= 0.12 * max_area) {
            push_cnt(cnts[oi]);
            if (hier.size() == cnts.size()) {
                for (size_t c = 0; c < cnts.size(); ++c) {
                    if (hier[c][3] == oi && areas[c] > 0.015 * areas[oi]) {
                        push_cnt(cnts[c]);
                    }
                }
            }
        }
    }
    if (cnt.empty()) return res;

    // Optimization ROI patch with external LED suppression
    const int x0 = std::max(0, static_cast<int>(std::floor(std::min(bx0, min_cx))) - margin);
    const int y0 = std::max(0, static_cast<int>(std::floor(std::min(by0, min_cy))) - margin);
    const int x1 = std::min(W_im, static_cast<int>(std::ceil(std::max(bx1, max_cx))) + margin + 1);
    const int y1 = std::min(H_im, static_cast<int>(std::ceil(std::max(by1, max_cy))) + margin + 1);
    if (x1 <= x0 + 1 || y1 <= y0 + 1 || K.fx <= 1.0 || K.fy <= 1.0) return res;

    cv::Mat sub = build_led_masked_sub_f32(gray, ix0, iy0, ix1, iy1, x0, y0, x1, y1, led_thr, bg_med);

    CameraIntrinsics Kc = K;
    Kc.cx -= x0;
    Kc.cy -= y0;

    cv::Mat edge(sub.rows, sub.cols, CV_8UC1, cv::Scalar(255));
    for (auto& pt : cnt) {
        pt.x -= x0;
        pt.y -= y0;
        const int px = std::clamp(static_cast<int>(std::round(pt.x)), 0, edge.cols - 1);
        const int py = std::clamp(static_cast<int>(std::round(pt.y)), 0, edge.rows - 1);
        edge.at<uchar>(py, px) = 0;
    }
    cv::Mat dt, dtx, dty;
    cv::distanceTransform(edge, dt, cv::DIST_L2, 3);
    cv::Sobel(dt, dtx, CV_32F, 1, 0, 3, 0.125);
    cv::Sobel(dt, dty, CV_32F, 0, 1, 3, 0.125);

    const double roll_deg = pca_roll_deg(cnt);
    const double ch = max_cy - min_cy;
    double cx_c = 0.0, cy_c = 0.0, h_c = bh;
    if (ch < 0.8 * bh) {
        cx_c = 0.5 * (bx0 + bx1) - x0;
        cy_c = 0.5 * (by0 + by1) - y0;
        h_c = bh;
    } else {
        cx_c = 0.5 * (min_cx + max_cx) - x0;
        cy_c = 0.5 * (min_cy + max_cy) - y0;
        h_c = std::max({ch, bh * 0.8, 4.0});
    }
    const double z0 = Kc.fy * tpl.height_mm / h_c;
    const cv::Vec3d t0((cx_c - Kc.cx) * z0 / Kc.fx, (cy_c - Kc.cy) * z0 / Kc.fy, z0);

    // Coarse multi-yaw/pitch rotation seeds (no minAreaRect, no IPPE)
    std::vector<double> rolls;
    if (solid_target) {
        rolls.push_back(roll_deg);
        if (std::abs(roll_deg) > 4.0) rolls.push_back(0.0);
    } else {
        rolls = {0.0, -18.0, 18.0};
    }

    std::vector<SeedHyp> scored;
    const std::array<int, 5> yaws{-42, -16, 0, 16, 42};
    const std::array<int, 3> pitches{-20, 0, 20};
    scored.reserve(rolls.size() * yaws.size() * pitches.size());

    for (double rl : rolls) {
        for (int y : yaws) {
            for (int p : pitches) {
                const cv::Matx33d R = euler_yxz_mat(static_cast<double>(y), static_cast<double>(p), rl);
                double sum_d = 0.0;
                for (const auto& mp : tpl.points) {
                    const double X = R(0, 0) * mp.px + R(0, 1) * mp.py + t0[0];
                    const double Y = R(1, 0) * mp.px + R(1, 1) * mp.py + t0[1];
                    const double Z = std::max(R(2, 0) * mp.px + R(2, 1) * mp.py + t0[2], 1e-6);
                    const float u = static_cast<float>(Kc.fx * X / Z + Kc.cx);
                    const float v = static_cast<float>(Kc.fy * Y / Z + Kc.cy);
                    sum_d += std::min(static_cast<double>(sample_bilinear_f32(dt, u, v)), 8.0);
                }
                scored.push_back({sum_d / tpl.points.size(), R, y});
            }
        }
    }
    std::sort(scored.begin(), scored.end(),
              [](const SeedHyp& a, const SeedHyp& b) { return a.score < b.score; });

    std::vector<SeedHyp> cands{scored[0]};
    auto add_branch = [&](auto pred) {
        int added = 0;
        for (const auto& s : scored) {
            if (!pred(s.yaw_deg)) continue;
            bool distinct = true;
            for (const auto& c : cands) {
                if (rot_err_deg(s.R, c.R) <= 10.0) {
                    distinct = false;
                    break;
                }
            }
            if (distinct) {
                cands.push_back(s);
                ++added;
                if (added >= 2 || cands.size() >= 6) break;
            }
        }
    };
    add_branch([](int y) { return y < 0; });
    add_branch([](int y) { return y > 0; });
    add_branch([](int y) { return y == 0; });

    cv::Mat gs;
    cv::GaussianBlur(sub, gs, cv::Size(0, 0), 1.0);

    SolverWorkspace ws;
    ws.reserve(tpl.points.size());
    const double r_mm = 0.5 * std::hypot(tpl.width_mm, tpl.height_mm);
    const double chamfer_gate = std::max(8.0, 0.06 * h_c);
    const int edge_r0 = std::clamp(static_cast<int>(std::round(0.04 * h_c)), 6, 14);
    std::vector<int> radii;
    if (edge_r0 > 6) {
        radii = {edge_r0, 6, 4, 3, 2};
    } else {
        radii = {6, 4, 3, 2};
    }

    // Stage A: Damped Chamfer alignment (max 5 iters, pixel-step early stop) + 4-deg deduplication
    std::vector<ChamferCand> ch_results;
    ch_results.reserve(cands.size());
    for (const auto& cand : cands) {
        cv::Matx33d R = cand.R;
        cv::Vec3d t = t0;
        const double ch_dt = refine_chamfer_gated(dt, dtx, dty, R, t, tpl, Kc, ws, r_mm, 5, chamfer_gate, 3.0);
        ch_results.push_back({ch_dt, R, t});
    }
    std::sort(ch_results.begin(), ch_results.end(),
              [](const ChamferCand& a, const ChamferCand& b) { return a.dt_score < b.dt_score; });

    std::vector<ChamferCand> edge_cands;
    edge_cands.reserve(4);
    for (const auto& item : ch_results) {
        bool dup = false;
        for (const auto& kept : edge_cands) {
            if (rot_err_deg(item.R, kept.R) <= 4.0) {
                dup = true;
                break;
            }
        }
        if (dup) continue;
        edge_cands.push_back(item);
        if (edge_cands.size() >= 4) break;
    }

    cv::Matx33d R_prior = cv::Matx33d::eye();
    cv::Vec3d t_prior(0.0, 0.0, 0.0);
    const bool has_prior = validate_pose_prior_for_box(pose_prior, box, K, R_prior, t_prior);

    // Stage B: 1D Edge IRLS on top <=4 distinct Chamfer basins (+ optional temporal prior);
    // early exit once both yaw signs covered + locked
    std::vector<RefinedCand> refined;
    refined.reserve(edge_cands.size() + (has_prior ? 1 : 0));
    bool high_conf_lock = false;
    bool best_pos_yaw = false;
    bool best_neg_yaw = false;
    bool has_distinct_pair = false;
    for (const auto& cand : edge_cands) {
        if (high_conf_lock && best_pos_yaw && best_neg_yaw && has_distinct_pair) break;
        cv::Matx33d R = cand.R;
        cv::Vec3d t = cand.t;
        double med = 0.0, frac = 0.0;
        refine_edges_lie(gs, R, t, tpl, Kc, radii, ws, r_mm, med, frac, 1.5);
        if (!std::isfinite(med) || !is_finite_pose(R, t)) continue;
        const double phot = boundary_phot_contrast(gs, tpl, R, t, Kc, ws);
        if (!std::isfinite(phot)) continue;
        double sc = phot * (frac * frac) - 2.0 * std::max(med - 0.5, 0.0);
        if (has_prior) {
            sc -= prior_continuity_penalty(R, t, R_prior, t_prior, *pose_prior);
        }
        for (const auto& prev : refined) {
            if (rot_err_deg(R, prev.R) > 10.0) {
                has_distinct_pair = true;
                break;
            }
        }
        refined.push_back({R, t, sc, phot, med, frac});
        const double yaw = mat_yaw_deg(R);
        if (yaw >= 3.0) best_pos_yaw = true;
        else if (yaw <= -3.0) best_neg_yaw = true;
        else { best_pos_yaw = true; best_neg_yaw = true; }
        if (frac >= 0.80 && med <= 0.45 && phot > 8.0) {
            high_conf_lock = true;
        }
    }
    if (has_prior) {
        cv::Matx33d R = R_prior;
        cv::Vec3d t = t_prior;
        double med = 0.0, frac = 0.0;
        refine_edges_lie(gs, R, t, tpl, Kc, radii, ws, r_mm, med, frac, 1.5);
        if (std::isfinite(med) && is_finite_pose(R, t) && t[2] > 50.0) {
            const double phot = boundary_phot_contrast(gs, tpl, R, t, Kc, ws);
            if (std::isfinite(phot)) {
                const double pu = K.fx * (t[0] / t[2]) + K.cx;
                const double pv = K.fy * (t[1] / t[2]) + K.cy;
                const double bcx = bx0 + 0.5 * bw;
                const double bcy = by0 + 0.5 * bh;
                if (std::hypot(pu - bcx, pv - bcy) <= 0.75 * std::max(bw, bh) + 12.0) {
                    const double sc = phot * (frac * frac)
                                    - 2.0 * std::max(med - 0.5, 0.0)
                                    - prior_continuity_penalty(R, t, R_prior, t_prior, *pose_prior);
                    refined.push_back({R, t, sc, phot, med, frac});
                }
            }
        }
    }
    if (refined.empty()) return res;

    std::sort(refined.begin(), refined.end(),
              [](const RefinedCand& a, const RefinedCand& b) { return a.score > b.score; });

    const auto& best = refined[0];
    res.valid = true;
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
    const auto t_end = std::chrono::steady_clock::now();
    res.solve_ms = std::chrono::duration<double, std::milli>(t_end - t_start).count();
    return res;
}



}  // namespace tav_pose
