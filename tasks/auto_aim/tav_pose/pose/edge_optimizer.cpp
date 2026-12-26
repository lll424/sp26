#include "pose_internal.hpp"

namespace tav_pose {
namespace pose_detail {

inline void accum_scalar_triple_eq(double px_r,
                                   double py_r,
                                   double pz_r,
                                   double X,
                                   double Y,
                                   double iz,
                                   double nx,
                                   double ny,
                                   const CameraIntrinsics& K,
                                   double residual,
                                   double weight,
                                   cv::Matx66d& H,
                                   cv::Vec6d& g) {
    // Scalar normal Jacobian via triple product: n^T J_pi (domega x Pr + dt) = [Pr x g, g] * [domega; dt].
    const double alpha = K.fx * nx * iz;
    const double beta = K.fy * ny * iz;
    const double gamma = -(alpha * X + beta * Y) * iz;
    const double Jr[6] = {
        py_r * gamma - pz_r * beta,
        pz_r * alpha - px_r * gamma,
        px_r * beta - py_r * alpha,
        alpha,
        beta,
        gamma,
    };
    const double wr = weight * residual;
    for (int r = 0; r < 6; ++r) {
        g[r] += wr * Jr[r];
        const double wjr = weight * Jr[r];
        for (int c = r; c < 6; ++c) {
            H(r, c) += wjr * Jr[c];
        }
    }
}

inline void mirror_upper_sym_6x6(cv::Matx66d& H) {
    for (int r = 1; r < 6; ++r) {
        for (int c = 0; c < r; ++c) {
            H(r, c) = H(c, r);
        }
    }
}

void edge_search_src(const EdgeImgSource& src,
                     const std::vector<cv::Point2d>& pts_img,
                     const std::vector<cv::Point2d>& n_img,
                     int rad,
                     EdgeSearchScratch& sc,
                     double* out_phot) {
    const int n_pts = static_cast<int>(pts_img.size());
    const int len = 2 * rad + 1;
    const int dlen = len - 2;

    sc.off.assign(n_pts, 0.0);
    sc.valid.assign(n_pts, 0);
    sc.n_valid = 0;
    sc.v.resize(len);
    sc.dmins.resize(n_pts);
    sc.neg_dmins.resize(n_pts);
    sc.all_d.resize(static_cast<size_t>(n_pts) * static_cast<size_t>(dlen));
    if (src.raw_u8) sc.ext_v.resize(len + 4);

    double phot_sum = 0.0;
    for (int i = 0; i < n_pts; ++i) {
        const float px = static_cast<float>(pts_img[i].x);
        const float py = static_cast<float>(pts_img[i].y);
        const float nx = static_cast<float>(n_img[i].x);
        const float ny = static_cast<float>(n_img[i].y);
        if (src.raw_u8) {
            const int ext_len = len + 4;
            for (int k = 0; k < ext_len; ++k) {
                const float o = static_cast<float>(k - rad - 2);
                sc.ext_v[k] = sample_bilinear_u8_masked(
                    *src.raw_u8, px + o * nx, py + o * ny,
                    src.mask_led, src.ix0, src.iy0, src.ix1, src.iy1, src.led_thr, src.bg_med);
            }
            constexpr float kW0 = 1.0f / 16.0f;
            constexpr float kW1 = 4.0f / 16.0f;
            constexpr float kW2 = 6.0f / 16.0f;
            for (int k = 0; k < len; ++k) {
                sc.v[k] = kW0 * (sc.ext_v[k] + sc.ext_v[k + 4]) +
                          kW1 * (sc.ext_v[k + 1] + sc.ext_v[k + 3]) +
                          kW2 * sc.ext_v[k + 2];
            }
        } else {
            for (int k = 0; k < len; ++k) {
                const float o = static_cast<float>(k - rad);
                sc.v[k] = sample_bilinear_f32(*src.gs_f32, px + o * nx, py + o * ny);
            }
        }
        if (out_phot && rad >= 1) {
            phot_sum += static_cast<double>(sc.v[rad - 1] - sc.v[rad + 1]);
        }
        float* di = sc.all_d.data() + static_cast<size_t>(i) * static_cast<size_t>(dlen);
        float dmin = std::numeric_limits<float>::infinity();
        for (int k = 0; k < dlen; ++k) {
            const float dv = 0.5f * (sc.v[k + 2] - sc.v[k]);
            di[k] = dv;
            if (dv < dmin) dmin = dv;
        }
        sc.dmins[i] = dmin;
        sc.neg_dmins[i] = -dmin;
    }
    if (out_phot) {
        *out_phot = phot_sum / std::max(n_pts, 1);
    }

    std::nth_element(sc.neg_dmins.begin(), sc.neg_dmins.begin() + n_pts / 2, sc.neg_dmins.end());
    const float contrast = sc.neg_dmins[n_pts / 2];
    const float thr = -std::max(0.35f * contrast, 0.8f);

    for (int i = 0; i < n_pts; ++i) {
        if (!(sc.dmins[i] < thr)) continue;
        const float* di = sc.all_d.data() + static_cast<size_t>(i) * static_cast<size_t>(dlen);
        int best_j = -1;
        float best_abs_o = std::numeric_limits<float>::infinity();
        const float half_min = 0.5f * sc.dmins[i];
        for (int j = 1; j < dlen - 1; ++j) {
            if (di[j] <= di[j - 1] && di[j] <= di[j + 1] && di[j] < half_min) {
                const float o = static_cast<float>(j - (rad - 1));
                const float ao = std::abs(o);
                if (ao < best_abs_o) {
                    best_abs_o = ao;
                    best_j = j;
                }
            }
        }
        if (best_j < 0) continue;
        const float dm = di[best_j - 1];
        const float d0 = di[best_j];
        const float dp = di[best_j + 1];
        const float den = dm - 2.0f * d0 + dp;
        float sub = 0.0f;
        if (std::abs(den) > 1e-9f) {
            sub = std::clamp(0.5f * (dm - dp) / den, -0.5f, 0.5f);
        }
        const double o_j = static_cast<double>(best_j - (rad - 1));
        sc.off[i] = o_j + sub;
        sc.valid[i] = 1;
        sc.n_valid++;
    }
}

void project_points_chamfer(const CharTemplate& tpl,
                            const cv::Matx33d& R,
                            const cv::Vec3d& t,
                            const CameraIntrinsics& K,
                            SolverWorkspace& ws) {
    const size_t N = tpl.points.size();
    ws.uv.resize(N);
    ws.pr.resize(N);
    ws.X.resize(N);
    ws.Y.resize(N);
    ws.iz.resize(N);

    for (size_t i = 0; i < N; ++i) {
        const auto& mp = tpl.points[i];
        const double px_r = R(0, 0) * mp.px + R(0, 1) * mp.py;
        const double py_r = R(1, 0) * mp.px + R(1, 1) * mp.py;
        const double pz_r = R(2, 0) * mp.px + R(2, 1) * mp.py;

        const double X = px_r + t[0];
        const double Y = py_r + t[1];
        const double Z = std::max(pz_r + t[2], 1e-6);
        const double iz = 1.0 / Z;

        ws.pr[i] = cv::Vec3d(px_r, py_r, pz_r);
        ws.X[i] = X;
        ws.Y[i] = Y;
        ws.iz[i] = iz;
        ws.uv[i] = cv::Point2d(K.fx * X * iz + K.cx, K.fy * Y * iz + K.cy);
    }
}

void project_points_and_normals(const CharTemplate& tpl,
                                const cv::Matx33d& R,
                                const cv::Vec3d& t,
                                const CameraIntrinsics& K,
                                SolverWorkspace& ws,
                                bool need_jac_state) {
    const size_t N = tpl.points.size();
    ws.uv.resize(N);
    ws.n_img.resize(N);
    if (need_jac_state) {
        ws.pr.resize(N);
        ws.X.resize(N);
        ws.Y.resize(N);
        ws.iz.resize(N);
    }

    for (size_t i = 0; i < N; ++i) {
        const auto& mp = tpl.points[i];
        const double px_r = R(0, 0) * mp.px + R(0, 1) * mp.py;
        const double py_r = R(1, 0) * mp.px + R(1, 1) * mp.py;
        const double pz_r = R(2, 0) * mp.px + R(2, 1) * mp.py;

        const double X = px_r + t[0];
        const double Y = py_r + t[1];
        const double Z = std::max(pz_r + t[2], 1e-6);
        const double iz = 1.0 / Z;
        const double iz2 = iz * iz;

        ws.uv[i] = cv::Point2d(K.fx * X * iz + K.cx, K.fy * Y * iz + K.cy);
        if (need_jac_state) {
            ws.pr[i] = cv::Vec3d(px_r, py_r, pz_r);
            ws.X[i] = X;
            ws.Y[i] = Y;
            ws.iz[i] = iz;
        }

        const double fx_iz = K.fx * iz;
        const double fy_iz = K.fy * iz;
        const double fx_X_iz2 = -K.fx * X * iz2;
        const double fy_Y_iz2 = -K.fy * Y * iz2;

        const double tcx = R(0, 0) * mp.tx + R(0, 1) * mp.ty;
        const double tcy = R(1, 0) * mp.tx + R(1, 1) * mp.ty;
        const double tcz = R(2, 0) * mp.tx + R(2, 1) * mp.ty;
        const double tux = fx_iz * tcx + fx_X_iz2 * tcz;
        const double tuy = fy_iz * tcy + fy_Y_iz2 * tcz;
        const double inv_tn = 1.0 / (std::hypot(tux, tuy) + 1e-12);
        double nix = tuy * inv_tn;
        double niy = -tux * inv_tn;

        const double ncx = R(0, 0) * mp.nx + R(0, 1) * mp.ny;
        const double ncy = R(1, 0) * mp.nx + R(1, 1) * mp.ny;
        const double ncz = R(2, 0) * mp.nx + R(2, 1) * mp.ny;
        const double nux = fx_iz * ncx + fx_X_iz2 * ncz;
        const double nuy = fy_iz * ncy + fy_Y_iz2 * ncz;
        if (nix * nux + niy * nuy < 0.0) {
            nix = -nix;
            niy = -niy;
        }
        ws.n_img[i] = cv::Point2d(nix, niy);
    }
}

bool apply_lie_step(cv::Matx33d& R, cv::Vec3d& t, const cv::Vec6d& dx) {
    for (int k = 0; k < 6; ++k) {
        if (!std::isfinite(dx[k])) return false;
    }
    const cv::Matx33d R_next = exp_so3(dx[0], dx[1], dx[2]) * R;
    const cv::Vec3d t_next = t + cv::Vec3d(dx[3], dx[4], dx[5]);
    if (!is_finite_pose(R_next, t_next)) return false;
    R = R_next;
    t = t_next;
    return true;
}

double refine_chamfer_gated(const cv::Mat& dt,
                            const cv::Mat& dtx,
                            const cv::Mat& dty,
                            cv::Matx33d& R,
                            cv::Vec3d& t,
                            const CharTemplate& tpl,
                            const CameraIntrinsics& K,
                            SolverWorkspace& ws,
                            double r_mm,
                            int iters,
                            double gate,
                            double huber) {
    const size_t N = tpl.points.size();
    ws.ds.resize(N);
    ws.gxs.resize(N);
    ws.gys.resize(N);

    for (int it = 0; it < iters; ++it) {
        project_points_chamfer(tpl, R, t, K, ws);
        int vis_cnt = 0;
        double sum_all = 0.0;
        double sum_vis = 0.0;
        for (size_t i = 0; i < N; ++i) {
            sample_chamfer_triplet(dt, dtx, dty,
                                   static_cast<float>(ws.uv[i].x),
                                   static_cast<float>(ws.uv[i].y),
                                   ws.ds[i], ws.gxs[i], ws.gys[i]);
            sum_all += ws.ds[i];
            if (ws.ds[i] <= gate) {
                ++vis_cnt;
                sum_vis += ws.ds[i];
            }
        }
        const bool use_gate = (vis_cnt >= 12);
        const double mean_d = use_gate ? (sum_vis / vis_cnt) : (sum_all / std::max<size_t>(N, 1));

        cv::Matx66d H = cv::Matx66d::zeros();
        cv::Vec6d g = cv::Vec6d::zeros();
        for (size_t i = 0; i < N; ++i) {
            if (use_gate && ws.ds[i] > gate) continue;
            const double d = ws.ds[i];
            const double w = (d <= huber) ? 1.0 : huber / std::max(d, 1e-9);
            accum_scalar_triple_eq(ws.pr[i][0], ws.pr[i][1], ws.pr[i][2],
                                   ws.X[i], ws.Y[i], ws.iz[i],
                                   ws.gxs[i], ws.gys[i], K, d, w, H, g);
        }
        mirror_upper_sym_6x6(H);
        double tr = 0.0;
        for (int k = 0; k < 6; ++k) tr += H(k, k);
        const double damp = 1e-3 * tr / 6.0 + 1e-9;
        for (int k = 0; k < 6; ++k) H(k, k) += damp;

        cv::Vec6d dx;
        if (!solve_6x6(H, g, dx)) break;
        // 0.7x damping inside the Chamfer crease avoids V-valley period-2 limit cycles.
        if (mean_d < 1.2) {
            for (int k = 0; k < 6; ++k) dx[k] *= 0.7;
        }
        if (!apply_lie_step(R, t, dx)) break;
        if (est_pixel_step(dx, r_mm, t[2], K) < 0.05) break;
    }

    // Final truncated Chamfer residual score for post-Chamfer branch deduplication
    project_points_chamfer(tpl, R, t, K, ws);
    double sum_trunc = 0.0;
    for (size_t i = 0; i < N; ++i) {
        const double d = static_cast<double>(sample_bilinear_f32(
            dt, static_cast<float>(ws.uv[i].x), static_cast<float>(ws.uv[i].y)));
        sum_trunc += std::min(d, gate);
    }
    return sum_trunc / std::max<size_t>(N, 1);
}

bool run_single_edge_step(const EdgeImgSource& src,
                          const CharTemplate& tpl,
                          const CameraIntrinsics& K,
                          int rad,
                          double huber,
                          double damp_scale,
                          double damp_eps,
                          cv::Matx33d& R,
                          cv::Vec3d& t,
                          SolverWorkspace& ws,
                          double& out_med,
                          double& out_p90,
                          double& out_frac,
                          cv::Vec6d& out_dx) {
    const int min_valid = std::min(12, std::max(6, static_cast<int>(tpl.points.size()) / 2));
    project_points_and_normals(tpl, R, t, K, ws, true);
    edge_search_src(src, ws.uv, ws.n_img, rad, ws.es);
    if (ws.es.n_valid < min_valid) return false;

    cv::Matx66d H = cv::Matx66d::zeros();
    cv::Vec6d g = cv::Vec6d::zeros();
    ws.abs_e.clear();

    for (size_t i = 0; i < tpl.points.size(); ++i) {
        if (!ws.es.valid[i]) continue;
        const double e = -ws.es.off[i];
        const double ae = std::abs(e);
        ws.abs_e.push_back(ae);
        const double w = (ae <= huber) ? 1.0 : huber / std::max(ae, 1e-9);
        accum_scalar_triple_eq(ws.pr[i][0], ws.pr[i][1], ws.pr[i][2],
                               ws.X[i], ws.Y[i], ws.iz[i],
                               ws.n_img[i].x, ws.n_img[i].y, K, e, w, H, g);
    }
    mirror_upper_sym_6x6(H);
    double tr = 0.0;
    for (int k = 0; k < 6; ++k) tr += H(k, k);
    const double damp = damp_scale * tr / 6.0 + damp_eps;
    for (int k = 0; k < 6; ++k) H(k, k) += damp;

    if (!solve_6x6(H, g, out_dx)) return false;
    if (!apply_lie_step(R, t, out_dx)) return false;

    if (!ws.abs_e.empty()) {
        std::sort(ws.abs_e.begin(), ws.abs_e.end());
        out_med = ws.abs_e[ws.abs_e.size() / 2];
        const size_t idx90 = static_cast<size_t>(std::round(0.90 * static_cast<double>(ws.abs_e.size() - 1)));
        out_p90 = ws.abs_e[idx90];
    }
    out_frac = static_cast<double>(ws.es.n_valid) / static_cast<double>(tpl.points.size());
    return true;
}

void refine_edges_lie(const cv::Mat& gs,
                      cv::Matx33d& R,
                      cv::Vec3d& t,
                      const CharTemplate& tpl,
                      const CameraIntrinsics& K,
                      const std::vector<int>& radii,
                      SolverWorkspace& ws,
                      double r_mm,
                      double& out_med,
                      double& out_frac,
                      double huber) {
    out_med = std::numeric_limits<double>::quiet_NaN();
    out_frac = 0.0;
    const EdgeImgSource src = EdgeImgSource::from_blur(gs);
    for (int rad : radii) {
        double p90 = 0.0;
        cv::Vec6d dx;
        if (!run_single_edge_step(src, tpl, K, rad, huber, 1e-6, 1e-12, R, t, ws,
                                  out_med, p90, out_frac, dx)) {
            break;
        }
        if (rad <= 3 && est_pixel_step(dx, r_mm, t[2], K) < 0.04) break;
    }
}

void eval_edge_residual_and_phot(const EdgeImgSource& src,
                                 const cv::Matx33d& R,
                                 const cv::Vec3d& t,
                                 const CharTemplate& tpl,
                                 const CameraIntrinsics& K,
                                 int rad,
                                 SolverWorkspace& ws,
                                 double& out_med,
                                 double& out_frac,
                                 double& out_phot) {
    out_med = std::numeric_limits<double>::quiet_NaN();
    out_frac = 0.0;
    out_phot = std::numeric_limits<double>::quiet_NaN();
    project_points_and_normals(tpl, R, t, K, ws, false);
    edge_search_src(src, ws.uv, ws.n_img, rad, ws.es, &out_phot);
    if (ws.es.n_valid <= 0) return;
    ws.abs_e.clear();
    for (size_t i = 0; i < tpl.points.size(); ++i) {
        if (ws.es.valid[i]) ws.abs_e.push_back(std::abs(ws.es.off[i]));
    }
    if (ws.abs_e.empty()) return;
    std::nth_element(ws.abs_e.begin(), ws.abs_e.begin() + ws.abs_e.size() / 2, ws.abs_e.end());
    out_med = ws.abs_e[ws.abs_e.size() / 2];
    out_frac = static_cast<double>(ws.es.n_valid) / static_cast<double>(tpl.points.size());
}

void refine_edges_lie_adaptive(const EdgeImgSource& src,
                               cv::Matx33d& R,
                               cv::Vec3d& t,
                               const CharTemplate& tpl,
                               const CameraIntrinsics& K,
                               int edge_steps,
                               int r0,
                               SolverWorkspace& ws,
                               double r_mm,
                               double& out_med,
                               double& out_frac,
                               double& out_phot,
                               int eval_rad) {
    int cur_rad = std::max(3, r0);
    const int next_max = std::clamp(eval_rad + 1, 5, 8);
    for (int it = 0; it < edge_steps; ++it) {
        double step_med = 0.0, step_p90 = 0.0, step_frac = 0.0;
        cv::Vec6d dx;
        if (!run_single_edge_step(src, tpl, K, cur_rad, 1.5, 1e-5, 1e-11, R, t, ws,
                                  step_med, step_p90, step_frac, dx)) {
            break;
        }
        if (it + 1 < edge_steps) {
            if (cur_rad <= 3 && est_pixel_step(dx, r_mm, t[2], K) < 0.03) break;
            cur_rad = std::clamp(static_cast<int>(std::ceil(std::max(2.0 * step_p90, 3.0))),
                                 3, std::min(next_max, r0));
        }
    }
    eval_edge_residual_and_phot(src, R, t, tpl, K, eval_rad, ws, out_med, out_frac, out_phot);
}



}  // namespace pose_detail
}  // namespace tav_pose
