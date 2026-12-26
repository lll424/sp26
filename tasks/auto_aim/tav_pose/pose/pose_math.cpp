#include "pose_internal.hpp"

#include <fstream>
#include <map>
#include <sstream>
#include <stdexcept>

namespace tav_pose {
namespace pose_detail {

cv::Matx33d euler_yxz_mat(double yaw_deg, double pitch_deg, double roll_deg) {
    const double a = deg2rad(pitch_deg);
    const double b = deg2rad(yaw_deg);
    const double c = deg2rad(roll_deg);

    const double ca = std::cos(a), sa = std::sin(a);
    const double cb = std::cos(b), sb = std::sin(b);
    const double cc = std::cos(c), sc = std::sin(c);

    const cv::Matx33d Rx(1, 0, 0, 0, ca, -sa, 0, sa, ca);
    const cv::Matx33d Ry(cb, 0, sb, 0, 1, 0, -sb, 0, cb);
    const cv::Matx33d Rz(cc, -sc, 0, sc, cc, 0, 0, 0, 1);
    return Rx * Ry * Rz;
}

cv::Vec3d mat_to_rvec(const cv::Matx33d& R) {
    cv::Vec3d rvec;
    cv::Rodrigues(R, rvec);
    return rvec;
}


void sample_chamfer_triplet(const cv::Mat& dt,
                                   const cv::Mat& dtx,
                                   const cv::Mat& dty,
                                   float x,
                                   float y,
                                   double& d_out,
                                   double& gx_out,
                                   double& gy_out) {
    if (!std::isfinite(x) || !std::isfinite(y) || dt.empty()) {
        d_out = gx_out = gy_out = 0.0;
        return;
    }
    const int w = dt.cols;
    const int h = dt.rows;
    const float xc = std::clamp(x, 0.0f, static_cast<float>(w - 1));
    const float yc = std::clamp(y, 0.0f, static_cast<float>(h - 1));
    const int x0 = static_cast<int>(std::floor(xc));
    const int y0 = static_cast<int>(std::floor(yc));
    const int x1 = std::min(x0 + 1, w - 1);
    const int y1 = std::min(y0 + 1, h - 1);
    const float fx = xc - x0;
    const float fy = yc - y0;
    const float w00 = (1.0f - fx) * (1.0f - fy);
    const float w10 = fx * (1.0f - fy);
    const float w01 = (1.0f - fx) * fy;
    const float w11 = fx * fy;

    const float* d0 = dt.ptr<float>(y0);
    const float* d1 = dt.ptr<float>(y1);
    d_out = w00 * d0[x0] + w10 * d0[x1] + w01 * d1[x0] + w11 * d1[x1];

    const float* x0r = dtx.ptr<float>(y0);
    const float* x1r = dtx.ptr<float>(y1);
    gx_out = w00 * x0r[x0] + w10 * x0r[x1] + w01 * x1r[x0] + w11 * x1r[x1];

    const float* y0r = dty.ptr<float>(y0);
    const float* y1r = dty.ptr<float>(y1);
    gy_out = w00 * y0r[x0] + w10 * y0r[x1] + w01 * y1r[x0] + w11 * y1r[x1];
}

double rot_err_deg(const cv::Matx33d& R1, const cv::Matx33d& R2) {
    const cv::Matx33d D = R1.t() * R2;
    const double tr = D(0, 0) + D(1, 1) + D(2, 2);
    const double c = std::clamp((tr - 1.0) * 0.5, -1.0, 1.0);
    return rad2deg(std::acos(c));
}


void compute_hist_percentiles_u8(const cv::Mat& core, double& p50, double& p95) {
    if (core.empty()) {
        p50 = 0.0;
        p95 = 0.0;
        return;
    }
    std::array<int, 256> hist{};
    // Bound sampling to ~64x64 grid so huge close-up ROIs (e.g. 1280x1024) stay O(1).
    const int step_y = std::max(1, core.rows / 64);
    const int step_x = std::max(1, core.cols / 64);
    int total = 0;
    for (int y = 0; y < core.rows; y += step_y) {
        const uchar* row = core.ptr<uchar>(y);
        for (int x = 0; x < core.cols; x += step_x) {
            hist[row[x]]++;
            ++total;
        }
    }
    const int target50 = static_cast<int>(std::round(0.50 * (total - 1)));
    const int target95 = static_cast<int>(std::round(0.95 * (total - 1)));
    int acc = 0;
    bool got50 = false, got95 = false;
    p50 = 0.0;
    p95 = 0.0;
    for (int v = 0; v < 256; ++v) {
        acc += hist[v];
        if (!got50 && acc > target50) {
            p50 = static_cast<double>(v);
            got50 = true;
        }
        if (!got95 && acc > target95) {
            p95 = static_cast<double>(v);
            got95 = true;
            break;
        }
    }
}

double pca_roll_deg(const std::vector<cv::Point2d>& pts) {
    if (pts.empty()) return 0.0;
    double mx = 0.0, my = 0.0;
    for (const auto& p : pts) {
        mx += p.x;
        my += p.y;
    }
    mx /= pts.size();
    my /= pts.size();
    double cxx = 0.0, cxy = 0.0, cyy = 0.0;
    for (const auto& p : pts) {
        const double dx = p.x - mx;
        const double dy = p.y - my;
        cxx += dx * dx;
        cxy += dx * dy;
        cyy += dy * dy;
    }
    const double n = static_cast<double>(pts.size());
    cxx /= n;
    cxy /= n;
    cyy /= n;

    // Major eigenvector of 2x2 symmetric covariance matrix
    const double diff = cxx - cyy;
    const double disc = std::sqrt(diff * diff + 4.0 * cxy * cxy);
    const double lam1 = 0.5 * (cxx + cyy + disc);
    double vx = 0.0, vy = 1.0;
    if (std::abs(cxy) > 1e-12) {
        vx = lam1 - cyy;
        vy = cxy;
    } else if (cxx >= cyy) {
        vx = 1.0;
        vy = 0.0;
    }
    if (vy < 0.0) {
        vx = -vx;
        vy = -vy;
    }
    return rad2deg(std::atan2(-vx, vy));
}

bool solve_6x6(const cv::Matx66d& H, const cv::Vec6d& g, cv::Vec6d& dx) {
    // Zero-allocation Gaussian elimination with partial pivoting for H * dx = -g.
    double A[6][7];
    for (int r = 0; r < 6; ++r) {
        for (int c = 0; c < 6; ++c) A[r][c] = H(r, c);
        A[r][6] = -g[r];
    }
    for (int col = 0; col < 6; ++col) {
        int piv = col;
        double best = std::abs(A[col][col]);
        for (int r = col + 1; r < 6; ++r) {
            const double v = std::abs(A[r][col]);
            if (v > best) {
                best = v;
                piv = r;
            }
        }
        if (!(best > 1e-18)) return false;
        if (piv != col) {
            for (int c = col; c < 7; ++c) std::swap(A[col][c], A[piv][c]);
        }
        const double inv_piv = 1.0 / A[col][col];
        for (int r = col + 1; r < 6; ++r) {
            const double f = A[r][col] * inv_piv;
            if (f == 0.0) continue;
            for (int c = col + 1; c < 7; ++c) {
                A[r][c] -= f * A[col][c];
            }
        }
    }
    for (int r = 5; r >= 0; --r) {
        double sum = A[r][6];
        for (int c = r + 1; c < 6; ++c) {
            sum -= A[r][c] * dx[c];
        }
        dx[r] = sum / A[r][r];
        if (!std::isfinite(dx[r])) return false;
    }
    return true;
}


cv::Mat build_led_masked_sub_f32(const cv::Mat& gray,
                                 int ix0,
                                 int iy0,
                                 int ix1,
                                 int iy1,
                                 int x0,
                                 int y0,
                                 int x1,
                                 int y1,
                                 double led_thr,
                                 double bg_med) {
    cv::Mat sub;
    gray(cv::Rect(x0, y0, x1 - x0, y1 - y0)).convertTo(sub, CV_32F);
    const int oy0 = iy0 - y0, oy1 = iy1 - y0;
    const int ox0 = ix0 - x0, ox1 = ix1 - x0;
    for (int y = 0; y < sub.rows; ++y) {
        float* row = sub.ptr<float>(y);
        const bool y_out = (y < oy0 || y >= oy1);
        for (int x = 0; x < sub.cols; ++x) {
            if ((y_out || x < ox0 || x >= ox1) && row[x] > led_thr) {
                row[x] = static_cast<float>(bg_med);
            }
        }
    }
    return sub;
}

void linear_quantile_range(std::vector<float>& vals, double q_lo, double q_hi, float& out_lo, float& out_hi) {
    if (vals.empty()) {
        out_lo = 0.0f;
        out_hi = 0.0f;
        return;
    }
    std::sort(vals.begin(), vals.end());
    auto at_q = [&](double q) -> float {
        const double pos = std::clamp(q, 0.0, 1.0) * static_cast<double>(vals.size() - 1);
        const size_t lo = static_cast<size_t>(std::floor(pos));
        const size_t hi = std::min(lo + 1, vals.size() - 1);
        const double frac = pos - static_cast<double>(lo);
        return static_cast<float>(vals[lo] * (1.0 - frac) + vals[hi] * frac);
    };
    out_lo = at_q(q_lo);
    out_hi = at_q(q_hi);
}

double boundary_phot_contrast(const cv::Mat& gs,
                                const CharTemplate& tpl,
                                const cv::Matx33d& R,
                                const cv::Vec3d& t,
                                const CameraIntrinsics& K,
                                SolverWorkspace& ws) {
    project_points_and_normals(tpl, R, t, K, ws, false);
    double sum = 0.0;
    for (size_t i = 0; i < ws.uv.size(); ++i) {
        const float vi = sample_bilinear_f32(
            gs, static_cast<float>(ws.uv[i].x - ws.n_img[i].x), static_cast<float>(ws.uv[i].y - ws.n_img[i].y));
        const float vo = sample_bilinear_f32(
            gs, static_cast<float>(ws.uv[i].x + ws.n_img[i].x), static_cast<float>(ws.uv[i].y + ws.n_img[i].y));
        sum += static_cast<double>(vi - vo);
    }
    return sum / std::max<size_t>(ws.uv.size(), 1);
}


bool validate_pose_prior_for_box(const PosePrior* prior,
                                        const cv::Rect2f& box,
                                        const CameraIntrinsics& K,
                                        cv::Matx33d& R_out,
                                        cv::Vec3d& t_out) {
    if (!prior || !prior->valid) return false;
    if (!std::isfinite(prior->rvec[0]) || !std::isfinite(prior->rvec[1]) || !std::isfinite(prior->rvec[2]) ||
        !std::isfinite(prior->tvec[0]) || !std::isfinite(prior->tvec[1]) || !std::isfinite(prior->tvec[2])) {
        return false;
    }
    if (prior->tvec[2] < 80.0 || prior->tvec[2] > 20000.0) return false;
    const cv::Matx33d R = exp_so3(prior->rvec[0], prior->rvec[1], prior->rvec[2]);
    if (!is_finite_pose(R, prior->tvec)) return false;

    const double u_p = K.fx * (prior->tvec[0] / prior->tvec[2]) + K.cx;
    const double v_p = K.fy * (prior->tvec[1] / prior->tvec[2]) + K.cy;
    const double box_cx = static_cast<double>(box.x) + 0.5 * static_cast<double>(box.width);
    const double box_cy = static_cast<double>(box.y) + 0.5 * static_cast<double>(box.height);
    const double box_scale = std::max(static_cast<double>(box.width), static_cast<double>(box.height));
    const double dist_px = std::hypot(u_p - box_cx, v_p - box_cy);
    if (dist_px > 0.85 * std::max(box_scale, 16.0) + 20.0) return false;

    R_out = R;
    t_out = prior->tvec;
    return true;
}

double prior_continuity_penalty(const cv::Matx33d& R,
                                       const cv::Vec3d& t,
                                       const cv::Matx33d& R_prior,
                                       const cv::Vec3d& t_prior,
                                       const PosePrior& prior) {
    const double r_deg = std::min(rot_err_deg(R, R_prior), 120.0);
    const double dt_mm = std::min(cv::norm(t - t_prior), 400.0);
    return std::max(0.0, prior.rot_pen_per_deg) * r_deg +
           std::max(0.0, prior.trans_pen_per_mm) * dt_mm;
}



}  // namespace pose_detail

using namespace pose_detail;

std::vector<CharTemplate> load_templates_csv(const std::string& csv_path) {
    std::ifstream ifs(csv_path);
    if (!ifs.is_open()) {
        throw std::runtime_error("Cannot open templates CSV: " + csv_path);
    }
    std::map<int, CharTemplate> bank;
    std::string line;
    while (std::getline(ifs, line)) {
        if (line.empty() || line[0] == '#') continue;
        std::stringstream ss(line);
        std::string tok;
        std::vector<std::string> cols;
        while (std::getline(ss, tok, ',')) cols.push_back(tok);
        if (cols.size() < 10) continue;

        const int cid = std::stoi(cols[0]);
        auto& tpl = bank[cid];
        tpl.cls_id = cid;
        tpl.name = cols[1];
        tpl.width_mm = std::stod(cols[2]);
        tpl.height_mm = std::stod(cols[3]);

        ModelPoint mp;
        mp.px = std::stod(cols[4]);
        mp.py = std::stod(cols[5]);
        mp.tx = std::stod(cols[6]);
        mp.ty = std::stod(cols[7]);
        mp.nx = std::stod(cols[8]);
        mp.ny = std::stod(cols[9]);
        tpl.points.push_back(mp);
    }
    std::vector<CharTemplate> out;
    for (auto& kv : bank) out.push_back(std::move(kv.second));
    return out;
}

cv::Vec3d SparseEdgePoseSolver::rvec_to_euler_yxz_deg(const cv::Vec3d& rvec) {
    const cv::Matx33d R = exp_so3(rvec[0], rvec[1], rvec[2]);
    const double yaw = rad2deg(std::asin(std::clamp(R(0, 2), -1.0, 1.0)));
    const double pitch = rad2deg(std::atan2(-R(1, 2), R(2, 2)));
    const double roll = rad2deg(std::atan2(-R(0, 1), R(0, 0)));
    return cv::Vec3d(yaw, pitch, roll);
}

std::vector<cv::Point2d> SparseEdgePoseSolver::project_points(const CharTemplate& tpl,
                                                              const cv::Vec3d& rvec,
                                                              const cv::Vec3d& tvec,
                                                              const CameraIntrinsics& K) {
    const cv::Matx33d R = exp_so3(rvec[0], rvec[1], rvec[2]);
    std::vector<cv::Point2d> out;
    out.reserve(tpl.points.size());
    for (const auto& mp : tpl.points) {
        const double X = R(0, 0) * mp.px + R(0, 1) * mp.py + tvec[0];
        const double Y = R(1, 0) * mp.px + R(1, 1) * mp.py + tvec[1];
        const double Z = std::max(R(2, 0) * mp.px + R(2, 1) * mp.py + tvec[2], 1e-6);
        out.emplace_back(K.fx * X / Z + K.cx, K.fy * Y / Z + K.cy);
    }
    return out;
}



}  // namespace tav_pose
