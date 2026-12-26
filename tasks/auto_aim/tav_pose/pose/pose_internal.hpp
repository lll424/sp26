#pragma once

#include "tav_pose/sparse_edge_pose.hpp"

#include <opencv2/calib3d.hpp>
#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <limits>
#include <vector>

namespace tav_pose {
namespace pose_detail {

constexpr double kPi = 3.14159265358979323846;

inline double deg2rad(double deg) { return deg * (kPi / 180.0); }
inline double rad2deg(double rad) { return rad * (180.0 / kPi); }

inline cv::Matx33d exp_so3(double wx, double wy, double wz) {
    // Closed-form SO(3) Rodrigues exponential map without cv::Mat allocations.
    const double th2 = wx * wx + wy * wy + wz * wz;
    double c1, c2;
    if (th2 < 1e-8) {
        c1 = 1.0 - th2 * (1.0 / 6.0);
        c2 = 0.5 - th2 * (1.0 / 24.0);
    } else {
        const double th = std::sqrt(th2);
        c1 = std::sin(th) / th;
        c2 = (1.0 - std::cos(th)) / th2;
    }
    return cv::Matx33d(
        1.0 - c2 * (wy * wy + wz * wz), -c1 * wz + c2 * wx * wy,        c1 * wy + c2 * wx * wz,
        c1 * wz + c2 * wx * wy,         1.0 - c2 * (wx * wx + wz * wz), -c1 * wx + c2 * wy * wz,
        -c1 * wy + c2 * wx * wz,        c1 * wx + c2 * wy * wz,         1.0 - c2 * (wx * wx + wy * wy));
}

inline double mat_yaw_deg(const cv::Matx33d& R) {
    return rad2deg(std::asin(std::clamp(R(0, 2), -1.0, 1.0)));
}

inline double est_pixel_step(const cv::Vec6d& dx, double r_mm, double tz, const CameraIntrinsics& K) {
    const double f = 0.5 * (K.fx + K.fy);
    const double inv_z = 1.0 / std::max(std::abs(tz), 1e-3);
    const double w_norm = std::sqrt(dx[0] * dx[0] + dx[1] * dx[1] + dx[2] * dx[2]);
    const double rot_px = w_norm * f * r_mm * inv_z;
    const double trans_xy_px = (std::abs(dx[3]) * K.fx + std::abs(dx[4]) * K.fy) * inv_z;
    const double trans_z_px = std::abs(dx[5]) * f * r_mm * (inv_z * inv_z);
    return rot_px + trans_xy_px + trans_z_px;
}


inline bool is_finite_pose(const cv::Matx33d& R, const cv::Vec3d& t) {
    for (int r = 0; r < 3; ++r) {
        if (!std::isfinite(t[r])) return false;
        for (int c = 0; c < 3; ++c) {
            if (!std::isfinite(R(r, c))) return false;
        }
    }
    return t[2] > 1.0;
}

inline cv::Mat ensure_gray_u8(const cv::Mat& src) {
    if (src.channels() == 1 && src.depth() == CV_8U) return src;
    cv::Mat gray1;
    if (src.channels() == 3) {
        cv::cvtColor(src, gray1, cv::COLOR_BGR2GRAY);
        if (gray1.depth() != CV_8U) gray1.convertTo(gray1, CV_8U);
    } else {
        src.convertTo(gray1, CV_8U);
    }
    return gray1;
}

inline float sample_bilinear_f32(const cv::Mat& img, float x, float y) {
    if (!std::isfinite(x) || !std::isfinite(y) || img.empty()) return 0.0f;
    const int w = img.cols;
    const int h = img.rows;
    const float xc = std::clamp(x, 0.0f, static_cast<float>(w - 1));
    const float yc = std::clamp(y, 0.0f, static_cast<float>(h - 1));
    const int x0 = static_cast<int>(std::floor(xc));
    const int y0 = static_cast<int>(std::floor(yc));
    const int x1 = std::min(x0 + 1, w - 1);
    const int y1 = std::min(y0 + 1, h - 1);
    const float fx = xc - x0;
    const float fy = yc - y0;

    const float* r0 = img.ptr<float>(y0);
    const float* r1 = img.ptr<float>(y1);
    const float v0 = r0[x0] * (1.0f - fx) + r0[x1] * fx;
    const float v1 = r1[x0] * (1.0f - fx) + r1[x1] * fx;
    return v0 * (1.0f - fy) + v1 * fy;
}

inline float sample_bilinear_u8_masked(const cv::Mat& raw_u8,
                                       float x,
                                       float y,
                                       bool mask_led,
                                       int ix0,
                                       int iy0,
                                       int ix1,
                                       int iy1,
                                       float led_thr,
                                       float bg_med) {
    if (!std::isfinite(x) || !std::isfinite(y) || raw_u8.empty()) return 0.0f;
    const int w = raw_u8.cols;
    const int h = raw_u8.rows;
    const float xc = std::clamp(x, 0.0f, static_cast<float>(w - 1));
    const float yc = std::clamp(y, 0.0f, static_cast<float>(h - 1));
    const int x0 = static_cast<int>(std::floor(xc));
    const int y0 = static_cast<int>(std::floor(yc));
    const int x1 = std::min(x0 + 1, w - 1);
    const int y1 = std::min(y0 + 1, h - 1);
    const float fx = xc - x0;
    const float fy = yc - y0;

    const uchar* r0 = raw_u8.ptr<uchar>(y0);
    const uchar* r1 = raw_u8.ptr<uchar>(y1);
    const float v0 = static_cast<float>(r0[x0]) * (1.0f - fx) + static_cast<float>(r0[x1]) * fx;
    const float v1 = static_cast<float>(r1[x0]) * (1.0f - fx) + static_cast<float>(r1[x1]) * fx;
    float v = v0 * (1.0f - fy) + v1 * fy;
    if (mask_led &&
        (x < static_cast<float>(ix0) || x >= static_cast<float>(ix1) ||
         y < static_cast<float>(iy0) || y >= static_cast<float>(iy1)) &&
        v > led_thr) {
        v = bg_med;
    }
    return v;
}


struct EdgeSearchScratch {
    std::vector<float> v;
    std::vector<float> ext_v;
    std::vector<float> dmins;
    std::vector<float> neg_dmins;
    std::vector<float> all_d;
    std::vector<double> off;
    std::vector<uint8_t> valid;
    int n_valid = 0;
};

struct EdgeImgSource {
    const cv::Mat* gs_f32 = nullptr;
    const cv::Mat* raw_u8 = nullptr;
    bool mask_led = false;
    int ix0 = 0;
    int iy0 = 0;
    int ix1 = 0;
    int iy1 = 0;
    float led_thr = 0.0f;
    float bg_med = 0.0f;

    static EdgeImgSource from_blur(const cv::Mat& gs) {
        EdgeImgSource s;
        s.gs_f32 = &gs;
        return s;
    }
};

struct SolverWorkspace {
    std::vector<cv::Point2d> uv;
    std::vector<cv::Point2d> n_img;
    std::vector<cv::Vec3d> pr;
    std::vector<double> X, Y, iz;
    std::vector<double> ds, gxs, gys;
    std::vector<double> abs_e;
    EdgeSearchScratch es;

    void reserve(size_t n) {
        uv.resize(n);
        n_img.resize(n);
        pr.resize(n);
        X.resize(n);
        Y.resize(n);
        iz.resize(n);
        ds.resize(n);
        gxs.resize(n);
        gys.resize(n);
        abs_e.reserve(n);
    }
};


struct SeedHyp {
    double score;
    cv::Matx33d R;
    int yaw_deg;
};

struct ChamferCand {
    double dt_score;
    cv::Matx33d R;
    cv::Vec3d t;
};

struct RefinedCand {
    cv::Matx33d R;
    cv::Vec3d t;
    double score;
    double phot;
    double med;
    double frac;
};



// Math & image utilities (pose_math.cpp)
cv::Matx33d euler_yxz_mat(double yaw_deg, double pitch_deg, double roll_deg);
cv::Vec3d mat_to_rvec(const cv::Matx33d& R);
void sample_chamfer_triplet(const cv::Mat& dt, const cv::Mat& dtx, const cv::Mat& dty,
                            float x, float y, double& d_out, double& gx_out, double& gy_out);
double rot_err_deg(const cv::Matx33d& R1, const cv::Matx33d& R2);
void compute_hist_percentiles_u8(const cv::Mat& core, double& p50, double& p95);
double pca_roll_deg(const std::vector<cv::Point2d>& pts);
bool solve_6x6(const cv::Matx66d& H, const cv::Vec6d& g, cv::Vec6d& dx);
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
                                 double bg_med);
void linear_quantile_range(std::vector<float>& vals, double q_lo, double q_hi,
                           float& out_lo, float& out_hi);
double boundary_phot_contrast(const cv::Mat& gs,
                                const CharTemplate& tpl,
                                const cv::Matx33d& R,
                                const cv::Vec3d& t,
                                const CameraIntrinsics& K,
                                SolverWorkspace& ws);
bool validate_pose_prior_for_box(const PosePrior* prior, const cv::Rect2f& box,
                                 const CameraIntrinsics& K, cv::Matx33d& R_out, cv::Vec3d& t_out);
double prior_continuity_penalty(const cv::Matx33d& R, const cv::Vec3d& t,
                                const cv::Matx33d& R_prior, const cv::Vec3d& t_prior,
                                const PosePrior& prior);

// Edge & Chamfer Lie-algebra optimizer (edge_optimizer.cpp)
void edge_search_src(const EdgeImgSource& src,
                     const std::vector<cv::Point2d>& pts_img,
                     const std::vector<cv::Point2d>& n_img,
                     int rad,
                     EdgeSearchScratch& sc,
                     double* out_phot = nullptr);
void project_points_chamfer(const CharTemplate& tpl, const cv::Matx33d& R, const cv::Vec3d& t,
                            const CameraIntrinsics& K, SolverWorkspace& ws);
void project_points_and_normals(const CharTemplate& tpl, const cv::Matx33d& R, const cv::Vec3d& t,
                                const CameraIntrinsics& K, SolverWorkspace& ws,
                                bool need_jac_state);
bool apply_lie_step(cv::Matx33d& R, cv::Vec3d& t, const cv::Vec6d& dx);
double refine_chamfer_gated(const cv::Mat& dt,
                            const cv::Mat& dtx,
                            const cv::Mat& dty,
                            cv::Matx33d& R,
                            cv::Vec3d& t,
                            const CharTemplate& tpl,
                            const CameraIntrinsics& K,
                            SolverWorkspace& ws,
                            double r_mm,
                            int iters = 5,
                            double gate = 8.0,
                            double huber = 3.0);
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
                      double huber = 1.5);
void eval_edge_residual_and_phot(const EdgeImgSource& src,
                                 const cv::Matx33d& R,
                                 const cv::Vec3d& t,
                                 const CharTemplate& tpl,
                                 const CameraIntrinsics& K,
                                 int rad,
                                 SolverWorkspace& ws,
                                 double& out_med,
                                 double& out_frac,
                                 double& out_phot);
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
                               int eval_rad = 4);

}  // namespace pose_detail
}  // namespace tav_pose
