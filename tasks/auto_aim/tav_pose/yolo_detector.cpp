#include "tav_pose/yolo_detector.hpp"

#include <opencv2/imgproc.hpp>
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <stdexcept>

namespace tav_pose {
namespace {
constexpr int kClassOffset = 7680;
constexpr float kCrossClassIouThresh = 0.55f;

float box_iou_xyxy(float ax0, float ay0, float ax1, float ay1,
                   float bx0, float by0, float bx1, float by1) {
    const float ix0 = std::max(ax0, bx0);
    const float iy0 = std::max(ay0, by0);
    const float ix1 = std::min(ax1, bx1);
    const float iy1 = std::min(ay1, by1);
    const float iw = std::max(0.0f, ix1 - ix0);
    const float ih = std::max(0.0f, iy1 - iy0);
    const float inter = iw * ih;
    if (inter <= 0.0f) return 0.0f;
    const float area_a = std::max(0.0f, ax1 - ax0) * std::max(0.0f, ay1 - ay0);
    const float area_b = std::max(0.0f, bx1 - bx0) * std::max(0.0f, by1 - by0);
    const float uni = area_a + area_b - inter;
    return (uni > 1e-6f) ? (inter / uni) : 0.0f;
}

float rect_iou(const cv::Rect2f& a, const cv::Rect2f& b) {
    return box_iou_xyxy(a.x, a.y, a.x + a.width, a.y + a.height,
                        b.x, b.y, b.x + b.width, b.y + b.height);
}

void append_decoded_box(float x0,
                        float y0,
                        float x1,
                        float y1,
                        float score,
                        int cls_id,
                        int orig_w,
                        int orig_h,
                        float min_side,
                        std::vector<cv::Rect>& nms_boxes,
                        std::vector<cv::Rect2f>& raw_boxes,
                        std::vector<float>& scores,
                        std::vector<int>& class_ids) {
    if (!std::isfinite(x0) || !std::isfinite(y0) ||
        !std::isfinite(x1) || !std::isfinite(y1) || !std::isfinite(score)) {
        return;
    }
    x0 = std::clamp(x0, 0.0f, static_cast<float>(orig_w - 1));
    y0 = std::clamp(y0, 0.0f, static_cast<float>(orig_h - 1));
    x1 = std::clamp(x1, x0 + 1.0f, static_cast<float>(orig_w));
    y1 = std::clamp(y1, y0 + 1.0f, static_cast<float>(orig_h));
    if ((x1 - x0) < min_side || (y1 - y0) < min_side) return;

    raw_boxes.emplace_back(x0, y0, x1 - x0, y1 - y0);
    nms_boxes.emplace_back(
        static_cast<int>(std::round(x0)) + cls_id * kClassOffset,
        static_cast<int>(std::round(y0)) + cls_id * kClassOffset,
        std::max(1, static_cast<int>(std::round(x1 - x0))),
        std::max(1, static_cast<int>(std::round(y1 - y0))));
    scores.push_back(score);
    class_ids.push_back(cls_id);
}
}

YoloDetector::YoloDetector(const std::string& onnx_path,
                           std::vector<std::string> class_names,
                           int input_w,
                           int input_h,
                           float conf_thresh,
                           float nms_thresh,
                           DetInputMode input_mode,
                           InferAccelConfig accel)
    : class_names_(std::move(class_names)),
      input_w_(input_w),
      input_h_(input_h),
      conf_thresh_(conf_thresh),
      nms_thresh_(nms_thresh),
      input_mode_(input_mode) {
    auto init_cv_dnn = [&](GpuMode gpu_mode) {
        net_ = cv::dnn::readNetFromONNX(onnx_path);
        if (net_.empty()) {
            throw std::runtime_error("Failed to load ONNX model: " + onnx_path);
        }
        const auto cv_names = net_.getUnconnectedOutLayersNames();
        out_names_.assign(cv_names.begin(), cv_names.end());
        backend_status_ = configure_dnn_backend(
            net_, onnx_path, out_names_, cv::Size(input_w_, input_h_), 3, gpu_mode);
    };

    if (accel.ov_mode != OvDeviceMode::Disabled) {
        // On NVIDIA CUDA hosts without Intel GPU, let OpenCV DNN CUDA run when available.
        if (accel.ov_mode == OvDeviceMode::Auto && accel.gpu_mode != GpuMode::Off) {
            const GpuDeviceInfo hw = detect_gpu_hardware();
            if (hw.has_cuda) {
                init_cv_dnn(accel.gpu_mode);
                if (backend_status_.using_gpu) {
                    return;
                }
                net_ = cv::dnn::Net{};
                out_names_.clear();
            }
        }
        if (ov_runner_.init(onnx_path, 3, input_h_, input_w_, accel)) {
            backend_status_ = ov_runner_.status();
            return;
        }
    }

    init_cv_dnn(accel.gpu_mode);
}

YoloDetector::YoloDetector(const std::string& onnx_path,
                           std::vector<std::string> class_names,
                           int input_w,
                           int input_h,
                           float conf_thresh,
                           float nms_thresh,
                           DetInputMode input_mode,
                           GpuMode gpu_mode)
    : YoloDetector(onnx_path,
                   std::move(class_names),
                   input_w,
                   input_h,
                   conf_thresh,
                   nms_thresh,
                   input_mode,
                   InferAccelConfig{gpu_mode, OvDeviceMode::Auto, 0}) {}

YoloDetector::YoloDetector(const std::string& onnx_path,
                           std::vector<std::string> class_names,
                           int input_w,
                           int input_h,
                           float conf_thresh,
                           float nms_thresh,
                           bool use_gray_3ch,
                           GpuMode gpu_mode)
    : YoloDetector(onnx_path,
                   std::move(class_names),
                   input_w,
                   input_h,
                   conf_thresh,
                   nms_thresh,
                   use_gray_3ch ? DetInputMode::Gray3 : DetInputMode::Bgr,
                   InferAccelConfig{gpu_mode, OvDeviceMode::Auto, 0}) {}

cv::Mat YoloDetector::preprocess_joint_edge(const cv::Mat& bgr, float chroma_gain, int deadband) {
    if (bgr.empty()) return {};

    cv::Mat bgr3;
    if (bgr.channels() == 1) {
        cv::cvtColor(bgr, bgr3, cv::COLOR_GRAY2BGR);
    } else if (bgr.channels() == 4) {
        cv::cvtColor(bgr, bgr3, cv::COLOR_BGRA2BGR);
    } else {
        bgr3 = bgr;
    }

    cv::Mat ch_b, ch_r, gray;
    cv::extractChannel(bgr3, ch_b, 0);
    cv::extractChannel(bgr3, ch_r, 2);
    cv::cvtColor(bgr3, gray, cv::COLOR_BGR2GRAY);

    cv::Mat rb_raw;
    cv::subtract(ch_r, ch_b, rb_raw, cv::noArray(), CV_16S);

    // Estimate per-frame white-balance (R - B) cast via 16x16 strided median.
    std::vector<int16_t> samples;
    samples.reserve((rb_raw.rows / 16 + 1) * (rb_raw.cols / 16 + 1));
    for (int y = 0; y < rb_raw.rows; y += 16) {
        const int16_t* row = rb_raw.ptr<int16_t>(y);
        for (int x = 0; x < rb_raw.cols; x += 16) {
            samples.push_back(row[x]);
        }
    }
    int16_t wb_bias = 0;
    if (!samples.empty()) {
        const size_t mid = samples.size() / 2;
        std::nth_element(samples.begin(), samples.begin() + static_cast<std::ptrdiff_t>(mid), samples.end());
        if (samples.size() % 2 == 1) {
            wb_bias = samples[mid];
        } else {
            const int16_t hi = samples[mid];
            std::nth_element(samples.begin(), samples.begin() + static_cast<std::ptrdiff_t>(mid - 1), samples.begin() + static_cast<std::ptrdiff_t>(mid));
            wb_bias = static_cast<int16_t>((static_cast<int>(samples[mid - 1]) + static_cast<int>(hi)) / 2);
        }
    }

    const int db = std::max(0, deadband);
    cv::Mat pos, neg, rb_soft;
    cv::subtract(rb_raw, cv::Scalar(static_cast<double>(wb_bias + db)), pos);
    cv::max(pos, 0.0, pos);
    cv::subtract(rb_raw, cv::Scalar(static_cast<double>(wb_bias - db)), neg);
    cv::min(neg, 0.0, neg);
    cv::add(pos, neg, rb_soft);

    cv::Mat c_signed;
    cv::convertScaleAbs(rb_soft, c_signed, 0.55 * static_cast<double>(chroma_gain), 128.0);

    cv::Mat gx_y, gy_y, ax_y, ay_y, ey;
    cv::Sobel(gray, gx_y, CV_16S, 1, 0, 3);
    cv::Sobel(gray, gy_y, CV_16S, 0, 1, 3);
    cv::convertScaleAbs(gx_y, ax_y, 0.25);
    cv::convertScaleAbs(gy_y, ay_y, 0.25);
    cv::add(ax_y, ay_y, ey);

    cv::Mat gx_c, gy_c, ax_c, ay_c, ec, e_joint;
    cv::Sobel(rb_soft, gx_c, CV_16S, 1, 0, 3);
    cv::Sobel(rb_soft, gy_c, CV_16S, 0, 1, 3);
    cv::convertScaleAbs(gx_c, ax_c, 0.30 * static_cast<double>(chroma_gain));
    cv::convertScaleAbs(gy_c, ay_c, 0.30 * static_cast<double>(chroma_gain));
    cv::add(ax_c, ay_c, ec);
    cv::max(ey, ec, e_joint);

    cv::Mat merged;
    cv::merge(std::vector<cv::Mat>{gray, c_signed, e_joint}, merged);
    return merged;
}

void YoloDetector::decode_yolov8(const cv::Mat& out_raw,
                                 int orig_w,
                                 int orig_h,
                                 float scale,
                                 int left,
                                 int top,
                                 std::vector<cv::Rect>& nms_boxes,
                                 std::vector<cv::Rect2f>& raw_boxes,
                                 std::vector<float>& scores,
                                 std::vector<int>& class_ids) const {
    cv::Mat out = out_raw.isContinuous() ? out_raw : out_raw.clone();
    if (out.depth() != CV_32F) out.convertTo(out, CV_32F);
    if (out.dims != 3 || out.size[0] != 1 || out.size[1] < 5) {
        throw std::runtime_error("Unexpected YOLOv8 ONNX output tensor shape");
    }
    const int channels = out.size[1];
    const int num_anchors = out.size[2];
    const int nc = channels - 4;
    const float* data = out.ptr<float>();

    for (int i = 0; i < num_anchors; ++i) {
        int best_cls = 0;
        float best_score = data[4 * num_anchors + i];
        for (int c = 1; c < nc; ++c) {
            const float s = data[(4 + c) * num_anchors + i];
            if (s > best_score) {
                best_score = s;
                best_cls = c;
            }
        }
        if (!std::isfinite(best_score) || best_score < conf_thresh_) continue;

        const float cx = data[0 * num_anchors + i];
        const float cy = data[1 * num_anchors + i];
        const float bw = data[2 * num_anchors + i];
        const float bh = data[3 * num_anchors + i];

        const float x0 = (cx - 0.5f * bw - static_cast<float>(left)) / scale;
        const float y0 = (cy - 0.5f * bh - static_cast<float>(top)) / scale;
        const float x1 = (cx + 0.5f * bw - static_cast<float>(left)) / scale;
        const float y1 = (cy + 0.5f * bh - static_cast<float>(top)) / scale;
        append_decoded_box(x0, y0, x1, y1, best_score, best_cls,
                           orig_w, orig_h, 1.0f,
                           nms_boxes, raw_boxes, scores, class_ids);
    }
}

void YoloDetector::decode_ifl_net(const std::vector<cv::Mat>& outs,
                                  int orig_w,
                                  int orig_h,
                                  float scale,
                                  int left,
                                  int top,
                                  std::vector<cv::Rect>& nms_boxes,
                                  std::vector<cv::Rect2f>& raw_boxes,
                                  std::vector<float>& scores,
                                  std::vector<int>& class_ids) const {
    const int nc = static_cast<int>(class_names_.size());
    std::vector<cv::Mat> hm_list, rg_list;
    for (const auto& m : outs) {
        if (m.dims != 4 || m.size[0] != 1) continue;
        cv::Mat mc = m.isContinuous() ? m : m.clone();
        if (mc.depth() != CV_32F) mc.convertTo(mc, CV_32F);
        if (mc.size[1] == nc && nc != 4) {
            hm_list.push_back(mc);
        } else if (mc.size[1] == 4) {
            rg_list.push_back(mc);
        }
    }
    if (hm_list.empty() || rg_list.empty()) {
        throw std::runtime_error("Unexpected IFL-Net ONNX output tensor shapes");
    }

    static const cv::Mat kernel = cv::getStructuringElement(cv::MORPH_RECT, cv::Size(3, 3));

    for (const auto& hm : hm_list) {
        const int H = hm.size[2];
        const int W = hm.size[3];
        if (H <= 0 || W <= 0) continue;
        const cv::Mat* rg_match = nullptr;
        for (const auto& rg : rg_list) {
            if (rg.size[2] == H && rg.size[3] == W) {
                rg_match = &rg;
                break;
            }
        }
        if (!rg_match) continue;

        const float stride = static_cast<float>(input_w_) / static_cast<float>(W);
        const int HW = H * W;
        const float* hm_ptr = hm.ptr<float>();
        const float* rg_ptr = rg_match->ptr<float>();

        for (int c = 0; c < nc; ++c) {
            cv::Mat hm_c(H, W, CV_32FC1, const_cast<float*>(hm_ptr + c * HW));
            double max_val = 0.0;
            cv::minMaxLoc(hm_c, nullptr, &max_val);
            if (max_val < static_cast<double>(conf_thresh_)) continue;

            cv::Mat dilated;
            cv::dilate(hm_c, dilated, kernel, cv::Point(-1, -1), 1, cv::BORDER_CONSTANT, cv::Scalar(0.0));

            for (int y = 0; y < H; ++y) {
                const float* hrow = hm_c.ptr<float>(y);
                const float* drow = dilated.ptr<float>(y);
                for (int x = 0; x < W; ++x) {
                    const float sc = hrow[x];
                    if (sc < conf_thresh_ || sc < drow[x] - 1e-7f) continue;

                    const int idx = y * W + x;
                    const float l = rg_ptr[0 * HW + idx];
                    const float t = rg_ptr[1 * HW + idx];
                    const float r = rg_ptr[2 * HW + idx];
                    const float b = rg_ptr[3 * HW + idx];

                    const float cx = (static_cast<float>(x) + 0.5f) * stride;
                    const float cy = (static_cast<float>(y) + 0.5f) * stride;
                    const float x0_p = (cx - l - static_cast<float>(left)) / scale;
                    const float y0_p = (cy - t - static_cast<float>(top)) / scale;
                    const float x1_p = (cx + r - static_cast<float>(left)) / scale;
                    const float y1_p = (cy + b - static_cast<float>(top)) / scale;

                    // Unbiased 3x3 local heatmap-weighted box fusion (suppresses stride-grid quantization jitter
                    // when the target center straddles adjacent anchor cells, while keeping IoU>=0.50 gating).
                    const float w0 = sc * sc;
                    float w_sum = w0;
                    float fx0 = x0_p * w0;
                    float fy0 = y0_p * w0;
                    float fx1 = x1_p * w0;
                    float fy1 = y1_p * w0;
                    const float nb_min_sc = std::max(0.35f * sc, 0.25f * conf_thresh_);
                    for (int dy = -1; dy <= 1; ++dy) {
                        const int ny = y + dy;
                        if (ny < 0 || ny >= H) continue;
                        const float* nhrow = hm_c.ptr<float>(ny);
                        for (int dx = -1; dx <= 1; ++dx) {
                            if (dx == 0 && dy == 0) continue;
                            const int nx = x + dx;
                            if (nx < 0 || nx >= W) continue;
                            const float nsc = nhrow[nx];
                            if (nsc < nb_min_sc) continue;
                            const int nidx = ny * W + nx;
                            const float ncx = (static_cast<float>(nx) + 0.5f) * stride;
                            const float ncy = (static_cast<float>(ny) + 0.5f) * stride;
                            const float nx0 = (ncx - rg_ptr[0 * HW + nidx] - static_cast<float>(left)) / scale;
                            const float ny0 = (ncy - rg_ptr[1 * HW + nidx] - static_cast<float>(top)) / scale;
                            const float nx1 = (ncx + rg_ptr[2 * HW + nidx] - static_cast<float>(left)) / scale;
                            const float ny1 = (ncy + rg_ptr[3 * HW + nidx] - static_cast<float>(top)) / scale;
                            if (box_iou_xyxy(x0_p, y0_p, x1_p, y1_p, nx0, ny0, nx1, ny1) < 0.50f) continue;
                            const float nw = nsc * nsc;
                            w_sum += nw;
                            fx0 += nx0 * nw;
                            fy0 += ny0 * nw;
                            fx1 += nx1 * nw;
                            fy1 += ny1 * nw;
                        }
                    }
                    const float inv_w = 1.0f / std::max(w_sum, 1e-12f);
                    append_decoded_box(fx0 * inv_w, fy0 * inv_w, fx1 * inv_w, fy1 * inv_w, sc, c,
                                       orig_w, orig_h, 4.0f,
                                       nms_boxes, raw_boxes, scores, class_ids);
                }
            }
        }
    }
}

std::vector<Detection> YoloDetector::detect(const cv::Mat& bgr) const {
    if (bgr.empty()) return {};

    cv::Mat src;
    if (input_mode_ == DetInputMode::Gray3) {
        cv::Mat gray;
        if (bgr.channels() == 3) {
            cv::cvtColor(bgr, gray, cv::COLOR_BGR2GRAY);
        } else {
            gray = bgr;
        }
        cv::cvtColor(gray, src, cv::COLOR_GRAY2BGR);
    } else if (bgr.channels() == 1) {
        cv::cvtColor(bgr, src, cv::COLOR_GRAY2BGR);
    } else {
        src = bgr;
    }

    const int orig_w = src.cols;
    const int orig_h = src.rows;
    float scale = 1.0f;
    int left = 0;
    int top = 0;
    cv::Mat canvas;

    if (orig_w == input_w_ && orig_h == input_h_) {
        canvas = src;
    } else {
        scale = std::min(static_cast<float>(input_w_) / orig_w,
                         static_cast<float>(input_h_) / orig_h);
        const int nw = std::max(1, static_cast<int>(std::round(orig_w * scale)));
        const int nh = std::max(1, static_cast<int>(std::round(orig_h * scale)));

        const double pad_w = (input_w_ - nw) * 0.5;
        const double pad_h = (input_h_ - nh) * 0.5;
        top = std::max(0, static_cast<int>(std::round(pad_h - 0.1)));
        left = std::max(0, static_cast<int>(std::round(pad_w - 0.1)));
        const int bottom = std::max(0, input_h_ - nh - top);
        const int right = std::max(0, input_w_ - nw - left);

        cv::Mat resized;
        const int interp = (nw < orig_w || nh < orig_h) ? cv::INTER_AREA : cv::INTER_LINEAR;
        cv::resize(src, resized, cv::Size(nw, nh), 0, 0, interp);
        cv::copyMakeBorder(resized, canvas, top, bottom, left, right,
                           cv::BORDER_CONSTANT, cv::Scalar(114, 114, 114));
    }

    if (input_mode_ == DetInputMode::JointEdge) {
        canvas = preprocess_joint_edge(canvas);
    }

    std::vector<cv::Mat> outs;
    if (ov_runner_.loaded()) {
        if (!ov_runner_.infer_canvas_u8(canvas, outs)) {
            return {};
        }
    } else {
        cv::Mat blob = cv::dnn::blobFromImage(
            canvas, 1.0 / 255.0, cv::Size(input_w_, input_h_), cv::Scalar(), true, false, CV_32F);
        std::lock_guard<std::mutex> lock(dnn_mu_);
        net_.setInput(blob);
        if (out_names_.empty()) {
            outs.push_back(net_.forward());
        } else {
            net_.forward(outs, out_names_);
        }
    }

    std::vector<cv::Rect> nms_boxes;
    std::vector<cv::Rect2f> raw_boxes;
    std::vector<float> scores;
    std::vector<int> class_ids;

    if (outs.size() == 1 && outs[0].dims == 3) {
        decode_yolov8(outs[0], orig_w, orig_h, scale, left, top,
                      nms_boxes, raw_boxes, scores, class_ids);
    } else {
        decode_ifl_net(outs, orig_w, orig_h, scale, left, top,
                       nms_boxes, raw_boxes, scores, class_ids);
    }

    std::vector<int> keep;
    if (!nms_boxes.empty()) {
        cv::dnn::NMSBoxes(nms_boxes, scores, conf_thresh_, nms_thresh_, keep);
    }

    std::vector<Detection> detections;
    detections.reserve(keep.size());
    for (int idx : keep) {
        Detection det;
        det.box = raw_boxes[idx];
        det.cls_id = class_ids[idx];
        det.cls_name = (det.cls_id >= 0 && det.cls_id < static_cast<int>(class_names_.size()))
                           ? class_names_[det.cls_id]
                           : std::to_string(det.cls_id);
        det.conf = scores[idx];
        detections.push_back(std::move(det));
    }
    std::sort(detections.begin(), detections.end(),
              [](const Detection& a, const Detection& b) { return a.conf > b.conf; });

    // Class-agnostic cross-class NMS: prevent same armor plate from firing multiple classes
    // (e.g. '1' vs '3' vs 'sentary') with conflicting physical template widths.
    if (detections.size() > 1) {
        std::vector<Detection> filtered;
        filtered.reserve(detections.size());
        for (const auto& cand : detections) {
            bool suppressed = false;
            for (const auto& kept : filtered) {
                if (rect_iou(cand.box, kept.box) > kCrossClassIouThresh) {
                    suppressed = true;
                    break;
                }
            }
            if (!suppressed) {
                filtered.push_back(cand);
            }
        }
        detections.swap(filtered);
    }

    if (detections.size() > 32) {
        detections.resize(32);
    }
    return detections;
}

}  // namespace tav_pose
