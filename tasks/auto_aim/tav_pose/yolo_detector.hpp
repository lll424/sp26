#pragma once

#include "tav_pose/gpu_accel.hpp"
#include "tav_pose/ov_runner.hpp"
#include "tav_pose/types.hpp"
#include <opencv2/dnn.hpp>
#include <mutex>
#include <string>
#include <vector>

namespace tav_pose {

/// Input preprocessing mode for YoloDetector.
enum class DetInputMode {
    Bgr = 0,        ///< Raw 3-channel BGR input
    Gray3 = 1,      ///< Replicated 3-channel grayscale [Gray, Gray, Gray]
    JointEdge = 2,  ///< 3-channel [Gray, C_wb_soft, E_joint] chromaticity + joint edge input
};

/// Unified ONNX detector supporting both YOLOv8 (3D tensor) and IFL-Net anchor-free (multi-scale 4D heads).
class YoloDetector {
public:
    YoloDetector(const std::string& onnx_path,
                 std::vector<std::string> class_names,
                 int input_w = 448,
                 int input_h = 336,
                 float conf_thresh = 0.45f,
                 float nms_thresh = 0.45f,
                 DetInputMode input_mode = DetInputMode::JointEdge,
                 InferAccelConfig accel = InferAccelConfig{});

    YoloDetector(const std::string& onnx_path,
                 std::vector<std::string> class_names,
                 int input_w,
                 int input_h,
                 float conf_thresh,
                 float nms_thresh,
                 DetInputMode input_mode,
                 GpuMode gpu_mode);

    YoloDetector(const std::string& onnx_path,
                 std::vector<std::string> class_names,
                 int input_w,
                 int input_h,
                 float conf_thresh,
                 float nms_thresh,
                 bool use_gray_3ch,
                 GpuMode gpu_mode = GpuMode::Auto);

    /// Build 3-channel [Gray, C_wb_soft, E_joint] representation matching training preprocessing.
    static cv::Mat preprocess_joint_edge(const cv::Mat& bgr, float chroma_gain = 1.6f, int deadband = 18);

    std::vector<Detection> detect(const cv::Mat& bgr) const;

    int input_width() const { return input_w_; }
    int input_height() const { return input_h_; }
    const DnnBackendStatus& backend_status() const { return backend_status_; }

private:
    void decode_yolov8(const cv::Mat& out_raw,
                       int orig_w,
                       int orig_h,
                       float scale,
                       int left,
                       int top,
                       std::vector<cv::Rect>& nms_boxes,
                       std::vector<cv::Rect2f>& raw_boxes,
                       std::vector<float>& scores,
                       std::vector<int>& class_ids) const;

    void decode_ifl_net(const std::vector<cv::Mat>& outs,
                        int orig_w,
                        int orig_h,
                        float scale,
                        int left,
                        int top,
                        std::vector<cv::Rect>& nms_boxes,
                        std::vector<cv::Rect2f>& raw_boxes,
                        std::vector<float>& scores,
                        std::vector<int>& class_ids) const;

    mutable OvModelRunner ov_runner_;
    mutable cv::dnn::Net net_;
    mutable std::mutex dnn_mu_;
    std::vector<std::string> out_names_;
    std::vector<std::string> class_names_;
    int input_w_;
    int input_h_;
    float conf_thresh_;
    float nms_thresh_;
    DetInputMode input_mode_;
    DnnBackendStatus backend_status_;
};

}  // namespace tav_pose
