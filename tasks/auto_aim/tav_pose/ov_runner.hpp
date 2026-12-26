#pragma once

#include "tav_pose/gpu_accel.hpp"

#include <opencv2/core.hpp>

#include <memory>
#include <string>
#include <vector>

namespace tav_pose {

/// Thread-safe PIMPL wrapper around Intel OpenVINO Runtime (`ov::CompiledModel`).
/// Compiles to a clean no-op stub returning `false` when `TAV_WITH_OPENVINO == 0`.
class OvModelRunner {
public:
    OvModelRunner();
    ~OvModelRunner();
    OvModelRunner(const OvModelRunner&) = delete;
    OvModelRunner& operator=(const OvModelRunner&) = delete;

    bool loaded() const noexcept;
    const DnnBackendStatus& status() const noexcept;

    /// Load `onnx_path`, benchmark/select device per `accel`, and allocate an `ov::InferRequest`.
    /// Validates static or reshapes dynamic 4D NCHW input `[1, expected_c, expected_h, expected_w]`.
    bool init(const std::string& onnx_path,
              int expected_c,
              int expected_h,
              int expected_w,
              const InferAccelConfig& accel);

    /// Infer from 3-channel uint8 BGR canvas (`H == expected_h`, `W == expected_w`),
    /// performing BGR->RGB swap and 1/255 scaling directly into the input tensor.
    bool infer_canvas_u8(const cv::Mat& canvas_bgr_u8, std::vector<cv::Mat>& outs) const;

    /// Infer from a pre-normalized NCHW float32 tensor (`total() == expected_c*expected_h*expected_w`).
    bool infer_blob_f32(const cv::Mat& blob_f32, std::vector<cv::Mat>& outs) const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace tav_pose

