#include "tav_pose/ov_runner.hpp"

#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <mutex>

#if defined(TAV_WITH_OPENVINO) && TAV_WITH_OPENVINO
#include <openvino/openvino.hpp>
#endif

namespace tav_pose {

#if defined(TAV_WITH_OPENVINO) && TAV_WITH_OPENVINO
namespace {

ov::Core& shared_ov_core() {
    static ov::Core core;
    static std::once_flag cache_once;
    std::call_once(cache_once, [&]() {
        try {
            const char* home = std::getenv("HOME");
            std::filesystem::path cache_dir =
                (home && *home) ? (std::filesystem::path(home) / ".cache" / "openvino")
                                : std::filesystem::path("logs/ov_cache");
            std::error_code ec;
            std::filesystem::create_directories(cache_dir, ec);
            if (!ec) {
                core.set_property(ov::cache_dir(cache_dir.string()));
            }
        } catch (...) {
        }
    });
    return core;
}

std::string find_ov_gpu_device(ov::Core& core) {
    try {
        const auto devs = core.get_available_devices();
        for (const auto& d : devs) {
            if (d == "GPU") return d;
        }
        for (const auto& d : devs) {
            if (d.rfind("GPU.", 0) == 0) return d;
        }
    } catch (...) {
    }
    return {};
}

std::string query_ov_device_name(ov::Core& core, const std::string& dev) {
    try {
        return core.get_property(dev, ov::device::full_name);
    } catch (...) {
        return dev;
    }
}

ov::AnyMap make_compile_props(const std::string& dev, int cpu_threads) {
    ov::AnyMap props;
    props.emplace(ov::hint::performance_mode(ov::hint::PerformanceMode::LATENCY));
    if (cpu_threads > 0 && (dev == "CPU" || dev.rfind("AUTO", 0) == 0)) {
        props.emplace(ov::inference_num_threads(cpu_threads));
    }
    return props;
}

double bench_ov_median_ms(ov::InferRequest& req, int warmup_iters, int bench_iters) {
    try {
        ov::Tensor in_t = req.get_input_tensor(0);
        if (in_t.get_element_type() != ov::element::f32) return -1.0;
        float* ptr = in_t.data<float>();
        std::fill(ptr, ptr + in_t.get_size(), 0.0f);

        for (int i = 0; i < warmup_iters; ++i) {
            req.infer();
        }
        std::vector<double> ts;
        ts.reserve(static_cast<size_t>(bench_iters));
        for (int i = 0; i < bench_iters; ++i) {
            const auto t0 = std::chrono::steady_clock::now();
            req.infer();
            const auto t1 = std::chrono::steady_clock::now();
            ts.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
        }
        std::sort(ts.begin(), ts.end());
        return ts[ts.size() / 2];
    } catch (...) {
        return -1.0;
    }
}

bool try_compile_bench(ov::Core& core,
                       const std::shared_ptr<ov::Model>& model,
                       const std::string& dev,
                       int cpu_threads,
                       ov::CompiledModel& compiled_out,
                       ov::InferRequest& req_out,
                       double& median_ms_out) {
    try {
        ov::CompiledModel cm = core.compile_model(model, dev, make_compile_props(dev, cpu_threads));
        ov::InferRequest rq = cm.create_infer_request();
        const double ms = bench_ov_median_ms(rq, 2, 5);
        if (ms <= 0.0) return false;
        compiled_out = std::move(cm);
        req_out = std::move(rq);
        median_ms_out = ms;
        return true;
    } catch (...) {
        return false;
    }
}

bool extract_outputs(ov::InferRequest& req, size_t n_outs, std::vector<cv::Mat>& outs) {
    outs.clear();
    outs.reserve(n_outs);
    for (size_t i = 0; i < n_outs; ++i) {
        const ov::Tensor t = req.get_output_tensor(i);
        const ov::Shape sh = t.get_shape();
        if (sh.empty()) return false;
        std::vector<int> dims;
        dims.reserve(sh.size());
        for (size_t d : sh) {
            dims.push_back(static_cast<int>(d));
        }
        cv::Mat mat(static_cast<int>(dims.size()), dims.data(), CV_32F);
        const size_t n_elems = t.get_size();
        if (t.get_element_type() == ov::element::f32) {
            std::memcpy(mat.data, t.data<const float>(), n_elems * sizeof(float));
        } else if (t.get_element_type() == ov::element::f16) {
            const ov::float16* src = t.data<const ov::float16>();
            float* dst = mat.ptr<float>();
            for (size_t k = 0; k < n_elems; ++k) {
                dst[k] = static_cast<float>(src[k]);
            }
        } else {
            return false;
        }
        outs.push_back(std::move(mat));
    }
    return !outs.empty();
}

}  // namespace
#endif

struct OvModelRunner::Impl {
    bool loaded = false;
    int expected_c = 0;
    int expected_h = 0;
    int expected_w = 0;
    size_t num_outputs = 0;
    DnnBackendStatus status;
#if defined(TAV_WITH_OPENVINO) && TAV_WITH_OPENVINO
    ov::CompiledModel compiled_model;
    mutable ov::InferRequest infer_request;
    mutable std::mutex mu;
#endif
};

OvModelRunner::OvModelRunner() : impl_(std::make_unique<Impl>()) {}
OvModelRunner::~OvModelRunner() = default;

bool OvModelRunner::loaded() const noexcept { return impl_->loaded; }
const DnnBackendStatus& OvModelRunner::status() const noexcept { return impl_->status; }

bool OvModelRunner::init(const std::string& onnx_path,
                         int expected_c,
                         int expected_h,
                         int expected_w,
                         const InferAccelConfig& accel) {
    impl_->loaded = false;
    impl_->status = DnnBackendStatus{};
    impl_->expected_c = expected_c;
    impl_->expected_h = expected_h;
    impl_->expected_w = expected_w;

    if (accel.ov_mode == OvDeviceMode::Disabled) {
        return false;
    }

#if defined(TAV_WITH_OPENVINO) && TAV_WITH_OPENVINO
    try {
        ov::Core& core = shared_ov_core();
        std::shared_ptr<ov::Model> model = core.read_model(onnx_path);
        if (!model || model->inputs().empty() || model->outputs().empty()) {
            return false;
        }

        const ov::PartialShape psh = model->input(0).get_partial_shape();
        if (psh.is_dynamic()) {
            model->reshape(ov::PartialShape{1, expected_c, expected_h, expected_w});
        } else {
            const ov::Shape sh = model->input(0).get_shape();
            if (sh.size() != 4 ||
                static_cast<int>(sh[0]) != 1 ||
                static_cast<int>(sh[1]) != expected_c ||
                static_cast<int>(sh[2]) != expected_h ||
                static_cast<int>(sh[3]) != expected_w) {
                return false;
            }
        }

        const std::string gpu_dev = find_ov_gpu_device(core);
        const bool can_use_gpu = !gpu_dev.empty() && (accel.gpu_mode != GpuMode::Off);
        const std::string cpu_name = query_ov_device_name(core, "CPU");
        const std::string gpu_name = gpu_dev.empty() ? "GPU" : query_ov_device_name(core, gpu_dev);

        ov::CompiledModel best_cm;
        ov::InferRequest best_req;
        bool best_is_gpu = false;
        std::string summary;

        auto select_single = [&](const std::string& dev, const char* tag,
                                 const std::string& dev_name, bool is_gpu,
                                 double& out_ms) -> bool {
            if (!try_compile_bench(core, model, dev, accel.ov_cpu_threads, best_cm, best_req, out_ms)) {
                return false;
            }
            best_is_gpu = is_gpu;
            char buf[256];
            std::snprintf(buf, sizeof(buf), "%s [%s] (%.2fms)", tag, dev_name.c_str(), out_ms);
            summary = buf;
            return true;
        };

        double ms = -1.0;
        bool ok = false;

        if (accel.ov_mode == OvDeviceMode::Cpu ||
            (accel.ov_mode == OvDeviceMode::Auto && accel.gpu_mode == GpuMode::Off)) {
            ok = select_single("CPU", "OV-CPU", cpu_name, false, ms);
        } else if (accel.ov_mode == OvDeviceMode::AutoGpuCpu) {
            if (can_use_gpu) {
                ok = select_single("AUTO:GPU,CPU", "OV-AUTO(GPU,CPU)", gpu_name, true, ms);
            }
            if (!ok) {
                ok = select_single("CPU", "OV-CPU", cpu_name, false, ms);
            }
        } else if (accel.ov_mode == OvDeviceMode::Gpu ||
                   (accel.ov_mode == OvDeviceMode::Auto && accel.gpu_mode == GpuMode::ForceOn)) {
            if (can_use_gpu) {
                ok = select_single(gpu_dev, "OV-GPU", gpu_name, true, ms);
            }
            if (!ok) {
                ok = select_single("CPU", "OV-CPU (fallback)", cpu_name, false, ms);
            }
        } else {
            // OvDeviceMode::Auto + GpuMode::Auto: benchmark CPU first, then GPU if worthwhile.
            ov::CompiledModel cpu_cm;
            ov::InferRequest cpu_req;
            double cpu_ms = -1.0;
            const bool cpu_ok =
                try_compile_bench(core, model, "CPU", accel.ov_cpu_threads, cpu_cm, cpu_req, cpu_ms);

            // Tiny sub-0.6ms nets (e.g. 64x64 corner prior) are always faster directly on AVX2 CPU.
            const bool worth_gpu = can_use_gpu && (!cpu_ok || cpu_ms >= 0.6);
            ov::CompiledModel gpu_cm;
            ov::InferRequest gpu_req;
            double gpu_ms = -1.0;
            const bool gpu_ok =
                worth_gpu && try_compile_bench(core, model, gpu_dev, accel.ov_cpu_threads, gpu_cm, gpu_req, gpu_ms);

            if (gpu_ok && (!cpu_ok || gpu_ms < cpu_ms)) {
                best_cm = std::move(gpu_cm);
                best_req = std::move(gpu_req);
                best_is_gpu = true;
                ok = true;
                char buf[256];
                if (cpu_ok) {
                    std::snprintf(buf, sizeof(buf), "OV-GPU [%s] (ov_gpu=%.2fms < ov_cpu=%.2fms)",
                                  gpu_name.c_str(), gpu_ms, cpu_ms);
                } else {
                    std::snprintf(buf, sizeof(buf), "OV-GPU [%s] (ov_gpu=%.2fms)",
                                  gpu_name.c_str(), gpu_ms);
                }
                summary = buf;
            } else if (cpu_ok) {
                best_cm = std::move(cpu_cm);
                best_req = std::move(cpu_req);
                best_is_gpu = false;
                ok = true;
                char buf[256];
                if (gpu_ok) {
                    std::snprintf(buf, sizeof(buf), "OV-CPU [%s] (auto: ov_cpu=%.2fms <= ov_gpu=%.2fms)",
                                  cpu_name.c_str(), cpu_ms, gpu_ms);
                } else {
                    std::snprintf(buf, sizeof(buf), "OV-CPU [%s] (ov_cpu=%.2fms)",
                                  cpu_name.c_str(), cpu_ms);
                }
                summary = buf;
            }
        }

        if (!ok) {
            return false;
        }

        impl_->compiled_model = std::move(best_cm);
        impl_->infer_request = std::move(best_req);
        impl_->num_outputs = impl_->compiled_model.outputs().size();
        impl_->status.using_openvino = true;
        impl_->status.using_gpu = best_is_gpu;
        impl_->status.summary = summary;
        impl_->loaded = true;
        return true;
    } catch (...) {
        impl_->loaded = false;
        return false;
    }
#else
    (void)onnx_path;
    impl_->status.summary = "OpenVINO not built";
    return false;
#endif
}

bool OvModelRunner::infer_canvas_u8(const cv::Mat& canvas_bgr_u8, std::vector<cv::Mat>& outs) const {
    if (!impl_->loaded || canvas_bgr_u8.empty()) return false;
#if defined(TAV_WITH_OPENVINO) && TAV_WITH_OPENVINO
    if (impl_->expected_c != 3 ||
        canvas_bgr_u8.cols != impl_->expected_w ||
        canvas_bgr_u8.rows != impl_->expected_h ||
        canvas_bgr_u8.channels() != 3 ||
        canvas_bgr_u8.depth() != CV_8U) {
        return false;
    }
    try {
        std::lock_guard<std::mutex> lock(impl_->mu);
        ov::Tensor in_t = impl_->infer_request.get_input_tensor(0);
        if (in_t.get_element_type() != ov::element::f32) return false;
        float* dst = in_t.data<float>();

        const int H = impl_->expected_h;
        const int W = impl_->expected_w;
        const int hw = H * W;
        float* p0 = dst;
        float* p1 = dst + hw;
        float* p2 = dst + 2 * hw;
        constexpr float kScale = 1.0f / 255.0f;

        for (int y = 0; y < H; ++y) {
            const uchar* row = canvas_bgr_u8.ptr<uchar>(y);
            float* r0 = p0 + y * W;
            float* r1 = p1 + y * W;
            float* r2 = p2 + y * W;
            for (int x = 0; x < W; ++x) {
                const int idx = x * 3;
                r0[x] = static_cast<float>(row[idx + 2]) * kScale;
                r1[x] = static_cast<float>(row[idx + 1]) * kScale;
                r2[x] = static_cast<float>(row[idx + 0]) * kScale;
            }
        }

        impl_->infer_request.infer();
        return extract_outputs(impl_->infer_request, impl_->num_outputs, outs);
    } catch (...) {
        return false;
    }
#else
    (void)canvas_bgr_u8;
    (void)outs;
    return false;
#endif
}

bool OvModelRunner::infer_blob_f32(const cv::Mat& blob_f32, std::vector<cv::Mat>& outs) const {
    if (!impl_->loaded || blob_f32.empty() || blob_f32.depth() != CV_32F) return false;
#if defined(TAV_WITH_OPENVINO) && TAV_WITH_OPENVINO
    try {
        cv::Mat cont = blob_f32.isContinuous() ? blob_f32 : blob_f32.clone();
        std::lock_guard<std::mutex> lock(impl_->mu);
        ov::Tensor in_t = impl_->infer_request.get_input_tensor(0);
        if (in_t.get_element_type() != ov::element::f32 || in_t.get_size() != cont.total()) {
            return false;
        }
        std::memcpy(in_t.data<float>(), cont.ptr<float>(), cont.total() * sizeof(float));
        impl_->infer_request.infer();
        return extract_outputs(impl_->infer_request, impl_->num_outputs, outs);
    } catch (...) {
        return false;
    }
#else
    (void)blob_f32;
    (void)outs;
    return false;
#endif
}

}  // namespace tav_pose
