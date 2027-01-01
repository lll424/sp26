set_project("sp_vision")
set_version("1.0.0")
set_xmakever("2.8.0")

set_languages("cxx17")
add_rules("mode.release", "mode.debug")
set_defaultmode("release")

-- 自动维护 build/compile_commands.json，供 VS Code / clangd 补全跳转
add_rules("plugin.compile_commands.autoupdate", {outputdir = "build"})

option("openvino_dir")
    set_default("")
    set_showmenu(true)
    set_description("Optional custom OpenVINO runtime root (e.g. /opt/intel/openvino_2024.6.0/runtime)")
option_end()

option("ros2")
    set_default(false)
    set_showmenu(true)
    set_description("Enable ROS2 sentry and pub/sub targets (requires sourced ROS2 + sp_msgs environment)")
option_end()

-- 全局基础头文件路径与编译选项
add_includedirs(".")
add_defines("_GLIBCXX_USE_CXX11_ABI=1")

if is_mode("release") then
    set_optimize("fastest")
    add_defines("NDEBUG")
end

-- ---------------------------------------------------------------------------
-- 依赖探测辅助函数（纯本地探测，不联网下载 xrepo，不依赖 CMake）
-- ---------------------------------------------------------------------------
local function configure_eigen3(target)
    for _, dir in ipairs({"/usr/include/eigen3", "/usr/local/include/eigen3"}) do
        if os.isdir(dir) then
            target:add("sysincludedirs", dir, {public = true})
            return
        end
    end
end

local function configure_opencv(target)
    -- 优先使用 /usr/local 源码编译的 OpenCV 4（与原 CMake 行为完全一致）
    if os.isfile("/usr/local/include/opencv4/opencv2/opencv.hpp") and os.isdir("/usr/local/lib") then
        target:add("sysincludedirs", "/usr/local/include/opencv4", {public = true})
        target:add("linkdirs", "/usr/local/lib", {public = true})
        target:add("rpathdirs", "/usr/local/lib", {public = true})

        local preferred_mods = {
            "opencv_highgui", "opencv_videoio", "opencv_imgcodecs",
            "opencv_calib3d", "opencv_dnn", "opencv_features2d",
            "opencv_flann", "opencv_objdetect", "opencv_photo",
            "opencv_video", "opencv_ml", "opencv_plot",
            "opencv_tracking", "opencv_ximgproc",
            "opencv_imgproc", "opencv_core"
        }
        for _, lib in ipairs(preferred_mods) do
            if os.isfile("/usr/local/lib/lib" .. lib .. ".so") then
                target:add("links", lib, {public = true})
            end
        end
        return
    end

    -- 回退：系统 apt 安装的 opencv4 (pkg-config)
    import("lib.detect.find_package")
    local pkg = find_package("pkgconfig::opencv4")
    if pkg then
        if pkg.includedirs then target:add("sysincludedirs", pkg.includedirs, {public = true}) end
        if pkg.linkdirs then
            target:add("linkdirs", pkg.linkdirs, {public = true})
            target:add("rpathdirs", pkg.linkdirs, {public = true})
        end
        if pkg.links then target:add("links", pkg.links, {public = true}) end
    else
        raise("OpenCV 4 not found! Checked /usr/local/include/opencv4 and pkg-config opencv4.")
    end
end

local function configure_openvino(target)
    local custom_dir = get_config("openvino_dir")
    local arch_lib = is_arch("arm64", "aarch64") and "aarch64" or "intel64"

    -- 1. 用户手动指定 --openvino_dir=...
    if custom_dir and #custom_dir > 0 then
        local inc = path.join(custom_dir, "include")
        local libdir = path.join(custom_dir, "lib", arch_lib)
        if os.isdir(inc) and os.isdir(libdir) then
            target:add("sysincludedirs", inc, {public = true})
            target:add("linkdirs", libdir, {public = true})
            target:add("rpathdirs", libdir, {public = true})
            target:add("links", "openvino", {public = true})
            return
        end
    end

    -- 2. 系统 deb 安装（如 /usr/include/openvino + /usr/lib/libopenvino.so）
    if os.isfile("/usr/include/openvino/openvino.hpp") then
        target:add("links", "openvino", {public = true})
        return
    end

    -- 3. /opt/intel/openvino* 解压包安装
    local candidates = os.dirs("/opt/intel/openvino*/runtime")
    if candidates and #candidates > 0 then
        table.sort(candidates)
        local root = candidates[#candidates]
        local inc = path.join(root, "include")
        local libdir = path.join(root, "lib", arch_lib)
        if os.isdir(inc) and os.isdir(libdir) then
            target:add("sysincludedirs", inc, {public = true})
            target:add("linkdirs", libdir, {public = true})
            target:add("rpathdirs", libdir, {public = true})
            target:add("links", "openvino", {public = true})
            return
        end
    end

    -- 4. 回退 pkg-config
    import("lib.detect.find_package")
    local pkg = find_package("pkgconfig::openvino")
    if pkg then
        if pkg.includedirs then target:add("sysincludedirs", pkg.includedirs, {public = true}) end
        if pkg.linkdirs then
            target:add("linkdirs", pkg.linkdirs, {public = true})
            target:add("rpathdirs", pkg.linkdirs, {public = true})
        end
        if pkg.links then target:add("links", pkg.links, {public = true}) end
    else
        raise("OpenVINO not found! Install openvino or pass `xmake f --openvino_dir=/opt/intel/openvino_xxx/runtime`.")
    end
end

local function configure_ceres(target)
    if os.isfile("/usr/local/lib/libceres.a") or os.isfile("/usr/local/lib/libceres.so") then
        target:add("sysincludedirs", "/usr/local/include", {public = true})
        target:add("linkdirs", "/usr/local/lib", {public = true})
        target:add("defines", "GFLAGS_IS_A_DLL=0", {public = true})
        target:add("links", "ceres", "glog", "gflags", {public = true})
        for _, lib in ipairs({"unwind", "lapack", "blas", "f77blas", "atlas"}) do
            if os.isfile("/usr/lib/x86_64-linux-gnu/lib" .. lib .. ".so") or
               os.isfile("/usr/lib/aarch64-linux-gnu/lib" .. lib .. ".so") then
                target:add("syslinks", lib, {public = true})
            end
        end
    end
end

local function sdk_arch_dir()
    if is_arch("x86_64", "x64") then
        return "amd64"
    elseif is_arch("arm64", "aarch64") then
        return "arm64"
    else
        raise("Unsupported architecture for HikRobot/MindVision SDK!")
    end
end

-- ---------------------------------------------------------------------------
-- 内部静态库（对应原各子目录 CMakeLists.txt）
-- ---------------------------------------------------------------------------

-- 1. io/serial
target("serial")
    set_kind("static")
    set_group("libs")
    add_includedirs("io/serial/include", {public = true})
    add_files("io/serial/src/serial.cc")
    if is_plat("macosx") then
        add_files("io/serial/src/impl/unix.cc", "io/serial/src/impl/list_ports/list_ports_osx.cc")
        add_frameworks("IOKit", "Foundation", {public = true})
    elseif is_plat("linux") then
        add_files("io/serial/src/impl/unix.cc", "io/serial/src/impl/list_ports/list_ports_linux.cc")
        add_syslinks("rt", "pthread", {public = true})
    elseif is_plat("windows") then
        add_files("io/serial/src/impl/win.cc", "io/serial/src/impl/list_ports/list_ports_win.cc")
        add_syslinks("setupapi", {public = true})
    end
target_end()

-- 2. tools
target("tools")
    set_kind("static")
    set_group("libs")
    add_files(
        "tools/exiter.cpp",
        "tools/extended_kalman_filter.cpp",
        "tools/ransac_sine_fitter.cpp",
        "tools/img_tools.cpp",
        "tools/math_tools.cpp",
        "tools/plotter.cpp",
        "tools/trajectory.cpp",
        "tools/recorder.cpp",
        "tools/logger.cpp",
        "tools/pid.cpp",
        "tools/crc.cpp"
    )
    add_links("fmt", "yaml-cpp", {public = true})
    add_syslinks("pthread", {public = true})
    on_load(function (target)
        configure_eigen3(target)
        configure_opencv(target)
    end)
target_end()

-- 3. io
target("io")
    set_kind("static")
    set_group("libs")
    add_deps("serial", "tools", {public = true})
    add_files(
        "io/hikrobot/hikrobot.cpp",
        "io/mindvision/mindvision.cpp",
        "io/usbcamera/usbcamera.cpp",
        "io/camera.cpp",
        "io/cboard.cpp",
        "io/dm_imu/dm_imu.cpp",
        "io/gimbal/gimbal.cpp"
    )
    add_includedirs("io/hikrobot/include", "io/mindvision/include", {public = true})
    on_load(function (target)
        configure_eigen3(target)
        configure_opencv(target)

        local arch = sdk_arch_dir()
        local hik_lib = path.join(os.projectdir(), "io/hikrobot/lib", arch)
        local mv_lib = path.join(os.projectdir(), "io/mindvision/lib", arch)
        target:add("linkdirs", hik_lib, mv_lib, {public = true})
        target:add("rpathdirs", hik_lib, mv_lib, {public = true})
        target:add("links", "MvCameraControl", "MVSDK", "usb-1.0", "yaml-cpp", {public = true})
    end)
target_end()

-- 4. tasks/auto_aim/planner/tinympc
target("tinympcstatic")
    set_kind("static")
    set_group("libs")
    add_cxflags("-fPIC")
    add_includedirs("tasks/auto_aim/planner", {public = true})
    add_files(
        "tasks/auto_aim/planner/tinympc/admm.cpp",
        "tasks/auto_aim/planner/tinympc/tiny_api.cpp",
        "tasks/auto_aim/planner/tinympc/codegen.cpp",
        "tasks/auto_aim/planner/tinympc/rho_benchmark.cpp"
    )
    on_load(function (target)
        configure_eigen3(target)
    end)
target_end()

-- 5. tasks/auto_aim
target("auto_aim")
    set_kind("static")
    set_group("libs")
    add_deps("io", "tools", "tinympcstatic", {public = true})
    add_includedirs("tasks/auto_aim", {public = true})
    add_defines("TAV_WITH_OPENVINO=1", {public = true})
    add_files(
        "tasks/auto_aim/armor.cpp",
        "tasks/auto_aim/classifier.cpp",
        "tasks/auto_aim/detector.cpp",
        "tasks/auto_aim/solver.cpp",
        "tasks/auto_aim/aimer.cpp",
        "tasks/auto_aim/target.cpp",
        "tasks/auto_aim/tracker.cpp",
        "tasks/auto_aim/voter.cpp",
        "tasks/auto_aim/shooter.cpp",
        "tasks/auto_aim/yolo.cpp",
        "tasks/auto_aim/yolos/yolov5.cpp",
        "tasks/auto_aim/yolos/yolov8.cpp",
        "tasks/auto_aim/yolos/yolo11.cpp",
        "tasks/auto_aim/tav_pose/gpu_accel.cpp",
        "tasks/auto_aim/tav_pose/ov_runner.cpp",
        "tasks/auto_aim/tav_pose/yolo_detector.cpp",
        "tasks/auto_aim/tav_pose/pose/*.cpp",
        "tasks/auto_aim/pure_m1_detector.cpp",
        "tasks/auto_aim/multithread/commandgener.cpp",
        "tasks/auto_aim/multithread/mt_detector.cpp",
        "tasks/auto_aim/planner/planner.cpp"
    )
    on_load(function (target)
        configure_eigen3(target)
        configure_opencv(target)
        configure_openvino(target)
    end)
target_end()

-- 6. tasks/auto_buff
target("auto_buff")
    set_kind("static")
    set_group("libs")
    add_deps("auto_aim", "tools", "io", {public = true})
    add_files(
        "tasks/auto_buff/buff_type.cpp",
        "tasks/auto_buff/buff_detector.cpp",
        "tasks/auto_buff/buff_solver.cpp",
        "tasks/auto_buff/buff_aimer.cpp",
        "tasks/auto_buff/buff_target.cpp",
        "tasks/auto_buff/yolo11_buff.cpp"
    )
    on_load(function (target)
        configure_eigen3(target)
        configure_opencv(target)
        configure_openvino(target)
        configure_ceres(target)
    end)
target_end()

-- 7. tasks/omniperception
target("omniperception")
    set_kind("static")
    set_group("libs")
    add_deps("auto_aim", "tools", "io", {public = true})
    add_files(
        "tasks/omniperception/decider.cpp",
        "tasks/omniperception/perceptron.cpp"
    )
    on_load(function (target)
        configure_eigen3(target)
        configure_opencv(target)
        configure_openvino(target)
    end)
target_end()

-- ---------------------------------------------------------------------------
-- 可执行程序定义辅助函数
-- ---------------------------------------------------------------------------
local function define_bin(name, src, deps, group_name, is_default, default_args)
    target(name)
        set_kind("binary")
        set_group(group_name)
        set_default(is_default)
        set_rundir("$(projectdir)")
        if default_args then
            set_runargs(table.unpack(default_args))
        end
        add_files(src)
        add_deps(table.unpack(deps))
        add_links("fmt", "yaml-cpp")
        add_syslinks("pthread")
        on_load(function (target)
            configure_eigen3(target)
            configure_opencv(target)
        end)
    target_end()
end

-- ==================== 主程序：一键 `xmake run`（默认无画面实战版） ====================
--   xmake run          / xmake run nogui  -> 无画面实战版 (standard_mpc configs/infantry_mpc.yaml)
--   xmake run gui                         -> 有画面调试版 (auto_aim_debug_mpc configs/infantry_mpc.yaml)
define_bin("standard_mpc",        "src/standard_mpc.cpp",        {"auto_aim", "auto_buff", "tools", "io"}, "app", true,  {"configs/infantry_mpc.yaml"})
define_bin("auto_aim_debug_mpc",  "src/auto_aim_debug_mpc.cpp",  {"auto_aim", "auto_buff", "tools", "io"}, "app", false, {"configs/infantry_mpc.yaml"})

local function define_run_alias(alias_name, real_target)
    target(alias_name)
        set_kind("phony")
        set_group("app")
        set_default(false)
        add_deps(real_target)
        on_run(function (target)
            import("core.base.option")
            import("core.project.project")
            local dep = project.target(real_target)
            local args = option.get("arguments")
            if not args or #args == 0 then
                args = {"configs/infantry_mpc.yaml"}
            end
            os.execv(dep:targetfile(), args, {curdir = os.projectdir()})
        end)
    target_end()
end

define_run_alias("nogui", "standard_mpc")
define_run_alias("gui",   "auto_aim_debug_mpc")

-- ==================== 其他历史/备用程序（按目标名构建，如 `xmake build uav`） ====================
define_bin("standard",            "src/standard.cpp",            {"auto_aim", "auto_buff", "tools", "io"}, "app_legacy", false)
define_bin("mt_standard",         "src/mt_standard.cpp",         {"auto_aim", "auto_buff", "tools", "io"}, "app_legacy", false)
define_bin("mt_auto_aim_debug",   "src/mt_auto_aim_debug.cpp",   {"auto_aim", "auto_buff", "tools", "io"}, "app_legacy", false)
define_bin("auto_buff_debug",     "src/auto_buff_debug.cpp",     {"auto_buff", "tools", "io"},             "app_legacy", false)
define_bin("auto_buff_debug_mpc", "src/auto_buff_debug_mpc.cpp", {"auto_buff", "tools", "io"},             "app_legacy", false)
define_bin("uav",                 "src/uav.cpp",                 {"auto_aim", "auto_buff", "tools", "io"}, "app_legacy", false)
define_bin("uav_debug",           "src/uav_debug.cpp",           {"auto_aim", "tools", "io"},              "app_legacy", false)

-- ==================== 标定工具（`xmake build -g calibration`） ====================
define_bin("capture",                      "calibration/capture.cpp",                      {"tools", "io"}, "calibration", false)
define_bin("calibrate_camera",             "calibration/calibrate_camera.cpp",             {"tools"},       "calibration", false)
define_bin("calibrate_handeye",            "calibration/calibrate_handeye.cpp",            {"tools"},       "calibration", false)
define_bin("calibrate_robotworld_handeye", "calibration/calibrate_robotworld_handeye.cpp", {"tools"},       "calibration", false)
define_bin("split_video",                  "calibration/split_video.cpp",                  {"tools"},       "calibration", false)

-- ==================== 测试程序（`xmake build -g tests`） ====================
define_bin("auto_aim_test",         "tests/auto_aim_test.cpp",         {"auto_aim", "tools", "io"},  "tests", false)
define_bin("auto_buff_test",        "tests/auto_buff_test.cpp",        {"auto_buff", "tools", "io"}, "tests", false)
define_bin("camera_detect_test",    "tests/camera_detect_test.cpp",    {"auto_aim", "tools", "io"},  "tests", false)
define_bin("camera_test",           "tests/camera_test.cpp",           {"tools", "io"},              "tests", false)
define_bin("camera_thread_test",    "tests/camera_thread_test.cpp",    {"auto_aim", "tools", "io"},  "tests", false)
define_bin("cboard_test",           "tests/cboard_test.cpp",           {"tools", "io"},              "tests", false)
define_bin("fire_test",             "tests/fire_test.cpp",             {"tools", "io"},              "tests", false)
define_bin("detector_video_test",   "tests/detector_video_test.cpp",   {"auto_aim", "tools"},        "tests", false)
define_bin("gimbal_response_test",  "tests/gimbal_response_test.cpp",  {"tools", "io"},              "tests", false)
define_bin("multi_usbcamera_test",  "tests/multi_usbcamera_test.cpp",  {"tools", "io"},              "tests", false)
define_bin("usbcamera_detect_test", "tests/usbcamera_detect_test.cpp", {"auto_aim", "tools", "io"},  "tests", false)
define_bin("usbcamera_test",        "tests/usbcamera_test.cpp",        {"tools", "io"},              "tests", false)
define_bin("handeye_test",          "tests/handeye_test.cpp",          {"auto_aim", "tools", "io"},  "tests", false)
define_bin("dm_test",               "tests/dm_test.cpp",               {"tools", "io"},              "tests", false)
define_bin("minimum_vision_system", "tests/minimum_vision_system.cpp", {"auto_aim", "tools", "io"},  "tests", false)
define_bin("gimbal_test",           "tests/gimbal_test.cpp",           {"auto_aim", "tools", "io"},  "tests", false)
define_bin("planner_test",          "tests/planner_test.cpp",          {"auto_aim", "tools", "io"},  "tests", false)
define_bin("planner_test_offline",  "tests/planner_test_offline.cpp",  {"auto_aim", "tools", "io"},  "tests", false)

-- ==================== 可选 ROS2 哨兵目标（`xmake f --ros2=y`） ====================
if has_config("ros2") then
    local function configure_ros2(target)
        local prefixes = os.getenv("AMENT_PREFIX_PATH") or ""
        local distro = os.getenv("ROS_DISTRO")
        if #prefixes == 0 and distro and #distro > 0 then
            prefixes = "/opt/ros/" .. distro
        end
        for _, prefix in ipairs(prefixes:split(":")) do
            if #prefix > 0 and os.isdir(prefix) then
                local inc = path.join(prefix, "include")
                local lib = path.join(prefix, "lib")
                if os.isdir(inc) then
                    target:add("sysincludedirs", inc, {public = true})
                    for _, sub in ipairs(os.dirs(path.join(inc, "*"))) do
                        target:add("sysincludedirs", sub, {public = true})
                    end
                end
                if os.isdir(lib) then
                    target:add("linkdirs", lib, {public = true})
                    target:add("rpathdirs", lib, {public = true})
                end
            end
        end
        target:add("links", "rclcpp", "rcl", "rcutils", "rmw", "rosidl_typesupport_cpp", {public = true})
    end

    target("io")
        add_files("io/ros2/publish2nav.cpp", "io/ros2/ros2.cpp", "io/ros2/subscribe2nav.cpp")
        after_load(function (target)
            configure_ros2(target)
        end)
    target_end()

    define_bin("sentry",             "src/sentry.cpp",             {"auto_aim", "omniperception", "tools", "io"}, "ros2", false)
    define_bin("sentry_bp",          "src/sentry_bp.cpp",          {"auto_aim", "omniperception", "tools", "io"}, "ros2", false)
    define_bin("sentry_debug",       "src/sentry_debug.cpp",       {"auto_aim", "omniperception", "tools", "io"}, "ros2", false)
    define_bin("sentry_multithread", "src/sentry_multithread.cpp", {"auto_aim", "omniperception", "tools", "io"}, "ros2", false)
    define_bin("publish_test",       "tests/publish_test.cpp",     {"auto_aim", "tools", "io"},                   "ros2", false)
    define_bin("subscribe_test",     "tests/subscribe_test.cpp",   {"tools", "io"},                               "ros2", false)
    define_bin("topic_loop_test",    "tests/topic_loop_test.cpp",  {"tools", "io"},                               "ros2", false)
end
