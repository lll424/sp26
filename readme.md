# sp26 自瞄视觉系统（xmake 构建版）

本项目基于 [TongjiSuperPower/sp_vision_25](https://github.com/TongjiSuperPower/sp_vision_25) 深度定制与工程重构，已完成向 **xmake** 构建系统的全面迁移，围绕 **低延迟零 UAF 多线程推理（含 OpenVINO GPU 核显缓存）**、**Solver 49× 无分配重投影加速**、**5 档多半径混合 IMM 整车估计器（11D 状态 + 8D 双板联合更新）**、**零拷贝弹道迭代与解析角速度前馈**、以及 **USB CDC 虚拟串口闭环与纯相机免串口调试** 完成了全链路升级与实机验证。

---

## 一、核心架构与已完成特性

### 1. 采图与多线程 OpenVINO 推理链路（`io/mindvision`、`tasks/auto_aim/multithread/mt_detector`、`yolos`、`detector`）
- **预分配推理请求池 + 零 UAF 输入**：`MultiThreadDetector` 预分配 3 个 `ov::InferRequest` 循环复用，缩放图像直接写入 OpenVINO 自有 `input_tensor` 内存，彻底根治异步推理期间局部 `cv::Mat` 析构引发的 Use-After-Free 与每帧重建请求开销。
- **GPU / 异构推理与内核磁盘缓存**：支持 `CPU`、`GPU`、`MULTI:GPU,CPU`、`AUTO` 设备；启用 GPU/异构设备时自动写入 `build/ov_cache` 磁盘缓存，将 Intel 核显二次冷启动编译时间从 ~8.5 s 压至 ~0.3 s。
- **双流并行 + 安全丢旧帧**：保持 OpenVINO `THROUGHPUT` 多流并行；当调试窗口渲染慢于采图时，队列上限 2 帧自动在锁外 `wait()` 回收最旧帧，且 `debug_pop()` 在更新帧已完成时直接跳过积压旧帧，兼顾无头高速吞吐与调试模式低帧龄。
- **按需延迟加载 + 快速后处理**：`YOLO` / `Classifier` 仅在真正使用时编译模型；`YOLOV5` / `YOLO11` 先在 logit 空间粗筛跳过 99.9%+ `sigmoid()` 计算，默认保持 `0.7` 前置门限（支持在 YAML 中通过 `yolo_score_threshold` 显式覆盖）。
- **相机与传统精化加固**：`MindVision` 改为 `PopWhenFull = true` 始终保留最新帧并改为原子生命周期；`Detector` 修复传统角点精化 ROI 计算、图像边界裁切、左右灯条去重与 `armor.center` 同步更新，保留保守的 `15 px` 精化门限防拖影抖动。

### 2. 高速 PnP 解算与 5 档多半径混合 IMM 整车估计器（`tasks/auto_aim/solver`、`target`、`tracker`、`tools/extended_kalman_filter`）
- **Solver 49× 零分配重投影优化（消除追踪掉帧瓶颈）**：
  - 将 `Solver::optimize_yaw()` / `reproject_armor()` 中每块装甲板 157 次 `cv::Rodrigues + cv::projectPoints` 替换为预计算 `R_world2cam / t_cam` 的内联 Brown-Conrady 投影（与 OpenCV 最大像素差 `0.000086 px`）；
  - 单板解算耗时从 `12.12 ms` 降至 `0.246 ms`（**49.2× 提速**），双板 `Tracker::track` 从 `23.04 ms` 降至 `0.636 ms`（**36.2× 提速**），彻底解决低功耗工控机（如 `i3-10110U`）一识别目标帧率就从 `67 fps` 暴跌至 `35 fps` 的问题。
- **5 档并行多半径 IMM（11D 状态 `[x, vx, y, vy, z, vz, a, w, r, l, h]`）**：
  - 并行维护 `{0.18, 0.24, 0.30, 0.36, 0.42} m` 五档半径子模型，基于先验高斯对数似然自动收敛到任意敌车真实半径，再按相位一致（`< 30°`）做圆周加权融合，无需为不同敌车手动改半径初值。
- **同帧双板 8D 联合更新（`Target::update_batch`）**：同帧检出两块装甲板时一次性构造 8 维观测、雅可比与噪声矩阵联合更新，充分吸收瞬时几何基线约束。
- **抗 PnP 镜像翻支与野值防护**：
  - `armor_match_cost` 以 3D 横向空间误差为主导、对朝向角误差在 `0.90 rad` 处截断，防止单帧镜像翻支错配槽位；
  - `harden_plate_R` 实现分通道朝向翻支硬化 + S-scaled Huber 抗野值膨胀，同时向 EKF 提供干净的 pre-Huber `R_nis`；
  - `Solver::optimize_yaw` 采用无状态按槽位先验迟滞（`±8° / 1.5 px`），消除同帧双板串台与跨目标污染。
- **软几何增益阻尼与通道解耦自适应 Q/R**：
  - `gamma_g` 在大斜角（`> 56°`）、翻支或强机动时自动冻结/衰减对 `r / l / h` 的更新增益；
  - CWNA 连续白噪声过程噪声 `Q` 按平动 `g_pos` / 旋转 `g_rot` 两通道独立自适应调制，观测噪声 `R` 按距离与倾角物理标定。

### 3. 零拷贝瞄准、解析前馈与 400 Hz 固定节拍（`aimer`、`commandgener`、`shooter`、`cboard`）
- **零拷贝弹道迭代**：`Aimer::aim()` 直接基于 11D 状态向量外推求解飞行时间（单次约 `0.48 µs`），支持 `muzzle_height` 枪口竖直偏置、小陀螺选板迟滞（`|w| > 2.0` 进入 / `< 1.2` 退出）及 `comming_angle` / `leaving_angle` 可配切板窗口。
- **解析目标角速度前馈**：由 EKF 状态解析求导计算装甲板世界系角速度 `yaw_vel` / `pitch_vel`，配合 `CBoard` 低通、微速死区与切板反向抑制，在不盲目拉高 `kp` 的前提下显著压缩动态跟枪拖尾。
- **400 Hz 确定性发包**：`CommandGener` 按版本号缓存目标，使用 `sleep_until` 锁定 **`400 Hz (2.5 ms)`** 稳态节拍，避免发包率漂移导致增量闭环等效增益变化。
- **1 Hz 低开销实时性能监控**：`mt_standard` 与 `mt_auto_aim_debug` 均支持每秒输出一行 `[FPS] xx.x fps | age: xx.x ms | state: xxx`（调试模式同步 OSD 显示与 UDP `data["fps"]`），几乎零 CPU 开销。
- **USB CDC 串口闭环 + 纯相机免串口自动降级（`io/cboard`）**：
  - 当前联调协议：电控 → 视觉 `<yaw_deg> <pitch_deg> [speed] [mode] [shoot_mode] *`，视觉 → 电控 `r <dyaw_deg> <dpitch_deg> #`；
  - 512 帧非破坏性滑动窗口 SLERP `imu_at` 姿态插值、修正 pitch 四元数符号、`bullet_speed / mode / shoot_mode` 全原子化、支持 `default_bullet_speed` 弹速兜底；
  - 开启 `allow_no_serial: true` 或 `serial_port: "mock"` 时，无电控也能直跑完整视觉与预测链路。
- **全仓安全退出与边界防护**：`Shooter` 角度差 `±π` 归一化；`Exiter` 信号安全化 + 队列 `close()` 唤醒，调试窗口按 `q` 键可无死锁干净退出；`limit_rad / wrap_deg_180 / acos / Trajectory` 全量加入有限值与除零防护。

---

## 二、目录结构

```text
sp26/
├── xmake.lua                             # 统一构建配置（纯本地依赖探测，自动生成 compile_commands.json）
├── docs/
│   ├── vision_mcu_protocol.md            # 上车二进制通信协议（SP 帧 + CRC16 C 源码 + 电控闭环规范）
│   └── upgrade_plan_80pct.md             # 命中率 50% -> 80% 分阶段升级与实弹调优路线图
├── assets/
│   ├── yolov5.{xml,bin} / yolov8.* / yolo11.*  # OpenVINO 装甲板四点检测模型
│   ├── yolo11_buff_int8.{xml,bin}        # 能量机关检测模型
│   ├── tiny_resnet.onnx                  # 传统通道数字分类模型
│   └── demo/demo.{avi,txt}               # 离线 demo 录像与 IMU 姿态数据
├── calibration/                          # 相机内参、手眼标定与视频抽帧工具（group: calibration）
├── configs/
│   ├── mindvision_vm.yaml                # 迈德威视相机 + USB CDC 串口主配置（支持小电脑 GPU 推理）
│   ├── demo.yaml                         # 离线 demo 回放配置
│   └── sentry.yaml / standard*.yaml      # 其他车种与 MPC 参考配置
├── io/
│   ├── serial/                           # 跨平台串口库
│   ├── mindvision/ / hikrobot/ / usbcamera/    # 相机驱动与 amd64/arm64 SDK
│   ├── cboard.{hpp,cpp}                  # USB CDC 串口增量通信、PID + 速度前馈、SLERP imu_at、纯相机降级
│   ├── gimbal/                           # 二进制绝对角 + 前馈 + 开火位串口协议（对接 TinyMPC）
│   └── dm_imu/ / ros2/                   # 外设与可选 ROS2 接口
├── src/
│   ├── mt_auto_aim_debug.cpp             # 多线程自瞄调试入口（重投影窗 + 1Hz FPS + UDP 9870 监控）
│   ├── mt_standard.cpp                   # 多线程无头实战入口（高帧率、1Hz FPS 日志、无 GUI 开销）
│   ├── standard.cpp / standard_mpc.cpp / auto_aim_debug_mpc.cpp
│   └── auto_buff_debug*.cpp / uav*.cpp / sentry*.cpp
├── tasks/
│   ├── auto_aim/                         # 检测、高速 PnP 解算、IMM 整车估计、瞄准、火控、TinyMPC 规划
│   ├── auto_buff/                        # 能量机关模块
│   └── omniperception/                   # 全向感知模块
├── tests/                                # auto_aim_test、gimbal_test、planner_test 等测试程序（group: tests）
└── tools/
    ├── extended_kalman_filter.{hpp,cpp}  # 通用 EKF（LDLT、Joseph 协方差、geom_gamma、honest NIS）
    ├── thread_safe_queue.hpp             # 支持移动语义与 close() 唤醒的线程安全队列
    ├── ekf_monitor.py                    # UDP 9870 实时绘图、统计与 .jsonl 日志录制工具
    └── crc.* / exiter.* / math_tools.* / trajectory.* / plotter.* / logger.*
```

---

## 三、环境依赖与 xmake 编译

### 1. 环境依赖（Ubuntu 22.04）
- **构建工具**：[xmake](https://xmake.io/)（`>= 2.8.0`）
- **视觉与推理**：OpenCV 4（优先匹配 `/usr/local`，自动回退系统 `pkg-config opencv4`）、OpenVINO Runtime（自动匹配系统 deb `/usr/include/openvino` 或 `/opt/intel/openvino*/runtime`）
- **基础依赖库**：
  ```bash
  sudo apt install -y \
      git g++ pkg-config socat \
      libfmt-dev libeigen3-dev libspdlog-dev \
      libyaml-cpp-dev libusb-1.0-0-dev nlohmann-json3-dev
  ```
- **工业相机 SDK**：仓库 `io/mindvision/lib` 与 `io/hikrobot/lib` 已自带 `amd64` / `arm64` 动态库，xmake 编译时自动写入 `rpath`，运行时无需配置 `LD_LIBRARY_PATH`。

### 2. 编译命令

```bash
# 首次配置（默认 Release 模式，自动探测本地库并生成 build/compile_commands.json）
xmake f -m release

# 编译全部默认主程序（group: app，共 9 个；低内存/虚拟机建议 -j 2）
xmake -j 2

# 仅编译单个目标（日常开发增量仅需几秒）
xmake build -j 2 mt_auto_aim_debug
xmake build -j 2 mt_standard

# 按分组编译标定工具 / 测试程序 / 全量目标
xmake build -j 2 -g calibration
xmake build -j 2 -g tests
xmake build -j 2 -a
```

#### 可选配置项
```bash
# 切换 Debug / Release 模式
xmake f -m debug
xmake f -m release

# 如 OpenVINO 安装在自定义目录
xmake f -m release --openvino_dir=/opt/intel/openvino_2024.6.0/runtime

# 如需编译 ROS2 哨兵目标（需先 source ROS2 与 sp_msgs 环境）
xmake f --ros2=y && xmake build -j 2 -g ros2
```

> 编译产物位于 `build/linux/<arch>/<mode>/`，推荐使用 `xmake run` 直接运行，工作目录会自动锁定在项目根目录。

---

## 四、运行与测试指南

### 1. 离线 Demo 录像回放（无需相机与电控）
```bash
xmake build -j 2 auto_aim_test
xmake run auto_aim_test                # 默认加载 assets/demo/demo.{avi,txt} 与 configs/demo.yaml
xmake run auto_aim_test -s 100 -e 300  # 指定起止帧回放（窗口按 q 退出）
```

### 2. 实机调试与实战运行（迈德威视 + STM32 USB CDC 串口）
1. 确认串口设备路径（推荐使用 `/dev/serial/by-id/...` 固定设备路径，避免 `ttyACM0/1` 漂移）：
   ```bash
   ls -l /dev/serial/by-id/ /dev/ttyACM* /dev/ttyUSB*
   ```
2. 启动自瞄程序：
   ```bash
   # 调试模式（重投影窗口 + 1 Hz FPS 日志 + UDP 9870 监控，按 q 安全退出）
   xmake run mt_auto_aim_debug configs/mindvision_vm.yaml

   # 实战无窗口模式（高帧率、1 Hz FPS 日志、无 GUI 开销）
   xmake run mt_standard configs/mindvision_vm.yaml
   ```
3. 可选：开第二个终端用 `ekf_monitor.py` 实时统计并录制 `.jsonl` 日志：
   ```bash
   python3 tools/ekf_monitor.py --stats 25 --save logs/test.jsonl \
     --keys state,r,w,nis,fps,frame_age_ms,gimbal_yaw,cmd_yaw,cmd_yaw_vel,gimbal_pitch,cmd_pitch
   ```

### 3. 仅接相机、不接电控的纯视觉运行（无需 `socat`）
`CBoard` 支持两种无电控直跑方式（视觉、IMM 预测、Aimer、FPS 统计、重投影窗与 UDP 监控全部正常运行，云台姿态固定为 `0° / 0°`，跳过串口发送）：
- **自动降级（推荐）**：配置中设置 `allow_no_serial: true`（[mindvision_vm.yaml](configs/mindvision_vm.yaml) 已开启）——插电控走真串口，拔电控自动切入纯相机模式；
- **强制离线模拟**：也可将 `serial_port` 设为 `"mock"`（或 `"none"`）。

> 真车上场实战时务必将 `allow_no_serial` 改回 `false`，防止串口线松脱时静默降级。

---

## 五、当前核心参数速查（`configs/mindvision_vm.yaml`）

修改 YAML 参数**无需重新编译**，重新 `xmake run` 即可生效。

| 参数名 | 当前值 | 说明 |
| :--- | :--- | :--- |
| `enemy_color` | `"red"` | 敌方颜色（`"red"` / `"blue"`） |
| `yolo_name` / `device` | `yolov5` / `MULTI:GPU,CPU` | 检测模型与推理设备（虚拟机改 `CPU`；物理机核显推荐 `GPU` 或 `MULTI:GPU,CPU`） |
| `min_confidence` | `0.6` | 全局置信度阈值（YOLO 前置默认 `0.7`，可配 `yolo_score_threshold` 覆盖） |
| `use_traditional` | `true` | 是否启用传统灯条角点二次精化（门限 `15 px`） |
| `exposure_ms` / `gamma` | `1.0` / `0.5` | 工业相机曝光时间（ms）与伽马 |
| `serial_port` / `allow_no_serial` | `/dev/serial/by-id/...` / `true` | STM32 USB CDC 固定路径与无串口降级开关（上车改 `false`） |
| `default_bullet_speed` | `25.0` | 反馈帧无弹速时的兜底弹速（m/s） |
| `pid_yaw_kp` / `ki` / `kd` | `0.62` / `0.05` / `0.010` | 视觉侧 Yaw 增量 PID 参数 |
| `pid_yaw_kff` / `ff_max` | `0.065` / `6.0` | Yaw 解析角速度前馈系数（s）与前馈限幅（°） |
| `pid_pitch_kp` / `ki` / `kd` | `0.2` / `0.00` / `0.008` | 视觉侧 Pitch 增量 PID 参数 |
| `single_armor_test` | `false` | 单板架联调开关（实车 4 板务必为 `false`） |
| `yaw_offset` / `pitch_offset` | `0.0` / `-1.0` | 静态瞄准角偏置（°） |
| `muzzle_height` | `0.1` | 枪口相对相机光心的竖直偏移（m，枪口偏高为正） |
| `comming_angle` / `leaving_angle` | `45` / `45` | 小陀螺切板窗口角（°，四板车建议之和保持 `90°`） |
| `high_speed_delay_time` / `low_speed_delay_time` | `0.1` / `0.08` | 云台通信与机械执行延时补偿（s） |
| `first_tolerance` / `second_tolerance` / `judge_distance` | `3` / `2` / `2` | 近/远距开火角度容差（°）与距离分界（m） |
| `model` / `fire_gap_time` / `predict_time` | `yolo11_buff_int8.xml` / `0.7` / `0.12` | `mt_standard` 启动加载打符模块所需配置 |

---

## 六、当前进度与下一步上车规划

- **已完成**：
  - xmake 构建迁移与仓库历史清理；
  - 5 档多半径 IMM + 双板 8D 更新 + 零拷贝 Aimer + 400 Hz 发包；
  - `Solver` 49× 无分配重投影优化 + OpenVINO GPU 核显缓存 + 1 Hz FPS 日志 + 纯相机免串口模式；
  - 新版视觉—电控二进制协议文档与 50% → 80% 命中率分阶段升级路线图定稿。
- **下一步（详见 [docs/upgrade_plan_80pct.md](docs/upgrade_plan_80pct.md)）**：
  1. 弹道解算加入空气阻力、TinyMPC `Planner` 补齐 `muzzle_height`、修复低速单板镜像反锁；
  2. 将 `standard_mpc` / `auto_aim_debug_mpc` 升级为 `MultiThreadDetector + Gimbal + TinyMPC Planner`；
  3. 与电控按 [docs/vision_mcu_protocol.md](docs/vision_mcu_protocol.md) 切换为 **二进制绝对角 + 速度/加速度前馈 + 自动开火位** 协议并完成上车标定与实弹验收。

---

## 七、相关文档与致谢

- **新版上车二进制通信协议（推荐发给电控）**：[docs/vision_mcu_protocol.md](docs/vision_mcu_protocol.md)
- **50% → 80% 命中率升级路线图**：[docs/upgrade_plan_80pct.md](docs/upgrade_plan_80pct.md)
- **旧版串口增量联调参考**：[电控对接说明_串口增量方案.md](电控对接说明_串口增量方案.md)、[MCU通信需求说明.md](MCU通信需求说明.md)、[上车计划.md](上车计划.md)
- **致谢**：本工程核心框架基于同济大学 SuperPower 战队开源项目 `sp_vision_25`（MIT License）。
