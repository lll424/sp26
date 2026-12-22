# sp26 自瞄视觉系统（xmake 构建版）

本项目基于 [TongjiSuperPower/sp_vision_25](https://github.com/TongjiSuperPower/sp_vision_25) 进行深度定制与工程重构，已全面从 CMake 迁移至 **xmake** 构建系统，围绕 **低延迟零 UAF 多线程推理**、**5 档多半径混合 IMM 整车估计器（11D 状态 + 8D 双板联合更新）**、**零拷贝弹道迭代与解析角速度前馈**、以及 **USB CDC 虚拟串口增量云台闭环** 完成了全链路升级与实机验证。

---

## 一、核心架构与技术特性

### 1. 采图与多线程 OpenVINO 推理链路（`io/mindvision`、`tasks/auto_aim/multithread/mt_detector`、`yolos`、`detector`）
- **预分配推理请求池 + 零 UAF 输入**：`MultiThreadDetector` 预分配 3 个 `ov::InferRequest` 循环复用，缩放图像直接写入 OpenVINO 自有 `input_tensor` 内存，彻底根治异步推理期间局部 `cv::Mat` 析构引发的 Use-After-Free 与每帧重建请求开销。
- **双流并行 + 安全丢旧帧**：保持 OpenVINO `THROUGHPUT` 多流并行；当调试窗口渲染慢于采图时，队列上限 2 帧自动在锁外 `wait()` 回收最旧帧，且 `debug_pop()` 在更新帧已完成时直接跳过积压旧帧，兼顾无头高速吞吐与调试模式低帧龄。
- **按需延迟加载 + 快速后处理**：`YOLO` / `Classifier` 仅在真正使用时编译模型（启动耗时缩短至约 `0.2 s`）；`YOLOV5` / `YOLO11` 先在 logit 空间粗筛跳过 99.9%+ `sigmoid()` 计算，默认保持 `0.7` 前置门限（支持在 YAML 中通过 `yolo_score_threshold` 显式覆盖）。
- **相机与传统精化加固**：`MindVision` 改为 `PopWhenFull = true` 始终保留最新帧并改为原子生命周期；`Detector` 修复传统角点精化 ROI 计算、图像边界裁切、左右灯条去重与 `armor.center` 同步更新，保留保守的 `15 px` 精化门限防拖影抖动。

### 2. 5 档多半径混合 IMM 整车估计器（`tasks/auto_aim/target`、`tracker`、`solver`、`tools/extended_kalman_filter`）
11 维状态向量：`[x, vx, y, vy, z, vz, a, w, r, l, h]`（旋转中心坐标与速度、转角、角速度、半径、长短轴半径差、高低板高度差）。

- **5 档并行多半径 IMM**：并行维护 `{0.18, 0.24, 0.30, 0.36, 0.42} m` 五档半径子模型，基于先验高斯对数似然自动收敛到任意敌车真实半径，再按相位一致（`< 30°`）做圆周加权融合，无需为不同敌车手动改半径初值。
- **同帧双板 8D 联合更新（`Target::update_batch`）**：同帧检出两块装甲板时一次性构造 8 维观测、雅可比与噪声矩阵联合更新，充分吸收瞬时几何基线约束。
- **抗 PnP 镜像翻支与野值防护**：
  - `armor_match_cost` 以 3D 横向空间误差为主导、对朝向角误差在 `0.90 rad` 处截断，防止单帧镜像翻支错配槽位；
  - `harden_plate_R` 实现分通道朝向翻支硬化 + S-scaled Huber 抗野值膨胀，同时向 EKF 提供干净的 pre-Huber `R_nis`；
  - `Solver::optimize_yaw` 采用无状态按槽位先验迟滞（`±8° / 1.5 px`），消除同帧双板串台与跨目标污染。
- **软几何增益阻尼与通道解耦自适应 Q/R**：
  - `gamma_g` 在大斜角（`> 56°`）、翻支或强机动时自动冻结/衰减对 `r / l / h` 的更新增益；
  - CWNA 连续白噪声过程噪声 `Q` 按平动 `g_pos` / 旋转 `g_rot` 两通道独立自适应调制，观测噪声 `R` 按距离与倾角物理标定。

### 3. 零拷贝瞄准、解析前馈与 400 Hz 固定节拍（`aimer`、`commandgener`、`shooter`、`cboard`）
- **零拷贝弹道迭代**：`Aimer::aim()` 直接基于 11D 状态向量外推求解飞行时间（单次约 `0.48 µs`），并通过互斥锁快照 `get_debug_aim_point()` 向主线程安全发布调试瞄准点；支持 `muzzle_height` 枪口竖直偏置、小陀螺选板迟滞（`|w| > 2.0` 进入 / `< 1.2` 退出）及 `comming_angle` / `leaving_angle` 可配切板窗口。
- **解析目标角速度前馈**：由 EKF 状态解析求导计算装甲板世界系角速度 `yaw_vel` / `pitch_vel`，配合 `CBoard` 低通、微速死区与切板反向抑制，在不盲目拉高 `kp` 的前提下显著压缩动态跟枪拖尾。
- **400 Hz 确定性发包**：`CommandGener` 按版本号缓存目标（减少高频拷贝），使用 `sleep_until` 锁定 **`400 Hz (2.5 ms)`** 稳态节拍，避免发包率漂移导致增量闭环等效增益变化。
- **USB CDC 串口增量云台闭环（`io/cboard`）**：
  - 云台 → 视觉（反馈，建议 `≥ 50 Hz`）：`<yaw_deg> <pitch_deg> *`
  - 视觉 → 云台（增量指令）：`r <dyaw_deg> <dpitch_deg> #`
  - 512 帧非破坏性滑动窗口 SLERP `imu_at` 姿态插值、修正 pitch 四元数符号、`bullet_speed / mode / shoot_mode` 全原子化、支持 `default_bullet_speed` 弹速兜底。
- **全仓安全退出与边界防护**：`Shooter` 角度差 `±π` 归一化；`Exiter` 信号安全化 + 队列 `close()` 唤醒，调试窗口按 `q` 键可无死锁干净退出；`limit_rad / wrap_deg_180 / acos / Trajectory` 全量加入有限值与除零防护。

---

## 二、目录结构

```text
sp26/
├── xmake.lua                             # 统一构建配置（纯本地依赖探测，自动生成 compile_commands.json）
├── assets/
│   ├── yolov5.{xml,bin} / yolov8.* / yolo11.*  # OpenVINO 装甲板四点检测模型
│   ├── tiny_resnet.onnx                  # 传统通道数字分类模型
│   └── demo/demo.{avi,txt}               # 离线 demo 录像与 IMU 姿态数据
├── calibration/                          # 相机内参、手眼标定与视频抽帧工具（group: calibration）
├── configs/
│   ├── mindvision_vm.yaml                # 虚拟机 + 迈德威视相机 + USB CDC 串口主配置
│   ├── demo.yaml                         # 离线 demo 回放配置
│   └── sentry.yaml / standard*.yaml      # 其他车种参考配置
├── io/
│   ├── serial/                           # 跨平台串口库
│   ├── mindvision/ / hikrobot/ / usbcamera/    # 相机驱动与 amd64/arm64 SDK
│   ├── cboard.{hpp,cpp}                  # USB CDC 串口增量通信、PID + 速度前馈、SLERP imu_at
│   └── dm_imu/ / gimbal/ / ros2/         # 外设与可选 ROS2 接口
├── src/
│   ├── mt_auto_aim_debug.cpp             # 多线程自瞄调试入口（重投影窗 + UDP 9870 监控）
│   ├── mt_standard.cpp                   # 多线程无头实战入口（高帧率、无 GUI 开销）
│   ├── standard.cpp / standard_mpc.cpp / auto_aim_debug_mpc.cpp
│   └── auto_buff_debug*.cpp / uav*.cpp / sentry*.cpp
├── tasks/
│   ├── auto_aim/                         # 检测、PnP 解算、IMM 整车估计、瞄准、火控、TinyMPC 规划
│   ├── auto_buff/                        # 能量机关模块
│   └── omniperception/                   # 全向感知模块
├── tests/                                # auto_aim_test、cboard_test 等 18 个测试程序（group: tests）
└── tools/
    ├── extended_kalman_filter.{hpp,cpp}  # 通用 EKF（LDLT、Joseph 协方差、geom_gamma、honest NIS）
    ├── thread_safe_queue.hpp             # 支持移动语义与 close() 唤醒的线程安全队列
    ├── ekf_monitor.py                    # UDP 9870 实时绘图、统计与 .jsonl 日志录制工具
    └── exiter.* / math_tools.* / trajectory.* / plotter.* / logger.*
```

---

## 三、环境依赖与 xmake 编译

### 1. 环境依赖（Ubuntu 22.04）
- **构建工具**：[xmake](https://xmake.io/)（`>= 2.8.0`，当前环境 `v3.0.7`）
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

# 编译全部默认主程序（group: app，共 9 个；虚拟机建议 -j 2 避免内存不足）
xmake -j 2

# 仅编译单个目标（日常开发最快，增量一般仅需几秒）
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

# 如更换电脑且 OpenVINO 安装在自定义目录
xmake f -m release --openvino_dir=/opt/intel/openvino_2024.6.0/runtime

# 如需编译 ROS2 哨兵目标（需先 source ROS2 与 sp_msgs 环境）
xmake f --ros2=y && xmake build -j 2 -g ros2
```

> 编译产物位于 `build/linux/<arch>/<mode>/`（例如 `build/linux/x86_64/release/mt_auto_aim_debug`），推荐使用 `xmake run` 直接运行，工作目录会自动锁定在项目根目录。

---

## 四、运行与测试指南

### 1. 离线 Demo 录像回放（无需相机与电控）
```bash
# 首次运行前编译测试目标（已编译过可跳过）
xmake build -j 2 auto_aim_test

# 直接跑官方 demo（默认加载 assets/demo/demo.{avi,txt} 与 configs/demo.yaml）
xmake run auto_aim_test

# 指定起止帧回放（窗口按 q 退出）
xmake run auto_aim_test -s 100 -e 300
```

### 2. 实机调试与实战运行（迈德威视 + STM32 USB CDC 串口）
1. 确认串口设备已识别并有读写权限（建议使用 `/dev/serial/by-id/...` 固定设备路径，避免 `ttyACM0/1` 漂移）：
   ```bash
   ls -l /dev/serial/by-id/ /dev/ttyACM* /dev/ttyUSB*
   ```
2. 启动自瞄程序：
   ```bash
   # 调试模式（带 reprojection 重投影窗口 + UDP 9870 监控输出，按 q 安全退出）
   xmake run mt_auto_aim_debug configs/mindvision_vm.yaml

   # 实战无窗口模式（无 GUI 开销，主循环帧率大幅提升）
   xmake run mt_standard configs/mindvision_vm.yaml
   ```
3. 可选：开第二个终端用 `ekf_monitor.py` 实时统计并录制 `.jsonl` 日志（含端到端帧龄 `frame_age_ms`）：
   ```bash
   python3 tools/ekf_monitor.py --stats 25 --save logs/test.jsonl \
     --keys state,r,w,nis,frame_age_ms,gimbal_yaw,cmd_yaw,cmd_yaw_vel,gimbal_pitch,cmd_pitch
   ```

### 3. 无电控硬件时的虚拟串口联调（仅接相机）
`CBoard` 启动时会等待两帧云台反馈，没有实体电控时可用 `socat` 模拟串口（并将 YAML 的 `serial_port` 临时改为 `/dev/ttyUSB0`）：
```bash
# 终端 1：建立虚拟串口对
sudo socat -d -d pty,raw,echo=0,link=/dev/ttyUSB0,mode=666 pty,raw,echo=0,link=/tmp/fake_mcu_tty,mode=666

# 终端 2：以 100 Hz 发送静止云台反馈帧
python3 -c 'import time
with open("/tmp/fake_mcu_tty", "wb", buffering=0) as f:
    while True:
        f.write(b"0.0 0.0 *\n")
        time.sleep(0.01)'

# 终端 3：运行调试程序
xmake run mt_auto_aim_debug configs/mindvision_vm.yaml
```

---

## 五、当前核心参数速查（`configs/mindvision_vm.yaml`）

修改 YAML 参数**无需重新编译**，直接重新 `xmake run` 即可生效。

| 参数名 | 当前值 | 说明 |
| :--- | :--- | :--- |
| `enemy_color` | `"red"` | 敌方颜色（`"red"` / `"blue"`） |
| `yolo_name` / `device` | `yolov5` / `CPU` | 检测模型（`yolov5` / `yolov8` / `yolo11`）与推理设备 |
| `min_confidence` | `0.6` | 分类/过滤置信度阈值（YOLO 前置默认 `0.7`，可配 `yolo_score_threshold` 覆盖） |
| `use_traditional` | `true` | 是否启用传统灯条角点二次精化（门限 `15 px`） |
| `exposure_ms` / `gamma` | `1.0` / `0.5` | 工业相机曝光时间（ms）与伽马 |
| `serial_port` | `/dev/serial/by-id/usb-STMicroelectronics_...` | STM32 USB CDC 固定串口路径 |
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

---

## 六、相关文档与致谢

- 串口通信协议与 PID 联调：[电控对接说明_串口增量方案.md](电控对接说明_串口增量方案.md)、[MCU通信需求说明.md](MCU通信需求说明.md)
- 上车调试计划：[上车计划.md](上车计划.md)
- 致谢：本工程核心框架基于同济大学 SuperPower 战队开源项目 `sp_vision_25`（MIT License）。
