# sp26 自瞄视觉算法（基于 sp_vision_25 深度定制）

本项目基于 [TongjiSuperPower/sp_vision_25](https://github.com/TongjiSuperPower/sp_vision_25) 进行二次开发与工程重构，面向 **无灯条数字装甲板 / 常规装甲板双兼容**、**11 维整车 EKF 状态估计**、**高鲁棒性瞄准弹道解算** 与 **TTL 串口增量云台通信** 场景。

---

## 一、本版本核心特性与改进

### 1. 双前端检测架构（YAML 一键切换）
通过配置文件中的 `yolo_name` 在两套完全不同的视觉前端之间无缝切换，下游跟踪、滤波、瞄准与串口通信 100% 复用：

| 模式 (`yolo_name`) | 原理与流程 | 适用场景 |
| :--- | :--- | :--- |
| **`pure_m1`**（新增） | `cv::remap` 去畸变 → **IFL-Net V2-Slim (448×336)** 数字检测 → **Pure-M1 64 点稀疏边缘轮廓模板匹配**直接解算 6DoF 位姿（`rvec / tvec`） | **无灯条新装甲板**（当前支持 `1`、`3`、`哨兵` 三类） |
| **`yolov5` / `yolov8` / `yolo11`** | OpenVINO 异步推理 4 角点检测（可选传统灯条精化）→ `SOLVEPNP_IPPE` + 按槽位先验迟滞 `optimize_yaw` | 常规带灯条装甲板全兵种 |

- `Armor` 新增相机系 6DoF 位姿直通字段（`has_camera_pose` / `xyz_in_camera` / `R_armor2camera`），`Solver` 在 `has_camera_pose == true` 时自动跳过 4 角点 IPPE PnP，完成毫米→米换算与正交基对齐后转入世界系。
- `MultiThreadDetector` 已同时支持 OpenVINO 异步路径与 `pure_m1` 直通路径，均采用 **容量 2 + 满则丢最旧** 队列策略，消除 CPU 推理时的画面与时间戳滞后。

### 2. 11 维整车 EKF 估计器升级
状态向量：`[x, vx, y, vy, z, vz, a, w, r, l, h]`（中心坐标、速度、转角、角速度、半径、长短轴差、高低板高度差）。

- **连续白噪声加速度模型（CWNA）**：`Q` 改为 `dt³/3, dt²/2, dt`，单位时间过程噪声与相机帧率解耦，并补充 `dt <= 0` 保护。
- **独立竖直轴过程噪声**：将竖直方向 `q_z = 1.0` 从水平方向 `q_xy = 8.0` 拆出，从源头压制 `vz` 抖动，同时保持上下坡响应。
- **距离与倾角自适应观测噪声 `R`**：按单目 PnP 物理误差规律（$\sigma_d \propto d^2 / \cos\delta$）动态放宽远距与大倾角测距/测角方差，兼顾近距精度与远距收敛。
- **双层异常值拦截 + 完善发散检测**：
  - 关联层（`Target::update`）：拒绝视角/空间偏差过大的误检或他车（`yaw_err > 0.35 rad`、`pitch_err > 0.35 rad` 或 `pos_err > 1.2 m`）；
  - 滤波层（`ExtendedKalmanFilter::update`）：稳定跟踪后启用先验单帧 NIS 门控（`nis_gate = 25`），脏帧不污染状态与协方差；
  - 发散判据（`Target::diverged`）：同时检查 `r`、`r+l`、水平/竖直速度、角速度与有限性。
- **修复卡方检验与监控 Bug**：统一使用先验残差与 `LDLT` 求解 `NIS`；`NEES` 改用状态更新量 `dx` 并对半正定协方差矩阵做特征分解广义逆（解决前哨站/基地零方差维度求逆出 `NaN`）；`nis_fail` / `nees_fail` 每帧实时刷新；增加残差维度保护消除打符 3 维观测越界。

### 3. 解算与瞄准层（`Solver` / `Tracker` / `Aimer`）
- **无状态 `Solver` 按槽位迟滞**：移除全局跨帧单例 `last_yaw_`，由 `Tracker` 传入 EKF 预测槽位列表匹配对应装甲板先验，彻底消除同帧双板串台、切目标污染与调试重复调用污染。
- **修复 `Aimer` 小陀螺与延时判断**：修复小陀螺分支误读半径 `ekf_x()[8]` 的 Bug（改为角速度 `ekf_x()[7]`），高速延时判断补齐 `std::abs` 支持正反双向旋转。
- **弹道与高度控制优化**：
  - 引入枪口相对相机竖直偏移 `muzzle_height`，弹道解算从枪口出发；
  - 飞行时间迭代中仅对垂直提前量限幅（±5cm），不再整体退回导致远距水平提前量丢失；
  - 静止高度低通缩短为 `0.06s` 并增加 `3cm` 突变直通阈值，丢目标时清空跨帧记忆，解决 `pitch` 突变红框慢半拍问题。
- **图像中心自适应**：`Tracker` 从 `camera_matrix` 自动读取相机主点 `(cx, cy)`，不再写死 1440×1080。

### 4. TTL 串口增量云台通信（`io/cboard.cpp`）
- 由旧 CAN 协议切换为 TTL 串口增量方案（详见 [电控对接说明_串口增量方案.md](电控对接说明_串口增量方案.md)）：
  - **云台 → 视觉（反馈，建议 ≥ 50Hz）**：`<yaw_deg> <pitch_deg> *`
  - **视觉 → 云台（增量指令）**：`r <dyaw_deg> <dpitch_deg> #`
- 视觉侧内置 Yaw/Pitch 双环 PID，支持 `default_bullet_speed` 弹速兜底与非阻塞 `imu_at` 姿态对齐。

---

## 二、目录结构

```text
sp26/
├── assets/
│   ├── ifl_net_v2_448x336.onnx     # Pure-M1 前端：IFL-Net V2-Slim 检测模型（360KB）
│   ├── templates.csv               # Pure-M1 前端：1/3/哨兵 64 点 3D 轮廓模板
│   ├── yolov5.{xml,bin}            # 原版 OpenVINO YOLO 模型
│   └── demo/demo.{avi,txt}         # 离线回放测试录像与 IMU 数据
├── calibration/                    # 相机内参标定、手眼标定工具
├── configs/
│   ├── mindvision_vm.yaml          # 迈德威视相机 + 串口 + Pure-M1 主配置文件
│   ├── sentry.yaml                 # 实车配置
│   └── demo.yaml                   # 离线 demo 回放配置（海康内参）
├── io/                             # 相机驱动（MindVision/HikRobot/USB）与串口 CBoard
├── src/
│   ├── mt_auto_aim_debug.cpp       # 多线程自瞄实机调试入口（含重投影与 UDP 监控）
│   ├── standard.cpp / mt_standard.cpp / standard_mpc.cpp
│   └── ...
├── tasks/auto_aim/
│   ├── pure_m1/                    # IFL-Net/YOLOv8 ONNX 推理与 Pure-M1 稀疏边缘位姿解算
│   ├── yolos/                      # pure_m1 / yolov5 / yolov8 / yolo11 统一检测封装
│   ├── multithread/                # MultiThreadDetector & CommandGener
│   ├── solver.{hpp,cpp}            # 位姿解算（支持 has_camera_pose 直通与 IPPE+迟滞）
│   ├── target.{hpp,cpp}            # 11 维整车 EKF（CWNA Q、自适应 R、关联门限、发散检测）
│   ├── tracker.{hpp,cpp}           # 目标状态机（lost/detecting/tracking/temp_lost）
│   ├── aimer.{hpp,cpp}             # 选板、弹道迭代与提前量计算
│   ├── shooter.{hpp,cpp}           # 火控判断
│   └── planner/                    # TinyMPC 轨迹规划器
├── tests/                          # auto_aim_test、gimbal_response_test 等独立测试程序
└── tools/
    ├── extended_kalman_filter.*    # 通用 EKF（LDLT、单帧 NIS 门控、半正定 NEES）
    ├── ekf_monitor.py              # UDP 9870 实时曲线与纯文本统计/标定工具
    └── trajectory.*                # 弹道解算
```

---

## 三、环境依赖与编译

### 1. 系统依赖（Ubuntu 22.04）
- 相机 SDK：[MindVision SDK](https://mindvision.com.cn/category/software/sdk-installation-package/) 或 HikRobot MVS SDK
- 推理库：[OpenVINO 2024.6](https://docs.openvino.ai/2024/get-started/install-openvino.html)（默认路径 `/opt/intel/openvino_2024.6.0/runtime/cmake`）
- 优化库：Ceres Solver（用于打符/标定）
- 常用系统库：
  ```bash
  sudo apt install -y \
      git g++ cmake socat \
      libopencv-dev libfmt-dev libeigen3-dev \
      libspdlog-dev libyaml-cpp-dev libusb-1.0-0-dev \
      nlohmann-json3-dev
  ```

### 2. 编译
```bash
# 全量配置与编译
cmake -B build
cmake --build build -j$(nproc)

# 仅编译常用自瞄目标（推荐，更快）
cmake --build build -j4 --target mt_auto_aim_debug auto_aim_test standard mt_standard standard_mpc
```

---

## 四、运行与测试指南

### 1. 离线录像回放测试（无需相机与电控）
```bash
# 终端 1：纯文本采集 40 秒 EKF 统计指标（不弹曲线窗口）
python3 tools/ekf_monitor.py --stats 40 \
  --keys w,vx,vy,vz,r,l,h,residual_yaw,residual_pitch,residual_distance,residual_angle,nis,nees,nis_fail,nees_fail

# 终端 2：运行 demo 回放（默认加载 configs/demo.yaml）
./build/auto_aim_test
```
> 注意：`auto_aim_test` 使用 OpenCV `CommandLineParser`，指定配置文件必须加等号，例如 `./build/auto_aim_test -c=configs/demo.yaml`。

### 2. 实机相机调试（迈德威视 + 串口电控）
1. 确认串口设备与权限：
   ```bash
   ls -l /dev/ttyUSB* /dev/ttyACM*
   sudo chmod 666 /dev/ttyUSB0
   ```
2. 确认 [configs/mindvision_vm.yaml](configs/mindvision_vm.yaml) 中的关键项：
   - `yolo_name`: `"pure_m1"`（无灯条数字检测）或 `"yolov5"`（常规灯条检测）
   - `exposure_ms`: 无灯条数字靶建议 `5.0 ~ 8.0`；亮灯条常规靶建议 `1.0 ~ 2.0`
   - `single_armor_test`: 架子上只有 1 块板时设 `true`，4 板整车务必设 `false`
   - `muzzle_height`: 枪口高于相机光心的竖直距离（米）
3. 启动调试与监控：
   ```bash
   # 终端 1：采集 20 秒静止/动态统计数据（用于核对 R、跟住率与卡方检验）
   python3 tools/ekf_monitor.py --stats 20 \
     --keys state,dt,z_yaw,z_pitch,z_dist,z_angle,w,vz,r,nis,nees,nis_fail,nees_fail

   # 终端 2：启动多线程自瞄调试
   ./build/mt_auto_aim_debug configs/mindvision_vm.yaml
   ```

### 3. 无电控硬件时的虚拟串口联调（仅接相机）
`CBoard` 启动时会等待两帧云台反馈，没有实体电控时可用 `socat` 模拟 `/dev/ttyUSB0`：
```bash
# 终端 1：建立虚拟串口对
sudo socat -d -d pty,raw,echo=0,link=/dev/ttyUSB0,mode=666 pty,raw,echo=0,link=/tmp/fake_mcu_tty,mode=666

# 终端 2：以 100Hz 发送静止云台反馈帧
python3 -c 'import time
with open("/tmp/fake_mcu_tty", "wb", buffering=0) as f:
    while True:
        f.write(b"0.0 0.0 *\n")
        time.sleep(0.01)'

# 终端 3：运行自瞄程序
./build/mt_auto_aim_debug configs/mindvision_vm.yaml
```

---

## 五、常用配置参数速查（`configs/mindvision_vm.yaml`）

| 参数名 | 默认值 | 说明 |
| :--- | :--- | :--- |
| `yolo_name` | `pure_m1` | 检测前端：`pure_m1` / `yolov5` / `yolov8` / `yolo11` |
| `pure_m1_model_path` | `assets/ifl_net_v2_448x336.onnx` | IFL-Net V2-Slim 或 YOLOv8 ONNX 模型路径 |
| `pure_m1_templates_path` | `assets/templates.csv` | 64 点 3D 稀疏轮廓模板 |
| `pure_m1_conf` | `0.45` | 检测置信度阈值 |
| `pure_m1_color_mode` | `force_enemy` | 无灯条靶标直接视为敌方；有灯条时可改为 `auto` |
| `use_optimize_yaw` | `false` | `pure_m1` 模式下是否额外启用 1° 离散重投影 yaw 搜索 |
| `single_armor_test` | `false` | 单板联调开关（1 板建模 vs 4 板整车建模） |
| `serial_port` / `serial_baud` | `/dev/ttyUSB0` / `115200` | TTL 串口端口与波特率 |
| `default_bullet_speed` | `25.0` | 反馈帧无弹速时的兜底弹速（m/s） |
| `muzzle_height` | `0.05` | 枪口相对相机光心竖直偏移（m，高出为正） |
| `high_speed_delay_time` / `low_speed_delay_time` | `0.030` / `0.015` | 通信与机械执行延时补偿（s），串口舵机建议实测后调大 |

---

## 六、已知限制与后续待办

1. **手眼标定与延时实测**：`configs/mindvision_vm.yaml` 当前 `R_camera2gimbal` / `t_camera2gimbal` 为理想值，上车前建议使用 `calibration/calibrate_handeye` 完成外参标定，并用 `tests/gimbal_response_test` 实测串口+舵机云台真实延时。
2. **Pure-M1 实机 `R` 标定**：接入 `pure_m1` 后，建议在 8ms 曝光下对着静止无灯条靶标采集 20s `z_yaw / z_pitch / z_dist / z_angle`，按实测方差微调 `tasks/auto_aim/target.cpp` 中的观测噪声 `R`。
3. **Pure-M1 兵种与敌我区分**：当前模板覆盖 `1`、`3`、`哨兵` 且默认 `force_enemy`，后续如需全兵种与无灯条敌我区分，可扩充训练类别与颜色分类策略。

---

## 相关文档与致谢
- 串口通信协议与 PID 对接：[电控对接说明_串口增量方案.md](电控对接说明_串口增量方案.md)、[MCU通信需求说明.md](MCU通信需求说明.md)
- 上车调试计划：[上车计划.md](上车计划.md)
- 致谢：本工程核心框架基于同济大学 SuperPower 战队开源项目 `sp_vision_25`（MIT License）。
