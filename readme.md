# 27-Infantry-Vision 步兵视觉自瞄系统（Pure-M1 + IMM-EKF + TinyMPC）

> **仓库地址**：`https://git.simba-robotics.com/VSAG/27-Infantry-Vision.git`  
> **硬件配置**：迈德威视工业相机（USB3.0） + Intel NUC 工控机（支持核显 `GPU` / `CPU` 自动择优） + STM32F407 云台（100 Hz 视觉下发 / 500 Hz IMU 上报，二进制协议 + 序号回传零丢包校验）  
> **核心实战表现**：`100+ FPS`、端到端视觉延迟 `13~18 ms`、串口 `0.0%` 丢包、`6.2~6.5 rad/s` 高速小陀螺下（含云台挂载 0.5 kg 小电脑）通过 **逆动力学前馈 + 高速隔一打一（SKIP）+ 70 ms 提前枪** 实测跟随误差压至 **`|err_y| ≈ 0.40°~0.55°`**。

---

## 一、系统核心架构与特性总览

```text
迈德威视相机(1280×1024) ─▶ Pure-M1 异步检测(IFL-Net 448×336 + 64点稀疏边缘 6DoF)
                                    │
                                    ▼ (500Hz IMU SLERP 精确时间对齐 imu_time_offset_ms)
                      5档多半径 IMM-EKF 整车估计器(11D 状态 + 双板 8D 联合更新)
                                    │
                                    ▼
                  TinyMPC 轨迹规划器 (100Hz 确定性节拍，前瞻 500ms)
                   ├─ 低中速 (<5.2 rad/s)：每板全程跟打 + 提前切板偏置
                   ├─ 高速 (5.2~12 rad/s)：隔一打一 mode=SKIP (C1 Hermite 丝滑回滑，单板正对扫射)
                   └─ 极高速 (>=12 rad/s)：锁中心守口打法 (可配置阈值)
                                    │
                                    ▼
         70ms 提前枪(PRE-FIRE) + 真机闭环安全开火门控 + 逆动力学前馈 + 自适应偏置观测器(b)
                                    │
                                    ▼ (USB CDC 二进制协议 + seq_echo 丢包/RTT 实时校验)
                           STM32F407 云台 & 拨弹发射机构
```

### 核心模块亮点
1. **双检测器一键切换（[configs/infantry_mpc.yaml](configs/infantry_mpc.yaml)）**
   - `detector_type: "pure_m1"`（默认）：`IFL-Net V2 (448×336)` + `RoiCornerNet (64×64)` + 64 点稀疏边缘亚像素 6DoF 位姿解算 + 几何三门控 + 时序先验镜像消歧；
   - `detector_type: "yolo"`：兼容原版 `YOLOv5 / YOLOv8 / YOLO11` 四角点 + 49× 加速 `Solver`。
2. **高速小陀螺纯视觉三大控制利器（零改电控）**
   - **高速隔一打一（`mode=SKIP`）**：`|w| >= 5.2 rad/s` 自动对 4 板目标跳过中间板，在 180° 周期内用 **C¹ Hermite 三次样条** 丝滑回滑到入板边等待（位置与切向速度两端完全连续），将回甩角加速度需求砍半，云台稳态跟踪误差压至 **`~0.42°`**；
   - **70 ms 提前枪（`PRE-FIRE`）**：按真实出弹时刻（`t_now + fire_pre_time`）前瞻检查板号、位置与速度收敛，进正对窗前 `70 ms` 提前发 `TX=2` 预起转拨弹盘，出窗前 `70 ms`（`fire_delay_time`）干脆停火，让第 1 发到最后 1 发全部命中正对无遮挡装甲板；
   - **逆动力学前馈 + 自适应偏置观测器（`yaw_bias_est`）**：通过 `yaw_vel_ff_scale` / `yaw_acc_ff_gain` 补足电控速度前馈与惯量滞后，并在稳态跟板时慢速闭环消除电控内环积分饱和与滑环摩擦漂移。
3. **工控机实战级加固**
   - **无头低开销实战入口 `standard_mpc`**：默认关闭后台 AVI 录屏（`enable_recorder: false`，省 30~50% CPU 与 SSD），内置 1 Hz 完整 `[FIRE]` / `[FPS]` / `[COMM]` 日志落盘，支持可选关闭打符模型（`enable_buff`）；
   - **核显 / CPU 自动择优**：`device: AUTO` 启动自动实测 `OV-GPU` vs `OV-CPU` 并缓存内核到 `~/.cache/openvino`，配合 `ifl_ov_threads: 2` 保护 100 Hz 火控与 500 Hz 串口零抖动；
   - **STM32 串口自动识别与断线重连**：优先打开配置 `com_port`，缺失或 USB 断电重枚举（如 `ttyACM0 → ACM1`）时自动扫描 `/dev/serial/by-id/*STMicroelectronics*` 与 `/dev/ttyACM0..3`。
4. **可视化调试 HUD（`auto_aim_debug_mpc`）**
   - 右上角大号火控状态牌 + 整屏边框指示：**紫红 `PRE-FIRE!`**（提前枪预起转）、**亮红 `FIRE! (TX=2)`**（正式开火）、**橙色 `HOLD [Y/P/T/V]`**（门控拦截原因）、**灰色 `WAIT (TX=1)`**。

---

## 二、目录结构

```text
27-Infantry-Vision/
├── configs/
│   └── infantry_mpc.yaml          # 步兵实车主配置（一套配置通用工控机与调试机）
├── src/
│   ├── standard_mpc.cpp           # 【比赛/上车实战入口】无窗口低开销 + 全量日志
│   └── auto_aim_debug_mpc.cpp     # 【现场调试入口】带画面重投影 + PRE-FIRE/FIRE 火控 HUD
├── tasks/auto_aim/
│   ├── pure_m1_detector.{hpp,cpp} # Pure-M1 异步检测 + 64点稀疏边缘 6DoF 位姿
│   ├── target.{hpp,cpp}           # 5档多半径 IMM-EKF + 8D 双板联合更新
│   └── planner/planner.{hpp,cpp}  # TinyMPC + 高速隔一打一(SKIP) + 提前枪(PRE-FIRE)
├── io/
│   ├── gimbal/gimbal.{hpp,cpp}    # 二进制串口 + 500Hz SLERP + seq_echo 校验 + 自动扫描重连
│   └── mindvision/                # 迈德威视工业相机 SDK 与异步最新帧采图
├── scripts/
│   └── watchdog_mpc.sh            # 工控机看门狗守护脚本（异常/USB闪断 1s 自动重启）
├── autostart.sh                   # 开机自启动入口（后台 screen 会话 sp26_mpc）
├── assets/                        # OpenVINO / ONNX 模型与模板文件
├── docs/
│   ├── vision_mcu_protocol.md     # 视觉-电控二进制串口通信协议
│   └── nuc_deploy_guide.md        # 工控机部署速查表
└── xmake.lua                      # xmake 构建脚本（纯本地依赖探测）
```

---

## 三、工控机（NUC）从零上机完整操作步骤

### 步骤 1：首次环境安装（新工控机只需做一次）

1. **安装基础编译与算法依赖（Ubuntu 22.04）**：
   ```bash
   sudo apt update
   sudo apt install -y \
       git g++ pkg-config curl screen linux-tools-common \
       libopencv-dev libfmt-dev libeigen3-dev libspdlog-dev \
       libyaml-cpp-dev libusb-1.0-0-dev nlohmann-json3-dev \
       intel-opencl-icd
   ```
   - 如尚未安装 `xmake` / `OpenVINO`：
     ```bash
     # 安装 xmake
     curl -fsSL https://xmake.io/shget.text | bash && source ~/.bashrc

     # 安装 OpenVINO 2024（Ubuntu 22.04；20.04 把 ubuntu22 改为 ubuntu20）
     wget -qO- https://apt.repos.intel.com/intel-gpg-keys/GPG-PUB-KEY-INTEL-SW-PRODUCTS.PUB | sudo gpg --dearmor -o /usr/share/keyrings/intel-openvino.gpg
     echo "deb [signed-by=/usr/share/keyrings/intel-openvino.gpg] https://apt.repos.intel.com/openvino/2024 ubuntu22 main" | sudo tee /etc/apt/sources.list.d/intel-openvino.list
     sudo apt update && sudo apt install -y openvino
     ```

2. **配置串口、核显与迈德威视相机永久免 root 权限（⚠️ 非常关键，做完必须重启一次！）**：
   ```bash
   # 加入串口(dialout)和核显(video/render)用户组
   sudo usermod -aG dialout,video,render "$USER"

   # 永久赋予迈德威视相机与 STM32 串口普通用户读写权限（防止 Permission denied）
   echo 'SUBSYSTEM=="usb", ATTR{idVendor}=="f622", MODE="0666"' | sudo tee /etc/udev/rules.d/88-mindvision.rules
   echo 'KERNEL=="ttyACM*", MODE="0666"' | sudo tee /etc/udev/rules.d/89-stm32-serial.rules
   sudo udevadm control --reload-rules && sudo udevadm trigger

   # 重启让用户组权限生效
   sudo reboot
   ```
   重启后插上 STM32 USB 线和迈德威视相机（**务必插蓝色 USB 3.0 口，尽量与串口分开插不同排 USB 口**），核对设备：
   ```bash
   ls -l /dev/serial/by-id/*STM* /dev/ttyACM* 2>/dev/null
   ls -l /dev/dri/renderD128 2>/dev/null
   ```

---

### 步骤 2：拉取战队仓库代码并编译

```bash
# 1. 首次克隆战队仓库（已克隆过则直接 cd 进去 git pull）
git clone https://git.simba-robotics.com/VSAG/27-Infantry-Vision.git
cd 27-Infantry-Vision

# 2. 配置 Release 构建并编译（-j 2 防止工控机小内存 OOM）
xmake f -m release
xmake build -j 2 nogui && xmake build -j 2 gui
```

> 一键启动速记（自动加载 `configs/infantry_mpc.yaml`，无需手敲路径）：
> - **`xmake run`** 或 **`xmake run nogui`**：一键启动 **无画面实战版**（`standard_mpc`）
> - **`xmake run gui`**：一键启动 **有画面调试版**（`auto_aim_debug_mpc`，带 `PRE-FIRE! / FIRE!` 火控 HUD）
> - **⚠️ 退出程序请务必按 `Ctrl+C`（或在画面窗口按 `q`），千万不要按 `Ctrl+Z`！**（`Ctrl+Z` 只是把进程暂停挂在后台，不会释放迈德威视相机，下次启动会报 `err:-18`。）
> - 若需指定其他配置：`xmake run gui configs/其他.yaml`；若 OpenVINO 在自定义目录，配置时加 `--openvino_dir=/opt/intel/openvino_xxx/runtime`。

---

### 步骤 3：上车联调与核对（3 分钟必检）

1. **先接显示器一键跑有画面调试版，肉眼确认画面、串口与火控**：
   ```bash
   xmake run gui
   ```
   核对以下 4 项（也可直接看终端/日志）：
   - **相机画面**：目标数字贴纸清晰、不过暗也不过曝拖影；
   - **检测与帧率**：终端 `[FPS]` 稳定 `>= 90 fps`、`age <= 18 ms`；
   - **通信健康**：终端 `[COMM]` 显示 `lost=0, 0.0%`、`imu=500Hz`、`rtt <= 3 ms`；
   - **火控状态**：电控切自瞄模式后左上角显示 `MCU: AUTO_AIM`，高速小陀螺自动切 `[SKIP]`，进板前闪紫红 `PRE-FIRE!`，进窗后亮红 `FIRE! (TX=2)`。按 **`q`** 退出。

2. **核对敌方颜色、曝光与原生 USB 延迟**（改 [configs/infantry_mpc.yaml](configs/infantry_mpc.yaml)，**纯改 YAML 无需重新编译**）：
   - `enemy_color`: `"red"` 或 `"blue"`；
   - `exposure_ms`：明亮场地用 `5.0`，室内偏暗/傍晚用 `6.5~9.0`（优先拧大镜头物理光圈，其次拉 `analog_gain`）；
   - `imu_time_offset_ms`：原生物理 NUC 相对虚拟机延迟更低，对静止靶快速左右甩枪复核一次（通常 `3.0~5.0 ms`）。

---

### 步骤 4：正式比赛 / 无屏幕实战启动

#### 方式 A：一键运行无画面实战版（默认，无弹窗、推荐日常训练）
```bash
xmake run
# 等价于：xmake run nogui  或  ./build/linux/x86_64/release/standard_mpc
```

#### 方式 B：带自动重启看门狗运行（推荐上场测试）
```bash
./scripts/watchdog_mpc.sh
```
（串口闪断或异常退出后 1 秒自动重新拉起，按 `Ctrl+C` 干净停止。）

#### 方式 C：后台 `screen` 自启动（推荐正式比赛 / 开机自启）
```bash
./autostart.sh
```
- **查看后台实时运行日志**：
  ```bash
  screen -r sp26_mpc
  # 退出查看但不杀程序：先按 Ctrl+A，松手再按 D
  ```
- **查看历史日志文件**：
  ```bash
  tail -f logs/$(ls -t logs/*.log | head -n 1)
  ```
- **配置工控机开机自动运行**：
  在 Ubuntu 的「启动应用程序（Startup Applications）」中添加一条命令，填入：
  ```bash
  bash -c "/你的实际路径/27-Infantry-Vision/autostart.sh"
  ```
  或写入 `crontab -e`：
  ```cron
  @reboot /你的实际路径/27-Infantry-Vision/autostart.sh
  ```

---

### 步骤 5：日常更新 NUC 程序（5~15 秒增量完成）

```bash
cd ~/27-Infantry-Vision

# 1. 若后台跑着 autostart.sh，先停掉旧进程
screen -S sp26_mpc -X quit 2>/dev/null || true

# 2. 拉取最新代码（--autostash 自动保留现场微调的 yaml）
git pull --rebase --autostash

# 3. 只改 yaml 可跳过此步；改了 C++ 代码或 xmake.lua 则增量编译：
xmake build -j 2 nogui && xmake build -j 2 gui

# 4. 重新启动（三选一）：xmake run / xmake run gui / ./autostart.sh
xmake run
```

---

## 四、现场实弹快速调参速查表（只改 [infantry_mpc.yaml](configs/infantry_mpc.yaml)，免编译）

| 现场现象 | 调整参数 | 调整方向 |
|---|---|---|
| 静止靶偏右 / 偏左 | `yaw_offset` | 偏右加大（正值往左移），偏左减小 |
| 静止靶偏低 / 偏高 | `pitch_offset` | 偏低加大，偏高减小（约 `0.2° ≈ 1 cm @ 3 m`） |
| 旋转靶整体偏滞后（打在板后边） | `high_speed_delay_time` | 加大 `+0.005 ~ +0.010` |
| 旋转靶整体偏超前（打在板前边） | `high_speed_delay_time` | 减小 `-0.005 ~ -0.010` |
| 第一发打早了 / 还在进板前就出弹 | `fire_pre_time` | 减小（如 `0.070 → 0.055`） |
| 尾弹打在离开侧轮罩上 | `fire_delay_time` 或 `plate_switch_bias_deg` | 加大 `fire_delay_time`（提前收火）或微增 `plate_switch_bias_deg` |
| 想把单板扫射区再收紧到正前方 | `skip_plate_span_deg` | 减小（如 `34.0 → 30.0`） |
| 想临时关闭高速隔一打一（切回每板都打） | `skip_plate_speed` | 设为 `0.0` |
| 画面暗、Pure-M1 检出率低 | 镜头光圈 / `analog_gain` / `exposure_ms` | 先开大物理光圈，再设 `analog_gain: 12.0`，暗环境用 `6.5~9.0 ms` |
| 日志 `b` 长期负值（如 `-0.5°`） | `gimbal_follow_lag_s` | 略减小（如 `0.012 → 0.008`） |

---

## 五、常见问题排查

1. **`Failed to open serial: Permission denied`（串口权限拒绝）**：
   - 原因：未加入 `dialout` 组、加完未重启，或未配置 udev 规则；
   - **永久修复**：执行上面「步骤 1 第 2 条」添加 `dialout` 组 + `89-stm32-serial.rules` 后 `sudo reboot`；
   - **临时 3 秒急救（不重启立刻测试）**：
     ```bash
     sudo chmod 666 /dev/ttyACM0 && xmake run gui
     ```
2. **`CameraInit Failed, err:-18` / `Failed to init camera!` 循环刷屏**：
   - 原因：`err: -18`（`CAMERA_STATUS_DEVICE_IS_OPENED`）表示**相机已被另一个进程占用**，最常见原因是上一次退出程序时误按了 **`Ctrl+Z`（挂起到后台未退出）**，或另一个终端/`screen`/迈德威视官方软件仍占着相机；
   - **恢复方法**：先按 `Ctrl+C` 停掉当前刷屏程序，清掉后台残留进程再重启：
     ```bash
     screen -S sp26_mpc -X quit 2>/dev/null || true
     pkill -9 -f "standard_mpc|auto_aim_debug_mpc|watchdog_mpc" 2>/dev/null || true
     xmake run gui
     ```
   - 若清完进程后仍报 `-18`，**拔插一次相机 USB 线**让相机彻底断电复位即可；以后退出程序务必用 **`Ctrl+C`** 或窗口内按 **`q`**，勿用 `Ctrl+Z`。
3. **`Failed to open serial: No such file or directory`（找不到串口）**：
   - `ls /dev/ttyACM* /dev/serial/by-id/*` 确认电控 USB 已上电识别（代码已自动兼容重枚举与换板，无需手动改序列号）。
4. **工控机 `device: AUTO` 启动慢 10 秒**：
   - 仅首次编译核显 OpenCL 内核需要约 10 秒，随后会自动缓存在 `~/.cache/openvino`，二次启动 `< 1 秒`。
5. **帧率偏低或 CPU 占用高**：
   - 实战务必跑 **`standard_mpc`**（不要跑带 `imshow` 的 `auto_aim_debug_mpc`）；
   - 确认 `enable_recorder: false`、`ifl_ov_threads: 2`，并开启 CPU 性能模式：`sudo cpupower frequency-set -g performance`。
6. **如何确认电控与视觉通信是否丢包**：
   - 看 `logs/` 最新日志中的 `[COMM]` 行：`lost=0, 0.0%`、`imu=500Hz`、`rtt < 3 ms` 即完全健康。
