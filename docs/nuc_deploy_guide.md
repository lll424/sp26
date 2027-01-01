# 工控机（NUC）一键部署与上车操作手册

> 适用分支：`哈基米换检测器`  
> 实战入口：`standard_mpc`（无窗口低开销 + 1 Hz `[FIRE]`/`[FPS]`/`[COMM]` 全量日志 + `enable_recorder: false`）  
> 调试入口：`auto_aim_debug_mpc`（带火控 `PRE-FIRE!` / `FIRE! (TX=2)` 实时大字框显）

---

## 1. 工控机首次环境检查（只需做一次）

```bash
# 1) 把当前用户加入串口和核显权限组（加完需重新登录或重启生效）
sudo usermod -aG dialout,video,render "$USER"

# 2) 确认 STM32 串口与核显设备可见
ls -l /dev/serial/by-id/*STM* /dev/ttyACM* 2>/dev/null
ls -l /dev/dri/renderD128 2>/dev/null

# 3) 迈德威视相机 udev 权限（若之前已装 SDK 可跳过）
# 确认 libMVSDK.so 正常，相机插在 USB 3.0 蓝色接口
```

---

## 2. 拉取代码并编译

```bash
cd <你的仓库目录>/sp26
git pull

# 只需编译实战与调试两个目标（-j 2 防止小内存工控机 OOM）
xmake f -m release
xmake build -j 2 standard_mpc && xmake build -j 2 auto_aim_debug_mpc
```

> 若 OpenVINO 装在非默认路径，用 `xmake f -m release --openvino_dir=/opt/intel/openvino_xxx/runtime` 指定即可。

---

## 3. 上车运行命令

### ① 现场调试（接显示器看画面与 `PRE-FIRE! / FIRE!` 红框）
```bash
./build/linux/x86_64/release/auto_aim_debug_mpc configs/infantry_mpc.yaml
```

### ② 比赛/无屏幕实战（推荐，省下 GUI 20% CPU）
```bash
# 单次前台运行
./build/linux/x86_64/release/standard_mpc configs/infantry_mpc.yaml

# 守护进程运行（串口闪断/异常退出 1 秒自动重启）
./scripts/watchdog_mpc.sh

# 后台 screen 自启动（开机启动项直接填这一行即可）
./autostart.sh
# 查看后台实时日志：
screen -r sp26_mpc    # 按 Ctrl+A 再按 D 退出但不杀程序
```

---

## 4. 工控机关键自适应特性（已集成，免手改）

| 能力 | 配置项 / 行为 | 说明 |
|---|---|---|
| **核显/CPU 自动择优** | `device: AUTO` + `ifl_ov_threads: 2` | 启动自动实测 `OV-GPU` vs `OV-CPU` 速度并缓存到 `~/.cache/openvino`，同时限 2 线程保 100 Hz 火控与 500 Hz 串口零抖动 |
| **STM32 串口自动识别** | `com_port` 优先匹配，缺失时自动回退 | 换主板或 USB 重枚举（`/dev/ttyACM0 → ACM1`）时自动查找 `STMicroelectronics` / `/dev/ttyACM*`，并在断线重连时重新扫描 |
| **关闭实战录屏** | `enable_recorder: false` | 彻底省下 30~50% CPU 与 SSD 空间；需要录现场数据时改 `true` 即可 |
| **可选关闭打符模型** | `enable_buff: true` | 若比赛纯打自瞄，改为 `false` 可省约 2 秒开机加载时间和 150 MB 内存 |
| **高速隔一打一 + 70 ms 提前枪** | `skip_plate_speed: 5.2`、`fire_pre_time: 0.070`、`fire_delay_time: 0.070` | 均可在 [configs/infantry_mpc.yaml](file:///home/lida/桌面/FDILink_ROS1/sp26/configs/infantry_mpc.yaml) 直接微调，无需重编译 |

---

## 5. 上工控机后必做 3 分钟核对清单

1. **看启动前 5 行日志**（`tail -f logs/$(ls -t logs | head -n 1)`）：
   - `Mindvision opened. (exp=..., gain=...)` 正常；
   - `[PureM1Detector] initialized !` 显示使用的设备与单帧耗时（核显或 CPU 均应 `<= 5 ms`）；
   - `[COMM] ... lost=0, 0.0% | imu=500Hz` 通信零丢包；
2. **根据工控机场地实际光照微调 `exposure_ms`**：
   - 白天/亮场地改回 `5.0`，傍晚/暗场地用 `6.5~9.0`；
3. **静止靶 + 6 rad/s 旋转靶各打 5 秒**：
   - 核对日志 `|err_y| <= 0.6°`、`fps >= 95`、`age <= 18 ms`，然后切 `./autostart.sh` 正式上场！
