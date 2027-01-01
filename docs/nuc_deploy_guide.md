# 工控机（NUC）一键部署与上车操作手册

> 适用仓库与分支：`27-Infantry-Vision` / `main`  
> 无画面实战入口：`xmake run`（或 `xmake run nogui`，底层为 `standard_mpc`，`enable_recorder: false` + 1 Hz 全量日志）  
> 有画面调试入口：`xmake run gui`（底层为 `auto_aim_debug_mpc`，带 `PRE-FIRE!` / `FIRE! (TX=2)` 实时大字框显）

---

## 1. 工控机首次环境与权限配置（只需做一次）

```bash
# 1) 把当前用户加入串口和核显权限组
sudo usermod -aG dialout,video,render "$USER"

# 2) 配置迈德威视相机与 STM32 串口永久免 root udev 规则（防止 Permission denied）
echo 'SUBSYSTEM=="usb", ATTR{idVendor}=="f622", MODE="0666"' | sudo tee /etc/udev/rules.d/88-mindvision.rules
echo 'KERNEL=="ttyACM*", MODE="0666"' | sudo tee /etc/udev/rules.d/89-stm32-serial.rules
sudo udevadm control --reload-rules && sudo udevadm trigger

# 3) 重启一次让用户组生效（若此刻不想重启临时测试串口，可先执行：sudo chmod 666 /dev/ttyACM0）
sudo reboot
```

重启后插上相机（USB 3.0 蓝色口）与 STM32 串口线，确认设备可见：
```bash
ls -l /dev/serial/by-id/*STM* /dev/ttyACM* 2>/dev/null
ls -l /dev/dri/renderD128 2>/dev/null
```

---

## 2. 拉取 / 更新代码并编译

```bash
cd ~/27-Infantry-Vision
screen -S sp26_mpc -X quit 2>/dev/null || true
git pull --rebase --autostash

# 编译无画面版与有画面版（-j 2 防止小内存工控机 OOM；只改 yaml 可跳过编译）
xmake f -m release
xmake build -j 2 nogui && xmake build -j 2 gui
```

> 若 OpenVINO 装在非默认路径，用 `xmake f -m release --openvino_dir=/opt/intel/openvino_xxx/runtime` 指定即可。

---

## 3. 上车运行命令（支持一键 `xmake run`，自动加载 `configs/infantry_mpc.yaml`）

> ⚠️ **退出程序注意**：请务必按 **`Ctrl+C`**（有画面窗口也可按 **`q`**）正常退出，**千万不要按 `Ctrl+Z`**！`Ctrl+Z` 只是把进程暂停挂起在后台，不会释放迈德威视相机，再次启动会反复报错 `CameraInit Failed, err:-18`。

### ① 有画面调试版（接显示器看重投影与 `PRE-FIRE! / FIRE!` 红框）
```bash
xmake run gui
```

### ② 无画面实战版（默认，省下 GUI 20% CPU，推荐比赛/上车）
```bash
# 一键默认启动无画面版（等价于 xmake run nogui）
xmake run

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
| **高速隔一打一 + 70 ms 提前枪** | `skip_plate_speed: 5.2`、`fire_pre_time: 0.070`、`fire_delay_time: 0.070` | 均可在 [configs/infantry_mpc.yaml](../configs/infantry_mpc.yaml) 直接微调，无需重编译 |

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

---

## 6. 高频报错速查

### `CameraInit Failed, err:-18`（循环 `Failed to init camera! / Reset usb successfully`）
- **原因**：`err:-18`（`CAMERA_STATUS_DEVICE_IS_OPENED`）表示相机正被其他进程占用（最常见是之前按了 **`Ctrl+Z` 挂起** 未真正退出，或后台还跑着 `standard_mpc` / `screen` / 迈德威视官方软件）。
- **解决**：先 `Ctrl+C` 停掉当前窗口，再清理残留进程重启：
  ```bash
  screen -S sp26_mpc -X quit 2>/dev/null || true
  pkill -9 -f "standard_mpc|auto_aim_debug_mpc|watchdog_mpc" 2>/dev/null || true
  xmake run gui
  ```
- 若杀完进程后依然报 `-18`，**拔插一次相机 USB 线**彻底断电复位即可。
