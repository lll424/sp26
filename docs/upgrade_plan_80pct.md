# sp26 上车自瞄升级与调优路线图（目标：命中率 50% → 80%）

本路线图把「**视觉侧独立改造**」和「**电控协同联调**」拆成 6 个阶段，每一步都有明确的**修改文件、配置项、编译/测试命令和验收标准**，可以打勾逐项推进。

> 配套协议文档：`docs/vision_mcu_protocol.md`（直接发给电控同学）

---

## 总览：6 个阶段与依赖关系

| 阶段 | 内容 | 是否依赖电控 | 预期收益 |
| --- | --- | --- | --- |
| **Phase 0** | 提交当前已完成的性能优化，打好基线分支 | 否 | 稳定 65+ FPS，建立可回退基线 |
| **Phase 1** | 视觉底层精度升级（空气阻力弹道 + `Planner` 补 `muzzle_height` + 低速镜像防反锁） | 否 | 全距离弹道准、低速不反甩 |
| **Phase 2** | 主程序切换到 `MultiThreadDetector + Gimbal + TinyMPC Planner` | 否（先离线/无串口编译验证） | 兼具 65+ FPS 吞吐与提前减速规划 |
| **Phase 3** | 电控协议与闭环改造（同步推进） | **是** | 云台滞后 `125 ms → < 25 ms`，打通自动控火 |
| **Phase 4** | 上车机械标定 + 云台极限辨识 | **是** | 消除视差与机械偏角，测出真实 `max_yaw_acc` |
| **Phase 5** | 实弹分级标定与命中率验收 | **是** | 2~4 m 静态/低速 ≥ 80%，高速小陀螺高效击杀 |

---

## Phase 0：提交当前基线（避免改动混在一起）

- [ ] **0.1 提交已完成的 `Solver` 49× 加速与 GPU 缓存改动**
  - 当前已暂存文件：`tasks/auto_aim/solver.hpp`、`tasks/auto_aim/solver.cpp`、`tasks/auto_aim/multithread/mt_detector.cpp`
  - 顺便把 `docs/vision_mcu_protocol.md` 和本文件一起提交。
  - 验证命令：
    ```bash
    git status
    git commit -m "优化Solver重投影49倍提速并开启OpenVINO GPU缓存，补充上车协议与升级方案"
    ```
- [ ] **0.2（可选）在小电脑上验证追踪帧率不再掉帧**
  - 命令：`xmake run mt_standard configs/mindvision_vm.yaml`
  - **验收标准**：`state: tracking` 时 FPS 保持在 **55 ~ 67 fps**（不再掉到 35 fps）。

---

## Phase 1：视觉底层算法升级（不依赖电控，随时可改）

### 1.1 弹道解算加入空气阻力
- **目标文件**：`tools/trajectory.hpp`、`tools/trajectory.cpp`
- **改动要点**：
  - [ ] 在无阻力初值的基础上，用牛顿/二分迭代求解带空气阻力（$k \approx 0.019 \text{ m}^{-1}$，17mm 弹丸标准系数，可在 YAML 配置）的弹道仰角 `pitch` 和飞行时间 `fly_time`；
  - [ ] 保留原有 `v0 < 1.0` / `NaN` 保护逻辑。
- **验收标准**：
  - 编写或运行单测对比 2 m / 4 m / 6 m 落差：2 m 差异 < 1 cm，4 m 以上明显补出下坠，耗时 < 0.05 ms。

### 1.2 给 TinyMPC `Planner` 补齐 `muzzle_height` 枪口高度偏移
- **目标文件**：`tasks/auto_aim/planner/planner.hpp`、`tasks/auto_aim/planner/planner.cpp`
- **改动要点**：
  - [ ] 构造函数读取可选参数 `muzzle_height`（默认 `0.0`，单位 m，枪口高于相机光心为正）；
  - [ ] 在 `Planner::plan()` 第 1 步预估 `fly_time` 与 `Planner::aim()` 调用 `tools::Trajectory(bullet_speed, min_dist, xyz.z() - muzzle_height_)` 时减去 `muzzle_height_`；
  - [ ] 确认 `plan.fire` 的开火提前步数 `shoot_offset_`（当前写死 `2`，即 20 ms）改为可从 YAML 读取（如 `fire_delay_steps` 或 `fire_delay_time`），方便后期按真实拨弹延迟微调。
- **验收标准**：
  - 编译通过：`xmake build -j 2 planner_test_offline`
  - 跑离线规划器测试：`xmake run planner_test_offline configs/standard3.yaml`，确认无异常、规划曲线平滑。

### 1.3 修复低速单板「镜像反锁」偶发跳变
- **目标文件**：`tasks/auto_aim/solver.cpp`、`tasks/auto_aim/target.cpp`
- **改动要点**：
  - [ ] `Solver::optimize_yaw()` 中把固定 `HYSTERESIS_PX = 1.5` 改为随目标像素高度自适应（小目标/暗光时放宽防抖，大角度时及时翻面）；
  - [ ] `Target`（5 模型 IMM）切主模型增加轻量迟滞，并对权重极低的子模型定期做相位重锚，防止反向子模型漂移后短暂劫持 `best_model_idx_`。
- **验收标准**：
  - 用 `xmake run auto_aim_test` 回放离线素材，无反向跳变，`nis_mean` 与 `w_std` 不劣化。

### 1.4（过渡备用）旧协议下给 `Aimer` 增加高速锁中心
> 如果电控改造周期较长、期间还要用旧 `CBoard` 协议练车，再做这一步；如果很快切到新协议，可直接跳过。
- **目标文件**：`tasks/auto_aim/aimer.cpp`
- **改动要点**：
  - [ ] 当 `|w| > 4.0 rad/s`（迟滞退出 `< 3.0 rad/s`）时，瞄准点切换为旋转中心正前方最近点（`center_yaw` + 半径 `r` 处的弹道），避免慢云台在两板间空甩。

---

## Phase 2：视觉主程序对接 `Gimbal + TinyMPC Planner`

仓库里已存在 `src/standard_mpc.cpp` 和 `src/auto_aim_debug_mpc.cpp`，但它们目前用的是**单线程 `YOLO`**，且缺少你的 1 Hz FPS 日志和无串口防崩保护。

- [ ] **2.1 给 `io/gimbal/gimbal.cpp` 增加可选无串口保护（方便桌上单相机调试）**
  - 参考 `io/cboard.cpp` 的 `allow_no_serial`，默认 `false`（上车严格报错），开发调试时可设为 `true`。
- [ ] **2.2 升级 `src/standard_mpc.cpp` 与 `src/auto_aim_debug_mpc.cpp` 为多线程推理**
  - [ ] 将 `auto_aim::YOLO` 替换为 `auto_aim::MultiThreadDetector`（沿用 `pool=3, max_queue=2` + `GPU` 缓存，保持 65+ FPS）；
  - [ ] 加上 1 Hz `[FPS] {:.1f} fps | age: {:.1f} ms | mode: {}` 日志；
  - [ ] `plan_thread` 改为 `sleep_until` 精准 100 Hz（或 200 Hz）定频发送，避免 `sleep_for` 漂移。
- [ ] **2.3 新建比赛实车配置文件 `configs/infantry_mpc.yaml`**
  - 基于 `configs/mindvision_vm.yaml` 复制一份，保留相机内参、神经网络路径和 `device: GPU`，补齐 `Gimbal` 与 `Planner` 字段：
    ```yaml
    #####-----gimbal参数-----#####
    com_port: "/dev/serial/by-id/usb-STMicroelectronics_STM32_Virtual_ComPort_xxxx"

    #####-----planner参数-----#####
    fire_thresh: 0.0035       # rad (~0.2°)，实弹按命中率微调 0.003 ~ 0.010
    max_yaw_acc: 50           # rad/s²，Phase 4 用 gimbal_response_test 实测后填入
    Q_yaw: [9e6, 0]
    R_yaw: [1]
    max_pitch_acc: 100        # rad/s²
    Q_pitch: [9e6, 0]
    R_pitch: [1]
    ```
- [ ] **2.4 编译全量验证**
  ```bash
  xmake f -m release
  xmake -j 2
  xmake build -j 2 gimbal_test gimbal_response_test planner_test planner_test_offline
  ```

---

## Phase 3：电控侧改造与通联验收（与电控同学配合）

把 `docs/vision_mcu_protocol.md` 发给电控同学，按以下清单逐项确认：

- [ ] **3.1 USB CDC 收发结构体对齐**
  - 电控发送 43 字节 `GimbalToVision_t`（250~500 Hz），接收 29 字节 `VisionToGimbal_t`，CRC16 校验通过。
- [ ] **3.2 云台控制切为 1 kHz 绝对角双环 + 前馈**
  - 角度环做好 `[-π, π]` 过零处理；
  - 速度环叠加 `vision_cmd.yaw_vel` / `pitch_vel` 前馈；
  - （进阶）电流环叠加 `k_acc * yaw_acc` 加速度前馈；
  - 放开合理电流限幅，保证云台最大角速度 ≥ 400°/s。
- [ ] **3.3 接入开火控制与安全保护**
  - 操作手按住「自瞄 + 允许发射」且 `mode == 2` 时拨弹，否则停拨弹；
  - 串口超时 > 200 ms 自动退回手动控制；
  - `pitch` 目标经过机械软限位保护。
- [ ] **3.4 通联验收测试（电机先不上电或仅开传感器）**
  ```bash
  xmake run gimbal_test configs/infantry_mpc.yaml
  ```
  - **验收标准**：
    - [ ] 终端打印 `[Gimbal] First q received.`，全程无 `CRC16 check failed`；
    - [ ] 手动左转枪口 `yaw` / `q_yaw` 变大；手动抬头 `pitch` / `q_pitch` 变负；
    - [ ] 遥控器切挡时终端正确切换 `IDLE / AUTO_AIM / SMALL_BUFF / BIG_BUFF`；
    - [ ] `bullet_speed` 显示真实弹速（非 0、非 NaN）。

---

## Phase 4：上车机械标定 + 云台极限辨识

- [ ] **4.1 相机内参标定（如果换了镜头或重新对焦）**
  ```bash
  xmake build -j 2 capture calibrate_camera
  xmake run capture configs/infantry_mpc.yaml
  xmake run calibrate_camera configs/infantry_mpc.yaml
  ```
  - **验收标准**：重投影误差 `< 0.5 px`（当前 `1.07 px`，上车前建议重标一次压到 0.3 px 以内）。
- [ ] **4.2 手眼标定与机械尺寸实测**
  - 用游标卡尺量准相机光心到云台旋转中心的偏移 `t_camera2gimbal: [x, y, z]`（单位 m）；
  - 量准枪管中心相对相机光心的竖直高度差 `muzzle_height`（枪口高于相机为正，单位 m）；
  - 跑手眼标定校准 `R_camera2gimbal`（消除相机装歪导致的斜向偏移）：
    ```bash
    xmake build -j 2 calibrate_handeye
    xmake run calibrate_handeye configs/infantry_mpc.yaml
    ```
- [ ] **4.3 云台响应极限测试（空载，不装弹）**
  ```bash
  xmake run gimbal_response_test configs/infantry_mpc.yaml
  ```
  - 用 PlotJuggler 看云台阶跃/正弦响应曲线，记录并填入 `configs/infantry_mpc.yaml`：
    - [ ] 实测最大不失真加速度 → 填入 `max_yaw_acc` / `max_pitch_acc`（留 15%~20% 余量）；
    - [ ] 实测控制延迟 + 通信延迟 → 作为 `low_speed_delay_time` 初值（通常 `0.015 ~ 0.030 s`）。

---

## Phase 5：空载跟枪 → 实弹分级验收（冲 80% 命中率）

### 5.1 空载跟枪测试（不开火）
- 命令：`xmake run auto_aim_debug_mpc configs/infantry_mpc.yaml`
- 配合 PlotJuggler 或 `tools/ekf_monitor.py` 检查：
  - [ ] 跟随单块移动装甲板：`gimbal_yaw` 与 `plan_yaw` 稳态误差 **`< 0.015 rad`（< 0.86°）**；
  - [ ] 5 ~ 8 rad/s 小陀螺切板：切板前有明显提前减速，无剧烈过冲；
  - [ ] `fire` 信号只在云台贴住目标轨迹时置 `1`，切板甩枪过程自动变 `0`。

### 5.2 实弹 3 级标定与验收
1. **第一级：静止靶（2 m 与 4 m 各打 20 发）**
   - 2 m 与 4 m 同时偏高/偏低 → 调 `pitch_offset`；
   - 2 m 准但 4 m 偏低 → 微调空气阻力系数或确认 `bullet_speed` 准确；
   - 2 m 偏高且 4 m 偏低 → 微调 `muzzle_height`；
   - 左右整体偏 → 调 `yaw_offset`。
   - **达标线**：2 m 命中率 ≥ 90%，4 m 命中率 ≥ 85%。
2. **第二级：低速旋转靶（2.5 m，3 ~ 5 rad/s，打 30 发）**
   - 弹着点整体落在装甲板运动方向后方 → 增大 `low_speed_delay_time`（每次 +0.005 s）；
   - 落在运动方向前方 → 减小 `low_speed_delay_time`；
   - **达标线**：命中率 **≥ 80%**。
3. **第三级：高速小陀螺靶（2 ~ 3 m，8 ~ 14 rad/s，测 300 HP 击杀时间与命中率）**
   - 调 `high_speed_delay_time` 对齐相位；
   - 若发弹偏保守（击杀慢）→ 适当放宽 `fire_thresh`（如 `0.0035 → 0.006`）；
   - 若切板边缘漏弹（命中率低）→ 收紧 `fire_thresh` 或校准拨弹提前步数 `shoot_offset_`；
   - **达标线**：2 m 处 300 HP 击杀时间 **≤ 10 s**，综合命中率 **60% ~ 80%**。

---

## 日常改代码注意事项
- 本机 VM 编译统一用 **`xmake -j 2`**（避免 `-j 6` 内存溢出）；
- 所有上车前实测通过的参数修改，建议每完成一个 Phase 就做一次 `git commit`，出问题随时可 `git checkout` 回退。
