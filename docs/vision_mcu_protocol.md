# 视觉—电控通信协议与联调规范（sp26）

本文档定义视觉上位机（Ubuntu / x86_64）与云台下位机（STM32）之间基于 **USB 虚拟串口（CDC）** 的二进制通信协议、坐标系约定、CRC16 校验源码、电控控制接入要求以及联调验收步骤。

> 视觉端对应代码：`io/gimbal/gimbal.hpp`、`io/gimbal/gimbal.cpp`、`tools/crc.cpp`

---

## 1. 通信链路参数

| 项目 | 约定 |
| --- | --- |
| 物理接口 | USB 虚拟串口（STM32 USB CDC），波特率由 USB CDC 自动协商（推荐配置为 `115200` 或 `921600`） |
| 字节序 | 小端序（Little-Endian，STM32 与 x86_64 原生一致，无需转换） |
| 结构体对齐 | 1 字节紧凑对齐（`__attribute__((packed))`） |
| 帧头 | 固定 2 字节 ASCII：`'S'` (`0x53`), `'P'` (`0x50`) |
| 校验方式 | 帧尾 2 字节 CRC16（覆盖除 `crc16` 字段外的所有字节） |
| 发送频率 | 电控 → 视觉：**250 ~ 500 Hz**（推荐 500 Hz，2 ms 一帧）；视觉 → 电控：**100 ~ 400 Hz** |

---

## 2. 坐标系与正负号约定（必读）

双方统一采用 **右手坐标系（X 轴向前，Y 轴向左，Z 轴向上）**，所有角度单位均为 **弧度（rad）**，角速度为 **rad/s**，角加速度为 **rad/s²**：

| 物理量 | 正方向定义 | 现场手拧自检标准 |
| --- | --- | --- |
| `yaw` / `yaw_vel` / `yaw_acc` | 绕 +Z 轴逆时针（**向左转为正，向右转为负**） | 手动把枪口往**左**掰，`yaw` 变大、`yaw_vel > 0` |
| `pitch` / `pitch_vel` / `pitch_acc` | 绕 +Y 轴右手定则（**低头为正，抬头为负**） | 手动把枪口往**上抬**，`pitch` 变负、`pitch_vel < 0` |
| `q[4]` | 云台 IMU 相对世界系的单位四元数，顺序为 **`[w, x, y, z]`** | 必须直接输出 IMU 姿态解算四元数，不可用欧拉角反算拼装 |

> ⚠️ **注意**：如果电控内部习惯“抬头为正”，请在**电控串口收发层**统一取反转换（发给视觉时 `pitch` 取反，收到视觉 `pitch / pitch_vel / pitch_acc` 时取反），保证线上流动的数据严格符合上表。

---

## 3. 数据包定义（可直接复制到 STM32 工程）

```c
#ifndef VISION_PROTOCOL_H
#define VISION_PROTOCOL_H

#include <stdint.h>

#pragma pack(push, 1)

/**
 * 电控 -> 视觉（总长度：43 字节）
 * 建议发送频率：250 ~ 500 Hz
 */
typedef struct {
  uint8_t  head[2];       // 固定为 {'S', 'P'}
  uint8_t  mode;          // 0: 空闲(IDLE), 1: 自瞄(AUTO_AIM), 2: 小符(SMALL_BUFF), 3: 大符(BIG_BUFF)
  float    q[4];          // IMU 四元数，顺序严格为 [w, x, y, z]
  float    yaw;           // 当前云台绝对 yaw (rad)，左正右负
  float    yaw_vel;       // 当前云台 yaw 角速度 (rad/s)
  float    pitch;         // 当前云台绝对 pitch (rad)，下正上负
  float    pitch_vel;     // 当前云台 pitch 角速度 (rad/s)
  float    bullet_speed;  // 裁判系统实时弹速 (m/s)，未发弹时填默认弹速(如 22.0f ~ 25.0f)
  uint16_t bullet_count;  // 累计发弹次数（每打出一发 +1，用于联调测开火延迟，可先填 0）
  uint16_t crc16;         // CRC16 校验值（前 41 字节）
} GimbalToVision_t;

/**
 * 视觉 -> 电控（总长度：29 字节）
 * 发送频率：100 ~ 400 Hz
 */
typedef struct {
  uint8_t  head[2];       // 固定为 {'S', 'P'}
  uint8_t  mode;          // 0: 不控制, 1: 控制云台但不开火, 2: 控制云台且开火
  float    yaw;           // 目标绝对 yaw (rad)，左正右负，范围 [-pi, pi]
  float    yaw_vel;       // 目标 yaw 速度前馈 (rad/s)
  float    yaw_acc;       // 目标 yaw 加速度前馈 (rad/s^2)
  float    pitch;         // 目标绝对 pitch (rad)，下正上负
  float    pitch_vel;     // 目标 pitch 速度前馈 (rad/s)
  float    pitch_acc;     // 目标 pitch 加速度前馈 (rad/s^2)
  uint16_t crc16;         // CRC16 校验值（前 27 字节）
} VisionToGimbal_t;

#pragma pack(pop)

// 编译期尺寸防呆校验（若报错请检查编译器对齐选项）
_Static_assert(sizeof(GimbalToVision_t) == 43, "GimbalToVision_t size must be 43 bytes");
_Static_assert(sizeof(VisionToGimbal_t) == 29, "VisionToGimbal_t size must be 29 bytes");

#endif  // VISION_PROTOCOL_H
```

---

## 4. CRC16 校验源码（与视觉端 100% 一致）

直接复制到 STM32 工程即可使用（初值 `0xFFFF`，标准查表法）：

```c
#include <stdbool.h>
#include <stdint.h>

static const uint16_t CRC16_INIT = 0xFFFF;
static const uint16_t CRC16_TABLE[256] = {
  0x0000, 0x1189, 0x2312, 0x329b, 0x4624, 0x57ad, 0x6536, 0x74bf, 0x8c48, 0x9dc1, 0xaf5a, 0xbed3,
  0xca6c, 0xdbe5, 0xe97e, 0xf8f7, 0x1081, 0x0108, 0x3393, 0x221a, 0x56a5, 0x472c, 0x75b7, 0x643e,
  0x9cc9, 0x8d40, 0xbfdb, 0xae52, 0xdaed, 0xcb64, 0xf9ff, 0xe876, 0x2102, 0x308b, 0x0210, 0x1399,
  0x6726, 0x76af, 0x4434, 0x55bd, 0xad4a, 0xbcc3, 0x8e58, 0x9fd1, 0xeb6e, 0xfae7, 0xc87c, 0xd9f5,
  0x3183, 0x200a, 0x1291, 0x0318, 0x77a7, 0x662e, 0x54b5, 0x453c, 0xbdcb, 0xac42, 0x9ed9, 0x8f50,
  0xfbef, 0xea66, 0xd8fd, 0xc974, 0x4204, 0x538d, 0x6116, 0x709f, 0x0420, 0x15a9, 0x2732, 0x36bb,
  0xce4c, 0xdfc5, 0xed5e, 0xfcd7, 0x8868, 0x99e1, 0xab7a, 0xbaf3, 0x5285, 0x430c, 0x7197, 0x601e,
  0x14a1, 0x0528, 0x37b3, 0x263a, 0xdecd, 0xcf44, 0xfddf, 0xec56, 0x98e9, 0x8960, 0xbbfb, 0xaa72,
  0x6306, 0x728f, 0x4014, 0x519d, 0x2522, 0x34ab, 0x0630, 0x17b9, 0xef4e, 0xfec7, 0xcc5c, 0xddd5,
  0xa96a, 0xb8e3, 0x8a78, 0x9bf1, 0x7387, 0x620e, 0x5095, 0x411c, 0x35a3, 0x242a, 0x16b1, 0x0738,
  0xffcf, 0xee46, 0xdcdd, 0xcd54, 0xb9eb, 0xa862, 0x9af9, 0x8b70, 0x8408, 0x9581, 0xa71a, 0xb693,
  0xc22c, 0xd3a5, 0xe13e, 0xf0b7, 0x0840, 0x19c9, 0x2b52, 0x3adb, 0x4e64, 0x5fed, 0x6d76, 0x7cff,
  0x9489, 0x8500, 0xb79b, 0xa612, 0xd2ad, 0xc324, 0xf1bf, 0xe036, 0x18c1, 0x0948, 0x3bd3, 0x2a5a,
  0x5ee5, 0x4f6c, 0x7df7, 0x6c7e, 0xa50a, 0xb483, 0x8618, 0x9791, 0xe32e, 0xf2a7, 0xc03c, 0xd1b5,
  0x2942, 0x38cb, 0x0a50, 0x1bd9, 0x6f66, 0x7eef, 0x4c74, 0x5dfd, 0xb58b, 0xa402, 0x9699, 0x8710,
  0xf3af, 0xe226, 0xd0bd, 0xc134, 0x39c3, 0x284a, 0x1ad1, 0x0b58, 0x7fe7, 0x6e6e, 0x5cf5, 0x4d7c,
  0xc60c, 0xd785, 0xe51e, 0xf497, 0x8028, 0x91a1, 0xa33a, 0xb2b3, 0x4a44, 0x5bcd, 0x6956, 0x78df,
  0x0c60, 0x1de9, 0x2f72, 0x3efb, 0xd68d, 0xc704, 0xf59f, 0xe416, 0x90a9, 0x8120, 0xb3bb, 0xa232,
  0x5ac5, 0x4b4c, 0x79d7, 0x685e, 0x1ce1, 0x0d68, 0x3ff3, 0x2e7a, 0xe70e, 0xf687, 0xc41c, 0xd595,
  0xa12a, 0xb0a3, 0x8238, 0x93b1, 0x6b46, 0x7acf, 0x4854, 0x59dd, 0x2d62, 0x3ceb, 0x0e70, 0x1ff9,
  0xf78f, 0xe606, 0xd49d, 0xc514, 0xb1ab, 0xa022, 0x92b9, 0x8330, 0x7bc7, 0x6a4e, 0x58d5, 0x495c,
  0x3de3, 0x2c6a, 0x1ef1, 0x0f78
};

// 发送前计算：len 为不包含 crc16 的长度（例如 sizeof(GimbalToVision_t) - 2）
uint16_t vision_get_crc16(const uint8_t *data, uint32_t len) {
  uint16_t crc = CRC16_INIT;
  while (len--) {
    crc = (crc >> 8) ^ CRC16_TABLE[(crc ^ (*data++)) & 0x00FF];
  }
  return crc;
}

// 接收后校验：len 为整包总长度（例如 sizeof(VisionToGimbal_t)）
bool vision_check_crc16(const uint8_t *data, uint32_t len) {
  if (len < 4) return false;
  uint16_t rx_crc = (uint16_t)data[len - 2] | ((uint16_t)data[len - 1] << 8);
  return vision_get_crc16(data, len - 2) == rx_crc;
}
```

**收发调用示例**：

```c
// 1. 发送前打包
tx_pkt.head[0] = 'S';
tx_pkt.head[1] = 'P';
tx_pkt.crc16 = vision_get_crc16((const uint8_t *)&tx_pkt, sizeof(tx_pkt) - 2);
CDC_Transmit_FS((uint8_t *)&tx_pkt, sizeof(tx_pkt));

// 2. 接收回调里校验（收到 29 字节后）
if (rx_len == sizeof(VisionToGimbal_t) &&
    rx_buf[0] == 'S' && rx_buf[1] == 'P' &&
    vision_check_crc16(rx_buf, sizeof(VisionToGimbal_t))) {
  memcpy(&vision_cmd, rx_buf, sizeof(VisionToGimbal_t));
  last_vision_rx_ms = HAL_GetTick();
}
```

---

## 5. 电控侧控制接入要求

### 5.1 云台绝对角闭环 + 前馈（1 kHz 控制周期）

当操作手开启自瞄、且视觉未超时（`HAL_GetTick() - last_vision_rx_ms < 200`）、且 `vision_cmd.mode != 0` 时：

1. **角度环（过零处理必做）**：
   - `yaw` 范围为 `[-π, π]`，误差必须归一化到 `[-π, π]`，防止 ±180° 处反方向绕一圈：
     ```c
     float err_yaw = vision_cmd.yaw - gimbal_imu_yaw;
     while (err_yaw >  3.1415926f) err_yaw -= 6.2831853f;
     while (err_yaw < -3.1415926f) err_yaw += 6.2831853f;
     ```
   - `pitch` 误差直接相减（并做机械软限位保护）。

2. **速度前馈（强烈推荐，改动仅 1 行，收益极大）**：
   ```c
   float target_yaw_vel   = pid_pos_yaw(err_yaw)     + vision_cmd.yaw_vel;
   float target_pitch_vel = pid_pos_pitch(err_pitch) + vision_cmd.pitch_vel;
   ```

3. **加速度前馈 / 计算力矩（进阶，进一步消除切板滞后）**：
   ```c
   // k_acc_yaw ≈ 云台转动惯量 J / 电机转矩常数 Kt，可先从 0 开始慢慢往上调
   float motor_current_yaw   = pid_vel_yaw(target_yaw_vel - imu_yaw_vel)       + k_acc_yaw   * vision_cmd.yaw_acc;
   float motor_current_pitch = pid_vel_pitch(target_pitch_vel - imu_pitch_vel) + k_acc_pitch * vision_cmd.pitch_acc;
   ```

### 5.2 开火控制与安全保护

- **操作手拥有最高权限**：只有当操作手同时按下「自瞄键 + 允许发射键」且 `vision_cmd.mode == 2` 时，拨弹盘才转；只要 `vision_cmd.mode != 2` 或通信超时 `> 200 ms`，立刻停拨弹。
- **断连保护**：若 `> 200 ms` 未收到有效 CRC 帧，自动退回操作手手动控制，云台保持当前角度不乱动。
- **限幅保护**：视觉发来的 `pitch` 在进入角度环前必须经过电控机械软限位 `clamp(pitch, PITCH_MIN, PITCH_MAX)`。

### 5.3 云台响应目标指标（供调参参考）

| 指标 | 建议达标值 | 说明 |
| --- | --- | --- |
| 云台最大角速度 | ≥ 400 °/s（7 rad/s） | 保证高速小陀螺切板甩得过去 |
| 云台最大角加速度 | ≥ 30 ~ 50 rad/s² | 决定轨迹规划器切板过渡时间 |
| 阶跃/跟枪响应延迟 | < 25 ms | 位置+速度前馈调好后可轻松达到 |
| 跟踪稳态误差 | < 0.015 rad（0.86°） | 3 米外稳态命中 135 mm 小装甲板 |

---

## 6. 双方联调验收步骤（按顺序执行，安全不炸车）

1. **第一步：通联与方向检查（不上电电机或仅开传感器）**
   - 视觉运行：`xmake run gimbal_test configs/<robot>.yaml`
   - 检查项：
     - 终端打印 `[Gimbal] First q received.`，无 `CRC16 check failed`；
     - 手动向左转云台，曲线里 `yaw` / `q_yaw` 变大；手动向上抬枪口，`pitch` / `q_pitch` 变负；
     - 遥控器切换模式，终端同步打印 `IDLE / AUTO_AIM / SMALL_BUFF / BIG_BUFF`。

2. **第二步：云台响应与最大加速度测试（空载，不装弹）**
   - 视觉运行：`xmake run gimbal_response_test configs/<robot>.yaml`
   - 目的：测出云台实际阶跃响应延迟和最大角加速度，填入视觉 YAML 的 `max_yaw_acc`、`max_pitch_acc` 和 `delay_time`。

3. **第三步：静态与小陀螺跟枪测试（不开火）**
   - 视觉运行：`xmake run planner_test configs/<robot>.yaml`（或 `mt_auto_aim_debug`）
   - 验收：PlotJuggler 中观察 `gimbal_yaw` 与 `plan_yaw` 重合度，跟单板稳态误差 `< 0.015 rad`，切板无明显超调。

4. **第四步：实弹标定**
   - 2 m / 4 m 静止靶：校准 `muzzle_height`、`yaw_offset`、`pitch_offset`；
   - 低速 / 高速小陀螺靶：微调 `low_speed_delay_time`、`high_speed_delay_time` 和 `fire_thresh`。
