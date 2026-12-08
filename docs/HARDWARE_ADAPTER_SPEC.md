# Z.O.E. Hexapod — Real-Robot Hardware Adapter Specification (`B8`)

**Scope:** Interface, coordinate-frame, calibration, timing, safety, and firmware/driver migration specification between the 50 Hz RL policy controller ([`zoe_policy_node.py`](../src/zoe_policy_sim/zoe_policy_sim/zoe_policy_node.py)) and physical hexapod hardware (Jetson onboard computer + bidirectional 1 Mbaud Feetech/Waveshare ST3215 servo bus + onboard 50+ Hz IMU + hardware E-stop).  
*This is a design specification only — no hardware driver code was modified or executed against physical hardware.*

---

## 1. ROS 2 Node & Topic Boundary

`zoe_policy_node` owns policy contract validation, 63-D observation assembly, inference (`NumpyMLPRunner` or `OnnxPolicyRunner`), `ActionPipeline` (scale `0.5`, `6.0 deg/step` slew limit, `0..2` delay), `CommandHandler` (bounds + slew + `0.5 s` timeout), and safety state machine (`STAND` / `WALK` / `SIT` / `FAULT`).  
The **Hardware Adapter** (replacing Ignition Gazebo + `ign_ros2_control` + [`src/rover/rover/esp.py`](../src/rover/rover/esp.py)) owns serial/RS-485 bus I/O, tick-to-radian conversion, IMU readouts, fault-hold holding torque, and hardware E-stop monitoring.

| Interface | Direction | ROS 2 Message Type | Units / Range | Rate | Required QoS |
|---|---|---|---|---|---|
| `/joint_states` | HW Adapter -> Policy | `sensor_msgs/msg/JointState` | `name`: all 18 canonical ROS names (order arbitrary; remapped by name); `position`: rad; `velocity`: rad/s (filtered diff or servo speed register); `effort`: optional Nm or N/A | `>= 50 Hz` (recommended `100 Hz`) | `BEST_EFFORT`, `KEEP_LAST(1)` |
| `/imu` | HW Adapter -> Policy | `sensor_msgs/msg/Imu` | `orientation`: quaternion `(x, y, z, w)` ENU/REP-103; `angular_velocity`: rad/s in REP-103 `base_link` | `>= 50 Hz` (recommended `100–200 Hz`) | `BEST_EFFORT`, `KEEP_LAST(1)` |
| `/cmd_vel` | Nav2 / Teleop -> Policy | `geometry_msgs/msg/Twist` | `linear.x` (`[-0.25, +0.30]` m/s), `linear.y` (`±0.20` m/s), `angular.z` (`±0.60` rad/s) in REP-103 `base_link` | `10–50 Hz` (`0.5 s` timeout -> `0`) | `RELIABLE`, `KEEP_LAST(10)` |
| `/zoe_pd_controller/commands` *(or `/zoe_hw/joint_targets` via `command_topic` param)* | Policy -> HW Adapter | `std_msgs/msg/Float64MultiArray` | `data[0..17]`: 18 desired joint angles in **rad**, in exact policy `deploy.yaml` order | `50.0 Hz` (`20.0 ms` period) | `RELIABLE`, `KEEP_LAST(1)` |
| `/zoe_policy/set_mode` | Operator / Safety -> Policy | `std_msgs/msg/String` | `"STAND"`, `"WALK"`, `"SIT"`, `"RESET"` | Event | `RELIABLE`, `KEEP_LAST(10)` |
| `/zoe_policy/mode`, `/zoe_policy/state` | Policy -> Telemetry / HW | `std_msgs/msg/String` | Mode string (`STAND`/`WALK`/`SIT`/`FAULT`) + JSON telemetry | `50.0 Hz` | `RELIABLE`, `KEEP_LAST(10)` |
| `/zoe_hw/estop` *(proposed)* | Safety Switch -> HW & Policy | `std_msgs/msg/Bool` | `true` = latched E-stop asserted | `>= 50 Hz` + edge | `TRANSIENT_LOCAL` / `RELIABLE` |

---

## 2. Coordinate Frames & `R_x(pi) = diag(+1, -1, -1)` Transform

- **Hardware Chassis Frame (REP-103 Upright):** `+X` forward, `+Y` left, `+Z` up; level IMU measures world gravity projected into `base_link` as `(0, 0, -1)`.
- **Isaac Training Frame (`hexa.usd`):** `base_link` is inverted (`-Z` is UP) and spawned with `rot_wxyz = (0, 1, 0, 0)` (180° X-roll), so level training inputs have `projected_gravity ≈ (0, 0, +1)` (`deploy/stage2_swtest` normalization `obs_mean[3:6] = [+0.0142, -0.0157, +0.9943]`).
- **`zoe_policy_node` (`flip_x_pi:=true`)** applies `diag(+1, -1, -1)` cleanly at the policy boundary (`ros_to_policy_body_frame`), **provided the HW Adapter publishes standard upright REP-103 `/imu` and receives standard REP-103 `/cmd_vel`**:

| Signal | Hardware REP-103 (`+X` fwd, `+Y` left, `+Z` up) | Policy Body Frame (`hexa.usd`, `-Z` up) via `diag(+1, -1, -1)` |
|---|---|---|
| `base_ang_vel` (`ω_x, ω_y, ω_z`) | `(ω_x, ω_y, ω_z)` (CCW positive around `+X,+Y,+Z`) | `(+ω_x, -ω_y, -ω_z)` |
| `projected_gravity` (`g_x, g_y, g_z`) | `(0, 0, -1)` when level | `(0, 0, +1)` when level (`(+g_x, -g_y, -g_z)`) |
| `velocity_commands` (`vx, vy, wz`) | `(+vx fwd, +vy left, +wz CCW)` | `(+vx, -vy, -wz)` |
| Physical IMU mounting requirement | IMU +X forward, +Y left, +Z up (or static calibration rotation `R_imu_to_base` applied in HW Adapter within `< ±1.5°` residual error; see `B7` findings) | Handled automatically when `flip_x_pi:=true` |

---

## 3. Canonical 18-Joint Order, Mapping & Default Stance

Commands emitted by `zoe_policy_node` on `/zoe_pd_controller/commands` are **type-grouped** (`6` coxa, `6` thigh, `6` foot) in exact `deploy.yaml` leg sequence **`6, 1, 5, 4, 3, 2`** (verified in [`contract.py`](../src/zoe_policy_sim/zoe_policy_sim/contract.py#L11-L18) and [`deploy.yaml`](../src/zoe_policy_sim/policy/stage2_swtest/deploy.yaml#L8-L153)):

| Index | Policy ROS Name | Isaac USD Sim Name | Joint Type | Leg | ST3215 Servo ID (`deploy.yaml`) | Default Pose (rad / deg) |
|---:|---|---|---|---:|---:|---:|
| `0` | `NCCUP6_joint` | `base_link_Revolute_31` | Coxa | 6 | `16` | `0.0000` (`0.0°`) |
| `1` | `NCCUP1_joint` | `base_link_Revolute_34` | Coxa | 1 | `1` | `0.0000` (`0.0°`) |
| `2` | `NCCUP5_joint` | `base_link_Revolute_39` | Coxa | 5 | `13` | `0.0000` (`0.0°`) |
| `3` | `NCCUP4_joint` | `base_link_Revolute_42` | Coxa | 4 | `10` | `0.0000` (`0.0°`) |
| `4` | `NCCUP3_joint` | `base_link_Revolute_45` | Coxa | 3 | `7` | `0.0000` (`0.0°`) |
| `5` | `NCCUP2_joint` | `base_link_Revolute_48` | Coxa | 2 | `4` | `0.0000` (`0.0°`) |
| `6` | `NTHIGH6_joint` | `NCCUP6_Revolute_32` | Thigh | 6 | `17` | `0.0000` (`0.0°`) |
| `7` | `NTHIGH1_joint` | `NCCUP1_Revolute_35` | Thigh | 1 | `2` | `0.0000` (`0.0°`) |
| `8` | `NTHIGH5_joint` | `NCCUP5_Revolute_40` | Thigh | 5 | `14` | `0.0000` (`0.0°`) |
| `9` | `NTHIGH4_joint` | `NCCUP4_Revolute_43` | Thigh | 4 | `11` | `0.0000` (`0.0°`) |
| `10` | `NTHIGH3_joint` | `NCCUP3_Revolute_46` | Thigh | 3 | `8` | `0.0000` (`0.0°`) |
| `11` | `NTHIGH2_joint` | `NCCUP2_Revolute_49` | Thigh | 2 | `5` | `0.0000` (`0.0°`) |
| `12` | `NFOOT6_joint` | `NTHIGH6_Revolute_51` | Foot | 6 | `18` | `-1.5708` (`-90.0°`) |
| `13` | `NFOOT1_joint` | `NTHIGH1_Revolute_52` | Foot | 1 | `3` | `-1.5708` (`-90.0°`) |
| `14` | `NFOOT5_joint` | `NTHIGH5_Revolute_56` | Foot | 5 | `15` | `-1.5708` (`-90.0°`) |
| `15` | `NFOOT4_joint` | `NTHIGH4_Revolute_55` | Foot | 4 | `12` | `-1.5708` (`-90.0°`) |
| `16` | `NFOOT3_joint` | `NTHIGH3_Revolute_54` | Foot | 3 | `9` | `-1.5708` (`-90.0°`) |
| `17` | `NFOOT2_joint` | `NTHIGH2_Revolute_53` | Foot | 2 | `6` | `-1.5708` (`-90.0°`) |

**Name-Based Mapping Rule:** `/joint_states` may arrive in leg-grouped or arbitrary bus order. `zoe_policy_node` resolves indices via `contract.joint_index_map(msg.name)` by exact string name and refuses partial `< 18` messages. The HW Adapter MUST never rely on array position without checking joint name -> servo ID lookup. *(Note: Isaac's raw `asset_report.json` sim axes use alternating signs/angles; verify each servo `sign` mechanically against positive Gazebo/URDF rotation before first power-on.)*

---

## 4. Per-Joint Calibration Schema (`config/st3215_calibration.yaml`)

ST3215 magnetic encoders have `12-bit` resolution (`0..4095` ticks over `2π rad`, `1 tick = 0.00153398 rad = 0.08789°`):

```text
q_rad = sign * (tick - zero_tick) * (2 * pi / 4096) + offset_rad
tick  = round(zero_tick + sign * (q_rad - offset_rad) * (4096 / (2 * pi)))
```

```yaml
schema_version: 1
encoder_ticks_per_rev: 4096   # 12-bit magnetic encoder (0.08789 deg/tick)
st3215_pd_gains:              # Servo internal PD must match Isaac actuator_model (kp=16, kd=1.6)
  kp_register: 16
  kd_register: 16             # Register units calibrated on test bench to match 1.6 N*m*s/rad
  torque_limit_pct: 850       # 85% of 2.942 N*m 12V stall = 2.50 N*m
joints:
  NCCUP6_joint:
    servo_id: 16
    zero_tick: 2048           # Measured tick when joint sits at URDF q = 0.0 rad (T-pose horizontal)
    sign: 1                   # +1 or -1 verified so +q_rad moves identically to hexa_rl.urdf axis
    offset_rad: 0.0           # Residual trim (< 0.03 rad) after horn spline indexing
    soft_limit_rad: [-1.5708, 1.5708]   # MUST allow < -45.3 deg coxa excursion!
    hard_limit_ticks: [950, 3150]       # Measured mechanical stop minus 5 deg guard
  NTHIGH6_joint:
    servo_id: 17
    zero_tick: 2048
    sign: 1
    offset_rad: 0.0
    soft_limit_rad: [-1.5708, 1.5708]   # Policy reference_rollout.npz reaches -51.84 deg
    hard_limit_ticks: [950, 3150]
  NFOOT6_joint:
    servo_id: 18
    zero_tick: 2048
    sign: 1
    offset_rad: 0.0
    soft_limit_rad: [-3.1416, 0.0]
    hard_limit_ticks: [0, 3150]
  # ... repeated explicitly for all 18 joints (legs 6,1,5,4,3,2)
```

> [!CAUTION]
> **Joint Limit Hazard (`-45.3°` Coxa & `-51.8°` Thigh):** `deploy.yaml` lists `joint_limits_rad.lower = -0.7854 (-45.0°)` for coxa, yet `reference_rollout.npz` (checked in M2) reaches **`-45.30°`** on coxa and **`-51.84°`** on thigh! The HW Adapter calibration MUST verify physical chassis/coxa mechanical clearance to at least `-60°` (`-1.05 rad`) coxa and `-75°` thigh, or retrain Isaac with tighter bounds before walking.

---

## 5. 50 Hz Timing Contract & Latency Budget

From Isaac sensitivity (`paper/data/sensitivity_results.json`) and **Gazebo B3/B6** measurements:
- **Gazebo B3** showed smooth speed decay from `d=0` (`+0.1668 m/s`) to `d=3` (`+0.1306 m/s`, `0` falls), while **Isaac** (which adds `+1..+3` on top of `[0, 2]` DR, reaching `3..5` steps = `60–100 ms`) drops `c2_fwd` survival from `100.0%` down to `83.9%` (`+1`), `70.8%` (`+2`), and `62.8%` (`+3`).
- Therefore, **total closed-loop pipeline latency (`sensor sample -> bus read -> policy inference -> bus write -> servo latch`) MUST stay `<= 25 ms` (hard target `< 20 ms`, equivalent to `d <= 1` step total)**:

| Stage | Budget | Hard Limit | Notes |
|---|---:|---:|---|
| 1. Servo `SYNC_READ` (18 × ST3215 @ 1 Mbaud) | `<= 6.0 ms` | `8.0 ms` | Contiguous status packet read or `2×9` split banks |
| 2. IMU SPI/UART read & REP-103 filter | `<= 1.0 ms` | `2.0 ms` | `>= 100 Hz` asynchronous thread buffering latest sample |
| 3. `zoe_policy_node` wake + obs + MLP inference + slew | `<= 2.0 ms` | `5.0 ms` | Requires `OPENBLAS_NUM_THREADS=1` (B6 proved default OpenBLAS spawns 30 threads, `2959%` CPU & `20.8 ms` jitter); verified on Jetson via `tools/jetson_timing_test.py` (`p99 < 2 ms`) |
| 4. `SYNC_WRITE` goal positions (18 × ST3215 @ 1 Mbaud) | `<= 1.5 ms` | `2.5 ms` | Single broadcast `SYNC_WRITE` frame (all 18 servos latch together) |
| **Total End-to-End Loop Time** | **`<= 10.5 ms`** | **`<= 17.5 ms`** | Fits inside a single `20.0 ms` (`50 Hz`) cycle; loop period jitter `p99 < 2.0 ms` |

---

## 6. Stale-Data Watchdogs, Hold-on-Fault & E-Stop Semantics

- **Stale-Data Limits:**
  - `/joint_states` age `> 0.25 s` -> immediate transition to **`FAULT`** (`stale_joint_states`).
  - `/imu` age `> 0.25 s` -> immediate transition to **`FAULT`** (`stale_imu`).
  - `/cmd_vel` age `> 0.50 s` -> zero velocity commands gracefully (does NOT fault; holds standing balance).
  - HW Adapter watchdog: if `/zoe_pd_controller/commands` is missing for `> 0.10 s` (5 missed cycles), ramp targets back toward `default_pos` at `<= 6 deg/step` (`300 deg/s`) and emit fault status.
- **Hold-on-Fault Semantics (CRITICAL):**
  - When `zoe_policy_node` enters **`FAULT`** (tilt `> 50°`, stale sensor `> 0.25 s`, NaN/Inf, CRC drop burst `> 5` consecutive cycles, servo over-temp/over-current), policy inference halts and commands freeze/ramp safely to `default_pos` (or hold current joint angle if tilt `> 50°`).
  - **Servo torque MUST STAY ON** in closed-loop position hold (unless hard E-stop contactor fires) so the 5.00 kg chassis does not slam knees/coxa into the floor under gravity.
- **Hardware E-Stop Interaction:**
  - *Soft E-Stop (logic signal on `/zoe_hw/estop`):* commands `SIT` -> ramps joints slowly to safe crouched/rest pose -> lowers torque limit cleanly only once belly rests on ground.
  - *Hard E-Stop (physical mushroom switch cutting 12 V servo power rail):* HW Adapter latches `FAULT`, keeps servo power disabled even if switch releases, requires power restore + `"RESET"` service/topic command + fresh startup handshake before re-enabling torque.

---

## 7. Startup Handshake & `NOT_FOR_HARDWARE` Safety Gate

1. **Contract Gate Refusal:** `deploy/stage2_swtest/deploy.yaml` sets `actuator_assumptions.status: NOT_FOR_HARDWARE_UNCALIBRATED`. Currently `contract.py` refuses loading unless `sim:=true`.
   - **Rule for Real Hardware (`B8`):** The HW Adapter launch MUST NEVER set `sim:=true` to bypass this check. On real hardware (`sim:=false`), `load_and_validate_contract` MUST refuse any `NOT_FOR_HARDWARE*` export **unless an explicit hardware-unlock flag file** (e.g., `~/.config/zoe_hardware/ALLOW_BENCH_POLICY.flag` containing the matching `SHA256SUMS` digest of `deploy.yaml` + calibration sign-off) is present, intended strictly for suspended/tethered bench tests. Production outdoor walking requires a calibrated hardware export whose `actuator_assumptions.status` is updated away from `NOT_FOR_HARDWARE`.
2. **Mandatory Startup Handshake Sequence (no walking before step 6):**
   1. Open 1 Mbaud bus; `PING` all 18 servo IDs `1..18` and verify firmware/voltage (`10.5–13.0 V`).
   2. Read raw present positions (`ticks`), apply `st3215_calibration.yaml`, verify all 18 angles lie inside `soft_limit_rad`.
   3. Read IMU for `1.0 s` while stationary; verify `||grav|| ∈ [0.95, 1.05]`, mounting tilt `<= 2.0°`, and gyro bias norm `< 0.05 rad/s` (abort if robot is tilted or uncalibrated).
   4. Enable servo torque with `85%` current clamp and transmit current positions (zero initial jump).
   5. Execute `STAND` linear ramp over `stand_ramp_sec = 3.0 s` from measured angles to `default_joint_pos_rad` (`0, 0, -90°`). Verify feet bear weight and tilt stays `< 10°`.
   6. Only enter `WALK` when all checks pass AND operator sends arming request (or launch completes `STAND` cleanly).

---

## 8. Required Changes in `src/rover/rover/esp.py` (`esp_bdg`) for Bidirectional ST3215

Currently [`src/rover/rover/esp.py`](../src/rover/rover/esp.py) is an open-loop hobby-servo prototype that **cannot run the RL policy**:

| Limitation in Current `esp.py` (`esp_bdg`) | Required Change for Bidirectional ST3215 Hardware Adapter |
|---|---|
| **Open-loop / write-only (`self.ser.write` only, zero readback)** | Implement synchronous 50–100 Hz **Feetech SCS/STS half-duplex binary packet protocol** (`SYNC_READ` position, velocity, load, voltage, temperature; `SYNC_WRITE` goal positions) with CRC checksum verification |
| **115200 baud ASCII text (`"90.0 90.0 ...\n"`, ~90 bytes/frame = ~7.8 ms TX alone)** | Switch to **1,000,000 baud (1 Mbaud)** binary RS-485/TTL (via USB-to-TTL/RS-485 half-duplex adapter or dedicated microcontroller DMA bridge) so 18-servo read+write completes in `<= 7.5 ms` |
| **Leg-grouped positional assumption (`[NCCUP1, NTHIGH1, NFOOT1, ...]`, `[0, 180]°` PWM clamp)** | Replace with **name-indexed mapping** to `st3215_calibration.yaml` (IDs `1..18`, 12-bit `0..4095` ticks covering full `±180°` range without `[0,180]°` hobby PWM clipping) |
| **Hardcoded Leg 3 inversion & `J1_NEUTRAL_DEG` offset (`atan2(55,80)`)** | Replace hardcoded math with explicit per-joint `zero_tick`, `sign`, and `offset_rad` calibrated relative to Isaac/URDF `q=0` (`T-pose`, `q_foot=-pi/2` standing) |
| **Subscribes to `/hexapod_controller/joint_trajectory`; does not publish `/joint_states`** | Subscribe to `/zoe_pd_controller/commands` (`Float64MultiArray` in policy order), publish `/joint_states` (`sensor_msgs/JointState`) with hardware timestamps, quantized/converted radians, and filtered/register velocities at `>= 50 Hz` |
| **No actuator PD stiffness/damping control** | Configure ST3215 internal PID registers (`kp`, `kd`, punch) during handshake so real actuator step response matches Gazebo/Isaac (`kp=16, kd=1.6, τ_max=2.5 Nm`) |
| **Silent reconnect on serial error (`return` with no fault)** | Publish immediate fault/stale status on consecutive CRC/timeout failures so `zoe_policy_node` transitions to **`FAULT`** and holds torque cleanly |

