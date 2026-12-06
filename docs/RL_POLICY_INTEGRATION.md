# Z.O.E. Hexapod — Isaac Lab RL Locomotion Policy Integration Guide

This document describes the **implemented M0–M5 Gazebo sim-to-sim RL deployment stack** (`zoe_policy_sim` + `zoe_pd_controller`) running the Stage 2 locomotion policy from `/home/rithwik/SpdrBot-main/deploy/stage2_swtest/` inside Ignition Gazebo Fortress 6.16.0 (ROS 2 Humble), plus remaining hardware deployment prerequisites (M6/M7).

*(Note: Existing `rover` launches — `sim_navigation`, `autonomous`, and `real_*` — remain untouched, while `src/rover/rover/rl_policy_bridge.py` is deprecated in favor of `zoe_policy_sim`.)*

---

## 1. Implemented Gazebo RL Stack (`M0–M5`)

| Component | Package / File | Role |
|---|---|---|
| Policy artifacts | `src/zoe_policy_sim/policy/stage2_swtest/` | `deploy.yaml`, `policy_mlp.npz`, `policy.onnx`, `reference_rollout.npz` verified via `SHA256SUMS` |
| Contract & runners | `src/zoe_policy_sim/zoe_policy_sim/{contract.py, runners.py}` | Validates schema/checksum/joint names/`sim:=true` gate; exact `NumpyMLPRunner` `(obs - obs_mean) / (np.sqrt(obs_var) + eps)` with `W0..W3`, `ELU`, optional `OnnxPolicyRunner` |
| Obs, action, cmd | `src/zoe_policy_sim/zoe_policy_sim/{obs_builder.py, action_pipeline.py, command_handler.py}` | 63-D obs builder with `R_x(pi)` frame flip; exact `DelayedRateLimitedJointPositionAction` (`scale=0.5`, `6 deg/step` slew, `0..2` step delay); training command envelope + 0.5 s timeout |
| 5.00 kg URDF | `src/zoe_policy_sim/urdf/hexa_rl.urdf` (`tools/build_hexa_rl_urdf.py`) | Legs-only model converted from Isaac USD/URDF with upright REP-103 `base_link`, 20 Isaac STLs, `0.010 m` foot spheres (`mu=0.5`), `urdf_damping=1.6`, `effort=12.0` headroom, 100 Hz `/imu`, 50 Hz `/odom` |
| 1 kHz PD controller | `src/zoe_pd_controller/` | C++ `ros2_control` `effort` plugin (`kp=16.0, kd=0.0, implicit_kd=1.6, effort_limit=2.5 Nm, velocity_limit=4.71 rad/s`) computing net torque limit + `implicit_kd * clamp(dq, ±4.71)` feed-forward |
| World & Launch | `worlds/flat_policy.sdf`, `launch/gz_policy.launch.py` | DARTsim `0.5 ms` step (`max_step_size=0.0005`), ground `mu=mu2=1.0`, `restitution=0.0`, `ign_ros2_control` (translated via `rover.sim_compat` on Jazzy) |
| 50 Hz node & Teleop | `zoe_policy_node.py`, `zoe_teleop.py` | `STAND` (3 s ramp) -> `WALK` -> `SIT` / `FAULT` (>50° tilt, stale >0.25 s, NaN); 20 Hz keyboard teleop (`w/s/a/d/q/e`, arrows, `Space/x`, `+/-`) |

---

## 2. Key Engineering Findings & Decisions

1. **Base Frame Alignment (`R_x(pi)` flip):** Isaac's `hexa.usd` `base_link` is inverted (`-Z` is up) and spawned with `rot_wxyz=(0,1,0,0)`, so trained policy inputs have `projected_gravity ≈ (0, 0, +1)` when level (`obs_mean[3:6] = [+0.0142, -0.0157, +0.9943]`). `hexa_rl.urdf` bakes `R_x(pi) = diag(1, -1, -1)` into `base_link` (upright REP-103 `+X` fwd, `+Y` left, `+Z` up; `/imu` gravity `(0, 0, -1)`), and `ros_to_policy_body_frame(..., flip_x_pi=True)` converts IMU `(ang_vel, proj_gravity)` and `/cmd_vel` `(vx, vy, wz)` back to policy body frame.
2. **`deploy.yaml` `command_limits` Export Defect:** `stage2_swtest/deploy.yaml` exported only the Stage 2 traversal group (`vx [0.1, 0.25], vy ±0.1, wz ±0.3`). `command_handler.py` uses the actual Isaac training bounds from `zoe_deploy/params.py` (`vx [-0.25, 0.30] m/s, vy [-0.20, 0.20] m/s, wz [-0.60, 0.60] rad/s`).
3. **Joint Position Limits:** `hexa.usd` uses `(-inf, +inf)`, and `reference_rollout.npz` measured angles reach `-45.30°` (coxa) and `-51.84°` (thigh). `hexa_rl.urdf` uses `[-pi/2, pi/2]` (coxa/thigh) and `[-pi, 0]` (foot) matching `deploy.yaml` instead of hard-clamping at `±45°`.
4. **DARTsim + Effort Interface + Implicit Damping (`0.5 ms` step & `12 Nm` headroom):**
   - `ign_ros2_control` `position` interface computes `JointVelocityCmd = 0.1*(q_cmd - q)`, ignoring `kp=16, kd=1.6, effort=2.5 Nm`, so C++ `zoe_pd_controller` on `effort` interface was chosen.
   - Explicit controller `kd=1.6` at `1 ms` chattered violently on tiny foot inertias (`4.8e-5 kg·m²`, `dq_rms=3.89 rad/s`); moving `1.6 N·m·s/rad` into URDF `<dynamics damping="1.6"/>` eliminated chatter (`0.00000 rad/s`).
   - Reducing DART `max_step_size` to `0.0005 s` eliminated solver-conditioning sag (`0.1393 m` -> `0.1426 m`, within `0.9 mm` and `0.06°` of Isaac's `0.1417 m`).
   - Raising URDF `<limit effort>` to `12.0 Nm` while enforcing the physical `2.5 Nm` net torque limit inside `ZoePDController` prevented DART from pre-clamping `JointForceCmd` at `2.5 Nm` before subtracting `-1.6 * dq` (which otherwise capped swing joints at `2.5/1.6 = 1.56 rad/s` and caused forward walking trips).

---

## 3. Verified Gate Summary (`S0–S4`)

| Gate | Description | Result | Key Raw Numbers |
|---|---|---|---|
| **S0 (M1)** | Unit tests + 500-step `reference_rollout.npz` parity | **PASS** | `32 passed, 1 skipped` (`onnxruntime` absent); NumPy MLP parity `max_abs_err = 5.960e-7`, `mean_abs_err = 8.820e-8`, single-step `4.768e-7` (`<= 1e-4`) |
| **S1 (M2)** | `hexa_rl.urdf` FK, mass, standing height vs Isaac | **PASS** | Mass `5.0000 kg`; 21-config FK `max_link_pos_err = 0.0001 mm`, `max_foot_tip_err = 0.0003 mm` (`<= 3 mm`), kinematic `h = 0.1477 m` |
| **S2 (M3/M4)** | 30 s headless stand (`effort`, `0.5 ms` DART) | **PASS** | `mean_h = 0.1426 m`, `min_h = 0.1426 m` (`0.142 ± 0.010 m`); `max_tilt = 0.028°` (`< 5.0°`); thigh/foot sag `-3.81°..-4.00°` / `-3.75°..-3.93°`; `vel_rms = 0.00003 rad/s` |
| **S3 (M4)** | Loaded step response vs `golden_step_response.json` | **PARTIAL PASS** | Rest chatter `0.00000 rad/s` (PASS); `6/9` full pass, `8/9` sag pass, `7/9` `tr` pass (`1.0–7.1%`). Remaining diffs: `NCCUP1 5°/10° tr` (`0.210s` Gz vs `0.330s` Isaac PhysX creep; sag PASS `0.484°/0.652°`) & `NFOOT1 10° sag` (`+12.738°` Gz 2.5 Nm clip vs `+11.545°` Isaac; `tr` PASS `7.1%`) |
| **S4 (M5)** | 10-run sim-to-sim eval across 6 conditions (51 runs) | **PASS** | **`0` falls across all 51 runs**: `c1_zero` `10/10` (`h=0.1429m, tilt=1.27°`); `c2_fwd` `10/10` (`vx=+0.1686 m/s`, Isaac `0.152`); `c3_yaw` `10/10` (`wz=+0.4377 rad/s`, Isaac `0.377`); `c4_strafe` `10/10` (`vy=+0.1352 m/s`, Isaac `0.114`); `c5_bwd` `10/10` (`vx=-0.1558 m/s`, Isaac `-0.127`); `stand30` `1/1` (`h=0.1430m, tilt=1.27°`) |

---

## 4. Remaining Work Before Nav2 & Field Hardware (Future M6–M7)

1. **M6 — Real/Full-Robot Integration & Nav2 Compatibility:** Bring back the stereo camera, LiDAR, and updated holonomic `DWBLocalPlanner` / `velocity_smoother` parameters on top of the validated legged URDF & 50 Hz RL stack.
2. **M7 — Hardware Deployment Prerequisites:**
   - Migrate from open-loop PWM servos to bidirectional 50 Hz bus servos (`position` + `velocity` readback on `/joint_states`).
   - Add an onboard 50+ Hz IMU aligned to REP-103 `base_link`.
   - Calibrate actuator `kp`, `kd`, and effort/velocity curve on physical servos before removing `NOT_FOR_HARDWARE` (`sim:=true` guard).
