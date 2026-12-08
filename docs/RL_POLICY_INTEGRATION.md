# Z.O.E. Hexapod — Isaac Lab RL Locomotion Policy Integration Guide

This document covers the complete **M0–M7 Gazebo sim-to-sim RL deployment and legged Nav2 stack** (`zoe_policy_sim` + `zoe_pd_controller`) running the Stage 2 locomotion policy exported from `/home/rithwik/SpdrBot-main/deploy/stage2_swtest/` inside **Ignition Gazebo Fortress 6.16.0 (ROS 2 Humble)**, along with verified benchmark gates (`S0–S4`, `M6`, `M7`), architectural decisions, Isaac-vs-Gazebo gaps, exact run commands, and remaining hardware deployment prerequisites.

*(Existing wheeled/hardware `rover` launches — `sim_navigation.launch.py`, `autonomous.launch.py`, `real_navigation.launch.py`, `real_autonomous.launch.py` — and all 17 `rover` tests remain untouched. `src/rover/rover/rl_policy_bridge.py` is deprecated in favor of `zoe_policy_sim`.)*

---

## 1. Implemented Gazebo RL & Legged Nav2 Stack (`M0–M7`)

| Milestone | Component | Package / File | Role |
|---|---|---|---|
| **M0–M1** | Policy artifacts & contract | `src/zoe_policy_sim/policy/stage2_swtest/`, `zoe_policy_sim/{contract.py, runners.py}` | SHA-256 verified `deploy.yaml`, `policy_mlp.npz`, `policy.onnx`, `reference_rollout.npz`; schema/joint-name/`sim:=true` validator; `NumpyMLPRunner` `(obs - obs_mean) / (sqrt(obs_var) + eps)` with `W0..W3` + `ELU`, optional `OnnxPolicyRunner` |
| **M1** | Obs, action & cmd pipeline | `zoe_policy_sim/{obs_builder.py, action_pipeline.py, command_handler.py}` | 63-D obs builder with `R_x(pi)` frame flip; exact `DelayedRateLimitedJointPositionAction` (`scale=0.5`, `6 deg/step` slew, `d=0..2` step delay); Isaac training command bounds + `0.5 s` timeout |
| **M2–M4** | 5.00 kg URDF & 1 kHz PD | `urdf/hexa_rl.urdf`, `src/zoe_pd_controller/` | Legs-only 5.0000 kg REP-103 URDF with 20 Isaac STLs, `0.010 m` foot spheres (`mu=0.5`), `urdf_damping=1.6`, `effort=12.0 Nm` headroom; C++ `ros2_control` `effort` plugin enforcing physical `2.5 Nm` net limit + `implicit_kd=1.6 * clamp(dq, ±4.71)` |
| **M3–M5** | Flat world, 50 Hz node, teleop | `worlds/flat_policy.sdf`, `launch/gz_policy.launch.py`, `zoe_policy_node.py`, `zoe_teleop.py` | DARTsim `0.5 ms` step (`max_step_size=0.0005`), ground `mu=mu2=1.0`; `STAND -> WALK -> SIT / FAULT` (>50° tilt, stale >0.25 s, NaN); 20 Hz keyboard teleop (`w/s/a/d/q/e`, arrows, `Space/x`, `+/-`) |
| **M6** | Terrain worlds, video & eval | `tools/{make_terrain_world.py, record_video.py, terrain_eval.py, m6_ablations.py}`, `zoe_policy_sim/foot_kinematics.py` | 16 SDF terrain worlds from Isaac `terrains.py` (`0.30 m` tread), chase-camera MP4 recorder, `h_local` and FK `h_foot_plane` evaluators, `steps_up_2cm` non-baseline ablations; see [`docs/M6_TERRAIN_REPORT.md`](M6_TERRAIN_REPORT.md) |
| **M7** | Sensorized legged Nav2 model | `urdf/hexa_rl_nav.urdf.xacro`, `worlds/sim_world_legged.sdf`, `config/{nav2_legged_overlay.yaml, fastdds_udp_only.xml}`, `launch/gz_nav2_legged.launch.py` | Configurable RPLidar A1M8 + RealSense D435 xacro mounts on the 5.00 kg legged chassis; `sim_world_legged.sdf` (`0.5 ms` DART); holonomic DWB + `velocity_smoother` + SLAM Toolbox; FastDDS UDPv4-only transport profile |
| **M7** | Nav2 sim support nodes & eval | `zoe_policy_sim/{sim_odom_tf.py, cmd_vel_mux.py, scan_tilt_filter.py}`, `tools/{test_scan_floor_tilt.py, nav2_eval.py}` | SIM-ONLY GT `/odom` + `odom -> base_footprint -> base_link` (3D attitude TF); `/cmd_vel_teleop` vs `/cmd_vel_nav_smoothed` priority mux (`0.5 s` timeout); scan-tilt floor filter; automated stopping, `nav20`, `obstacle10`, and `~9°` tilt-floor tests |

---

## 2. Key Engineering Decisions

1. **Base Frame Alignment (`R_x(pi)` flip):** Isaac's `hexa.usd` `base_link` is inverted (`-Z` up) and spawned with `rot_wxyz=(0,1,0,0)`, so policy inputs see `projected_gravity ≈ (0, 0, +1)` when level (`obs_mean[3:6] = [+0.0142, -0.0157, +0.9943]`). `hexa_rl.urdf` and `hexa_rl_nav.urdf.xacro` bake `R_x(pi) = diag(1, -1, -1)` into `base_link` (upright REP-103 `+X` fwd, `+Y` left, `+Z` up; `/imu` gravity `(0, 0, -1)`), and `ros_to_policy_body_frame(..., flip_x_pi=True)` converts IMU and `/cmd_vel` back to policy frame.
2. **`deploy.yaml` `command_limits` Export Defect:** `stage2_swtest/deploy.yaml` exported only the Stage 2 traversal group (`vx [0.1, 0.25], vy ±0.1, wz ±0.3`). `command_handler.py` uses the actual Isaac training bounds from `zoe_deploy/params.py` (`vx [-0.25, 0.30] m/s, vy [-0.20, 0.20] m/s, wz [-0.60, 0.60] rad/s`).
3. **DARTsim Effort Interface & Implicit Damping (`0.5 ms` step & `12 Nm` headroom):** Moving `kd=1.6` into URDF `<dynamics damping="1.6"/>` eliminated `1 ms` explicit-derivative chatter on tiny foot inertias (`4.8e-5 kg·m²`, `dq_rms` dropped from `3.89` to `0.00000 rad/s`); `max_step_size=0.0005 s` fixed solver sag (`0.1393 m` -> `0.1426 m` vs Isaac `0.1417 m`); raising URDF `<limit effort>` to `12.0 Nm` while `ZoePDController` enforces the physical `2.5 Nm` net limit prevented DART from capping swing speed at `2.5 / 1.6 = 1.5625 rad/s`. Every frozen parameter is documented in [`src/zoe_policy_sim/tools/sim_params_manifest.yaml`](../src/zoe_policy_sim/tools/sim_params_manifest.yaml).
4. **Holonomic DWB vs. MPPI Controller (M7):** Chose holonomic `dwb_core::DWBLocalPlanner` (`vx_samples: 10`, `vy_samples: 7`, `vtheta_samples: 11`, `10 Hz`) over `MPPIController` to keep CPU headroom available for concurrent 2 kHz DART physics + 1 kHz `ros2_control` + 50 Hz RL + SLAM Toolbox + camera/LiDAR rendering (`RTF ≈ 0.30x`). Removing `ObstacleFootprint` (whose `1.50` scale trapped DWB in an obstacle-inflation oscillation during smoke testing) and `GoalAlign`, and adding `Twirling.scale: 10.0` alongside `BaseObstacle`, `PathAlign`, `PathDist`, `GoalDist`, `RotateToGoal`, and `Oscillation` yielded clean holonomic paths.
5. **Footprint & Velocity Bounds (M7):** `SpdrBot-main/deploy/asset_report.json` neutral standing foot radii are `0.2157 m` at `0°, ±60°, ±120°, 180°`. Adding a `+0.0593 m` leg-swing margin gives a hexagonal footprint of circumscribed radius `0.275 m` (`[[0.275, 0.0], [0.138, 0.238], [-0.138, 0.238], [-0.275, 0.0], [-0.138, -0.238], [0.138, -0.238]]`) and consistent `inflation_radius: 0.42 m` (`cost_scaling_factor: 5.0`) on both local (`6×6 m`) and global costmaps. Nav2 and `velocity_smoother` enforce `vx ∈ [-0.12, 0.25] m/s`, `vy ∈ [-0.12, 0.12] m/s`, `wz ∈ [-0.40, 0.40] rad/s`, `xy_goal_tolerance: 0.15 m`, `yaw_goal_tolerance: 0.30 rad`.
6. **Measured/CAD Sensor Mounts & `~9°` Tilt Scan-Floor Mitigation (M7):**
   - `hexa_rl_nav.urdf.xacro` exposes `<xacro:arg>` offsets defaulting to measured/CAD positions above `base_link`: **RPLidar A1M8** at `(0.0, 0.0, 0.250) m` (matching `rover/urdf/hexa.urdf` `lidar_joint z=0.50` minus `wheel_fixed_joint z=0.25`; lower top-plate optical height `z=0.144 m` was also tested) with `8 Hz`, `360` samples, `0.15–12.0 m`, `stddev=0.01 m`; **RealSense D435** at `(+0.110, 0.0, +0.130) m` (from SpdrBot DCAM CAD `r=0.1097 m, z=0.1301 m`) with `640×480 @ 15 Hz`, `HFOV=1.211 rad`.
   - **SIM-ONLY Ground-Truth Odom & 3D Attitude TF (`zoe_sim_odom_tf`):** Reads Ignition `OdometryPublisher` (`/odom_gt_3d`), republishes `/odom` (`odom -> base_footprint`) with body-frame twist, publishes planar `odom -> base_footprint`, and (when `publish_3d_attitude_tf:=true`) publishes 3D `(z, roll, pitch)` on `base_footprint -> base_link` so Nav2's `VoxelLayer` and `zoe_scan_tilt_filter` know the true 3D LiDAR beam height and pitch.
   - **Scan-Tilt Filter (`zoe_scan_tilt_filter`):** Masks `/scan_raw` beams whose TF-projected endpoint height satisfies `z_end < 0.06 m` before republishing `/scan`, eliminating phantom floor obstacles during walking/slope pitch while preserving `slam_toolbox` compatibility.
7. **Command Multiplexer (`zoe_cmd_vel_mux`):** Arbitrates `/cmd_vel_teleop` (priority `100`, `0.5 s` timeout) over `/cmd_vel_nav_smoothed` (priority `50`, `0.5 s` timeout) -> `/cmd_vel`, emitting zero twist on timeout.
8. **FastDDS UDPv4-Only Profile (`config/fastdds_udp_only.xml`):** Under 16-node launch bursts on Humble, FastDDS shared-memory transport intermittently dropped `/controller_server/change_state` lifecycle responses; forcing UDPv4-only (`useBuiltinTransports=false`) eliminated service drops across evaluation runs.

---

## 3. Verified Gate Summary (`S0–S4`, `M6`, `M7`)

All numbers below are **VERIFIED** from saved JSON artifacts and command logs on **Ubuntu 22.04.5 LTS / ROS 2 Humble / Ignition Gazebo 6.16.0**.

| Gate / Milestone | Description | Result | Key Verified Raw Numbers |
|---|---|---|---|
| **S0 (M1)** | Unit tests + 500-step `reference_rollout.npz` parity | **PASS** | NumPy MLP parity `max_abs_err = 5.960e-7`, `mean_abs_err = 8.820e-8`, single-step `4.768e-7` (`<= 1e-4`); `onnxruntime` test skipped (not installed) |
| **S1 (M2)** | `hexa_rl.urdf` FK, mass, standing height vs Isaac | **PASS** | Mass `5.0000 kg`; 21-config FK `max_link_pos_err = 0.0001 mm`, `max_foot_tip_err = 0.0003 mm` (`<= 3 mm`), kinematic `h = 0.1477 m` |
| **S2 (M3/M4)** | 30 s headless stand (`effort`, `0.5 ms` DART) | **PASS** | `mean_h = 0.1426 m`, `min_h = 0.1426 m` (`0.142 ± 0.010 m`); `max_tilt = 0.028°` (`< 5.0°`); `vel_rms = 0.00003 rad/s` |
| **S3 (M4)** | Loaded step response vs `golden_step_response.json` | **PARTIAL PASS** | Rest chatter `0.00000 rad/s`; `6/9` full pass, `8/9` sag pass, `7/9` `tr` pass (`1.0–7.1%`); diffs: `NCCUP1 5°/10° tr` (`0.210 s` Gz vs `0.330 s` Isaac) & `NFOOT1 10° sag` (`+12.738°` vs `+11.545°`) |
| **S4 (M5)** | Flat-world 10-run eval across 6 conditions (`51` runs) | **PASS** | **`0` falls across all 51 runs** (`foot_mu=0.5`, `ground_mu=1.0`): `c1_zero` `10/10`, `c2_fwd` `+0.1686 m/s`, `c3_yaw` `+0.4377 rad/s`, `c4_strafe` `+0.1352 m/s`, `c5_bwd` `-0.1558 m/s`, `stand30` `1/1`. Friction sensitivity (`mu=0.4, 0.8, 1.2`, `60` runs): **`0` falls** |
| **M6** | 16 terrain worlds × 10 runs (`160` runs each metric) | **REPORT-ONLY** | **`h_local`:** `105/160` ok (`55` non-ok = `49` h-only + `3` h∩tilt overlap + `3` stall). **`h_foot_plane`:** `116/160` ok (`44` non-ok = `32` h_fp-only + `1` tilt-only + `11` stall). Validated 100% envelope: slopes `<= 10°` (`<= 12°` on `h_foot_plane`), steps up `<= 1 cm`, steps down `<= 3 cm` (`90%` at `4 cm` on `h_foot_plane`). See [`M6_TERRAIN_REPORT.md`](M6_TERRAIN_REPORT.md) |
| **M7a** | Scan-plane-hits-floor test at `pitch = +9.07°` (`4` cases) | **PASS (4/4)** | `lidar_z=0.250 m` (`h_lidar=0.3878 m`, analytic `2.460 m`): flat TF `30/30` front beams hit floor at median `2.366 m` -> **`532`** phantom lethal cells (`nearest x=2.125 m`) vs **`0`** phantom cells (`80` beams dropped) with 3D TF + filter. `lidar_z=0.144 m` (`h_lidar=0.2831 m`, analytic `1.796 m`): flat TF `30/30` front beams at median `1.731 m` -> **`739`** phantom cells (`nearest x=1.525 m`) vs **`0`** (`118` dropped) |
| **M7b** | Open-floor stopping distance (`3` speeds × `3` trials) | **REPORT-ONLY** | `vx=0.10 m/s`: `d_stop = 0.0166 ± 0.0075 m` (`t_settle = 0.360 s`, steady `0.113 m/s`); `vx=0.15 m/s`: `0.0304 ± 0.0081 m` (`0.489 s`, steady `0.167 m/s`); `vx=0.25 m/s`: `0.0658 ± 0.0025 m` (`0.403 s`, steady `0.279 m/s`) |
| **M7c** | Random Nav2 start/goal (`nav20`, `20` trials, `<= 0.20 m`, `<= 120 s`) | **REPORT-ONLY** | **`18/20` (`90.0%`, Wilson 95% CI `[69.9%, 97.2%]`)**, **`0` collisions**, **`0` falls**, `2` timeouts (`id=3` `err=1.129 m`, `id=14` `err=2.714 m`); ok mean err `0.113 m` (max `0.162 m`), ok mean dur `24.5 s`, min clearance `0.400 m` |
| **M7d** | Forced-obstacle Nav2 (`obstacle10`, `10` trials) | **REPORT-ONLY** | **`7/10` (`70.0%`, Wilson 95% CI `[39.7%, 89.2%]`)**, **`0` collisions**, **`1` fall** (`id=7` `FELL_FAULT` at `t=6.4 s`, `tilt=50.7°`), `2` timeouts (`id=8` `err=1.084 m`, `id=9` `err=0.887 m`); ok mean err `0.147 m` (max `0.184 m`), ok mean dur `32.6 s`, min clearance `0.336 m` |
| **M7e** | Full-stack loop jitter & RTF (`nav20` + `obstacle10`) | **REPORT-ONLY** | `nav20`: `mean RTF = 0.307x` (min `0.258x`), policy `sim_dt_mean = 20.55 ms`, `sim_p99 = 20.77 ms` mean (`29.10 ms` max), `wall_dt_median = 66.42 ms`, `wall_p99_vs_expected = 82.68 ms` (`129.10 ms` vs `20 ms`). `obstacle10`: `mean RTF = 0.297x` (min `0.281x`), `sim_dt_mean = 20.42 ms`, `sim_p99 = 18.58 ms` mean (`27.61 ms` max), `wall_dt_median = 68.06 ms`, `wall_p99_vs_expected = 85.24 ms` (`133.30 ms` vs `20 ms`) |

---

## 4. Isaac-vs-Gazebo Sim-to-Sim Gap (Verified vs. Untested Hypotheses)

- **Flat Ground (VERIFIED — tight parity):** Standing height matches Isaac within `0.9 mm` (`0.1426 m` vs `0.1417 m`, `0.028°` tilt), and steady-state velocity tracking across `mu ∈ {0.4, 0.5, 0.8, 1.2}` achieves `0` falls across `111` flat trials (`98–122%` of Isaac speeds).
- **Slopes & Descending Steps (VERIFIED):** Using posture-relative `h_foot_plane`, Gazebo reaches `100%` (10/10) on all slopes up to `±12°` and `90–100%` on descending steps up to `4 cm`, matching Isaac's `100%` survival (original `h_local` under-counted sloped/stepped bodies because `odom.z - surface_z(x, y)` drops whenever the body center crosses a riser or steep slope).
- **Ascending Steps `>= 2 cm`, Box-Grid & Rough Patch (VERIFIED gap; mechanism partially tested):** Gazebo drops to `30–50%` on `steps_up_2cm`, `0%` on `steps_up_3cm/4cm`, `20–40%` on `box_grid_4cm`, and `0%` on `rough_2p5cm` (vs Isaac Stage 2 `100%` survival, `91.5–99.9%` progress).
  - **Tested on `steps_up_2cm` only (non-baseline ablations, `m6_ablations_steps_up_2cm.json`):** Raising foot sphere radius `10 mm -> 20 mm` jumped `h_foot_plane` success from `30% -> 90%`; relaxing the controller torque clamp `2.5 Nm -> 5.0 Nm` jumped success from `30% -> 100%` (`1.2%` torque saturation vs `21.4%`); adding a `10 mm` tibia shank cylinder gave `40%` (`+10%`); using raw `5,810`-triangle `NFOOT` STL collision dropped RTF to `0.019x` and timed out in `STAND`.
  - **Untested hypotheses (INFERRED):** Whether larger foot curvature or PhysX-vs-DART TGS contact/drive compliance explains the `3–4 cm` riser, `box_grid_4cm`, and `rough_2p5cm` gaps remains untested on those worlds.
- **Legged Nav2 Failure Modes (VERIFIED from `m7_nav2_eval_results.json`):** `0` collisions across all `30` runs. The `4` timeouts (`nav20` `id=3, 14`; `obstacle10` `id=8, 9`) stalled at `0.89–2.71 m` from goal with `min_clearance >= 0.336 m` (local-minima / slow replanning oscillation under bounded legged speeds); `obstacle10 id=7` tripped `FELL_FAULT` (`max_tilt = 50.7°` at `t = 6.4 s`, `clearance = 0.628 m`) during an aggressive early maneuver away from an obstacle.

---

## 5. Exact Run Commands & Video Paths

Source ROS 2 Humble and the workspace before every command:
```bash
source /opt/ros/humble/setup.bash
source install/setup.bash
```

- **GUI RL walking with keyboard teleop (flat world):**
  ```bash
  # Terminal 1
  ros2 launch zoe_policy_sim gz_policy.launch.py gui:=true
  # Terminal 2
  ros2 run zoe_policy_sim zoe_teleop
  ```
- **Legged RL + RPLidar A1 + RealSense D435 + SLAM Toolbox + Nav2 (with Gazebo GUI & RViz2):**
  ```bash
  ros2 launch zoe_policy_sim gz_nav2_legged.launch.py gui:=true open_rviz:=true
  # Optional keyboard override (takes priority over Nav2 via zoe_cmd_vel_mux):
  ros2 run zoe_policy_sim zoe_teleop --ros-args -r /cmd_vel:=/cmd_vel_teleop
  ```
- **M6 terrain generation & evaluation:**
  ```bash
  python3 src/zoe_policy_sim/tools/make_terrain_world.py --all
  python3 src/zoe_policy_sim/tools/terrain_eval.py --all --runs 10 --workers 2
  python3 src/zoe_policy_sim/tools/terrain_eval.py --all --runs 10 --workers 2 --height-metric h_foot_plane --no-video --out src/zoe_policy_sim/test/terrain_eval_foot_plane_results.json
  ```
- **M7 benchmarks (scan-tilt floor check, stopping distance, 20-pair Nav2, 10-pair obstacle avoidance):**
  ```bash
  python3 src/zoe_policy_sim/tools/test_scan_floor_tilt.py
  python3 src/zoe_policy_sim/tools/nav2_eval.py --mode stopping
  python3 src/zoe_policy_sim/tools/nav2_eval.py --mode nav20 --workers 2
  python3 src/zoe_policy_sim/tools/nav2_eval.py --mode obstacle10 --workers 2 --resume
  ```
- **Full automated unit test regression (wheeled `rover` + legged `zoe_policy_sim`):**
  ```bash
  python3 -m pytest -v src/rover/test/ src/zoe_policy_sim/test/
  ```
- **Recorded Evaluation Videos (kept out of git via `.gitignore` `*.mp4`):**
  - M6 terrain chase-cam videos (`160` MP4s, `173.54 MB`): `/tmp/zoe_m6_videos/<world>_run<0..9>.mp4`
  - M7 Nav2 chase-cam videos (`10` MP4s: `nav20_run0..4.mp4` and `obstacle10_run0..4.mp4`, `640×360 @ 12 fps`): `/tmp/zoe_m7_videos/`

---

## 6. Unverified Items & Real-Hardware Deployment Prerequisites

The following are **NOT yet verified** on physical hardware and block field deployment:
1. **Bidirectional 50 Hz Servo Bus:** Current `src/rover/rover/esp.py` is open-loop write-only at `115200` baud; closed-loop RL requires bidirectional `position` + `velocity` readback on `/joint_states` (e.g., Waveshare ST3215 1 Mbaud bus) and calibrated actuator `kp`, `kd`, and torque/velocity curves.
2. **Onboard IMU & Non-GT Odometry:** `zoe_sim_odom_tf` is strictly **SIM-ONLY** (uses Gazebo `OdometryPublisher` ground truth). Real hardware requires an onboard 50+ Hz IMU aligned to REP-103 `base_link` plus IMU/leg/LiDAR odometry fusion (e.g., `robot_localization` EKF) to supply both `/odom` and `base_footprint -> base_link` pitch/roll for `zoe_scan_tilt_filter`.
3. **Physical Sensor Mounting Verification:** Default `lidar_z=0.250 m` and `camera=(+0.110, 0.0, +0.130) m` come from `rover/urdf/hexa.urdf` and SpdrBot CAD; physical bracket heights, center-of-mass shift, and LiDAR cable occlusion must be re-measured once hardware mounts are finalized.
4. **Hardware Safety Gate:** `stage2_swtest/deploy.yaml` is tagged `NOT_FOR_HARDWARE` and refused unless `sim:=true`. A hardware-calibrated export plus physical E-stop/current-limit bench tests are required before removing the guard.
5. **ONNX Runtime Parity on Host:** `onnxruntime` is not installed in this Python 3.10 environment, so `test_onnx_parity_with_reference_rollout` is currently skipped (NumPy MLP runner parity is verified to `5.96e-7`).
