# Z.O.E. Hexapod — Independent Readiness Audit (`B1–B9`)

**Branch:** `feature/isaac-policy-gazebo`  
**Audited M7 Commit:** `5850003` (`M7: sensorized legged Nav2 stack, tilt-floor filter, benchmarks, and docs`; parent M6 commit `785966c`, M5 commit `4921647`, M4 commit `40584da`, M3 commit `6a2dabf`, M2 commit `ef5820f`, M1 commit `63bafc8`, M0 commit `e25046d`, `main` commit `997d993`)  
**Policy Under Test:** `src/zoe_policy_sim/policy/stage2_swtest/` (`model_2998.pt` export; `NOT_FOR_HARDWARE_UNCALIBRATED`)  
**Frozen Baseline Preserved:** Zero edits to `src/rover/`, `hexa_rl.urdf`, `flat_policy.sdf`, `controllers_effort.yaml`, `sim_params_manifest.yaml`, or `/home/rithwik/SpdrBot-main` (read-only).  
**Evidence Legend:** Every measurement, hash, and pass/fail result below is **VERIFIED** directly from saved JSON artifacts, `pytest`, `pxr`, `git`, and process profiling; physical-hardware extrapolations and untested terrain hypotheses are marked **INFERRED**.

---

## B1. Clean Checkout, Bundle Backup & README-Only Audit

- **M7 Commit & Bundle Backup (VERIFIED):**
  - M7 was already committed at `5850003` (and pushed to `origin/feature/isaac-policy-gazebo` per the preceding user request before this audit began).
  - Created and verified full-history bundle backup one level above the workspace:  
    `/home/rithwik/gz-hexa-final-m7-5850003.bundle` (`557` objects, `6` refs including `5850003333c1764a804837643fa905ea5f7f0bae`; `git bundle verify` -> `okay`).
- **Clean Checkout Build, Tests & Headless Walk in `/tmp/clean_ws` (VERIFIED):**
  - Cloned `feature/isaac-policy-gazebo` (`5850003`) to `/tmp/clean_ws` and built from scratch with temporary bases (`colcon build --symlink-install --build-base /tmp/clean_b --install-base /tmp/clean_i`) -> all **5** packages (`rover_interfaces`, `rplidar_ros`, `zoe_pd_controller`, `rover`, `zoe_policy_sim`) built cleanly (exit `0`).
  - Unit tests (`python3 -m pytest -v src/rover/test/ src/zoe_policy_sim/test/`): **`42 passed, 1 skipped` (`0.68 s`)** (`test_onnx_parity_with_reference_rollout` skipped due to absent `onnxruntime`).
  - Headless end-to-end launch (`gz_policy.launch.py`, stand ramp `2.0 s` + `10.0 s` forward walk at `vx = 0.15 m/s`): **PASS** (`500` samples, `sim_dur = 9.98 s`, net displacement `1.604 m`, `mean_h = 0.1349 m`, `max_tilt = 9.18°`, final mode `WALK`).
- **Adversarial List of Undocumented / Inaccurate Steps Needed vs. `README.md` (VERIFIED):**
  1. **Wrong clone directory nesting (`README.md:178-180`):** README tells users to run `mkdir -p ~/zoe_ros2_ws/src && cd ~/zoe_ros2_ws/src && git clone ... .`. Because the repository root ALREADY contains `src/`, cloning into `~/zoe_ros2_ws/src` creates `~/zoe_ros2_ws/src/src/` and breaks `colcon build` unless cloned directly into `~/zoe_ros2_ws`.
  2. **Wrong default git branch (`README.md:180`):** `git clone` without `--branch feature/isaac-policy-gazebo` checks out `main` (`997d993`), which does **not** contain `zoe_policy_sim` or `zoe_pd_controller`.
  3. **Missing system/ROS dependencies (`README.md:173-174`):** Prerequisites omit `ros-humble-ign-ros2-control`, `ros-humble-ros2-control`, `ros-humble-ros2-controllers`, `ros-humble-controller-manager`, `ros-humble-joint-state-broadcaster`, `ros-humble-xacro`, and Python `scipy` (used in tools/audits).
  4. **Stale package & test counts (`README.md:187, 264-265`):** Comments and the Empirical Verification table still claim `All 3 packages (rover_interfaces, rplidar_ros, rover)` and `17 / 17 PASS`, contradicting the actual 5-package workspace and `42 passed, 1 skipped` badge/pytest command.
  5. **Undocumented headless launch arguments (`README.md:236`):** Quick Start only shows `gui:=true` and omits `gui:=false headless:=true` (required for headless execution), `stand_ramp_sec`, `delay`, `runtime_dir`, and `OPENBLAS_NUM_THREADS=1` (critical CPU fix discovered in **B6**).
  6. **Undocumented `/cmd_vel` driver for headless walk:** `zoe_teleop` requires an interactive TTY; headless scripted walking requires publishing `/cmd_vel` at `> 2 Hz` (to avoid `0.5 s` timeout) after waiting for `/zoe_policy/mode == WALK`.

---

## B2. Independent Reproduction of Gate S2 and Gate S4

Executed via [`audit_b2_b3_b7.py`](../src/zoe_policy_sim/tools/audit_b2_b3_b7.py) (`--mode b2`) with **new random seeds (`202600..202625`)** and **new random spawn headings** (`default_rng(20261208)` for S2, `default_rng(20261209)` for S4) -> [`b2_repro_results.json`](../src/zoe_policy_sim/test/b2_repro_results.json):

| Gate / Condition | Runs | Falls | New Audit Value | Committed Value (`sim2sim_eval_results.json` / M4) | Delta vs Committed | > 15% Diff? | Status |
|---|---:|---:|---:|---:|---:|---|---|
| **S2 Stand (30 s, effort)** | 5 | 0 | `h = 0.1426 m`, `tilt = 0.028°`, `v_rms = 6.7e-7 rad/s` | `h = 0.1426 m`, `tilt = 0.028°`, `v_rms = 3.0e-5 rad/s` | `+0.00%` | No | **PASS** |
| **S4 `c1_zero`** | 5 | 0 | `h = 0.1430 m`, `max_tilt = 1.27°` | `h = 0.1429 m`, `max_tilt = 1.27°` | `+0.01%` | No | **PASS** |
| **S4 `c2_fwd` (`+0.15 m/s`)** | 5 | 0 | `vx = +0.1688 m/s` (`h = 0.1351 m`, `tilt = 9.00°`) | `vx = +0.1686 m/s` | `+0.10%` | No | **PASS** |
| **S4 `c3_yaw` (`+0.40 rad/s`)** | 5 | 0 | `wz = +0.4319 rad/s` (`h = 0.1353 m`, `tilt = 4.79°`) | `wz = +0.4377 rad/s` | `-1.31%` | No | **PASS** |
| **S4 `c4_strafe` (`+0.12 m/s`)** | 5 | 0 | `vy = +0.1377 m/s` (`h = 0.1351 m`, `tilt = 4.62°`) | `vy = +0.1352 m/s` | `+1.88%` | No | **PASS** |
| **S4 `c5_bwd` (`-0.12 m/s`)** | 5 | 0 | `vx = -0.1569 m/s` (`h = 0.1361 m`, `tilt = 5.76°`) | `vx = -0.1558 m/s` | `-0.72%` | No | **PASS** |
| **S4 `stand30`** | 1 | 0 | `h = 0.1427 m`, `max_tilt = 1.25°` | `h = 0.1430 m`, `max_tilt = 1.27°` | `-0.21%` | No | **PASS** |

**Finding (VERIFIED):** Zero conditions differed by `> 15%` (max difference `+1.88%` on `c4_strafe`); `0` falls across all `31` new episodes. S2 and S4 are highly reproducible across arbitrary spawn headings.

---

## B3. One-Factor-at-a-Time Sensitivity Sweeps vs. Isaac Lab

Executed via [`audit_b2_b3_b7.py`](../src/zoe_policy_sim/tools/audit_b2_b3_b7.py) (`--mode b3`) -> [`b3_sensitivity_results.json`](../src/zoe_policy_sim/test/b3_sensitivity_results.json) (`5` runs × `4` directions = `20` runs per level; `240` new runs + `60` verified friction runs from [`friction_sensitivity_results.json`](../src/zoe_policy_sim/test/friction_sensitivity_results.json) = **`300` runs total, `0` falls**). Isaac numbers **VERIFIED** from `/home/rithwik/SpdrBot-main/paper/data/sensitivity_results.json` (`sensitivity.flat`).

- **Earlier Pre-Effort-Headroom Finding (VERIFIED from M5 commit `4921647` & `M6_TERRAIN_REPORT.md`):** Before raising URDF `<limit effort>` to `12.0 Nm` (while `ZoePDController` enforces the physical `2.5 Nm` net torque clamp), DART pre-clipped `JointForceCmd` at `2.5 Nm` before subtracting `-1.6 * dq`, capping swing speed at `2.5 / 1.6 = 1.5625 rad/s`. Under that parity bug, `foot_mu = 0.5` scored **`5/10` pass (`4/10` falls)** on `c2_fwd`, and `foot_mu = 0.8` suffered `9/10` falls.

| Factor | Level | Gazebo `c2_fwd` (`vx`, falls) | Gazebo `c3_yaw` (`wz`, falls) | Gazebo `c4_strafe` (`vy`, falls) | Gazebo `c5_bwd` (`vx`, falls) | Isaac `sensitivity.flat` Comparison (`c2_fwd` / `c4_yaw` surv & speed) |
|---|---|---:|---:|---:|---:|---|
| **Delay** | `d=0` | `+0.1668` (`0/5`) | `+0.4317` (`0/5`) | `+0.1363` (`0/5`) | `-0.1581` (`0/5`) | `baseline` (`d∈[0,2]` DR): `100%` surv, `vx=+0.1530`, `wz=+0.3780` |
| **Delay** | `d=1` | `+0.1533` (`0/5`) | `+0.4021` (`0/5`) | `+0.1242` (`0/5`) | `-0.1501` (`0/5`) | `delay_+1` (`d∈[1,3]`): **`83.9%`** / `84.1%` surv, `vx=+0.1294`, `wz=+0.3086` |
| **Delay** | `d=2` | `+0.1429` (`0/5`) | `+0.3662` (`0/5`) | `+0.1131` (`0/5`) | `-0.1378` (`0/5`) | `delay_+2` (`d∈[2,4]`): **`70.8%`** / `71.1%` surv, `vx=+0.1095`, `wz=+0.2559` |
| **Delay** | `d=3` | `+0.1306` (`0/5`) | `+0.3357` (`0/5`) | `+0.1018` (`0/5`) | `-0.1249` (`0/5`) | `delay_+3` (`d∈[3,5]`): **`62.8%`** / `62.8%` surv, `vx=+0.0959`, `wz=+0.2181` |
| **Friction** | `mu=0.4` | `+0.1617` (`0/5`) | `+0.4370` (`0/5`) | `+0.1331` (`0/5`) | `-0.1544` (`0/5`) | `friction_0.25`: `100%` surv, `vx=+0.1542`, `wz=+0.3885` |
| **Friction** | `mu=0.8` | `+0.1619` (`0/5`) | `+0.4197` (`0/5`) | `+0.1302` (`0/5`) | `-0.1372` (`0/5`) | *(between `0.25` and `1.50`, `100%` surv)* |
| **Friction** | `mu=1.2` | `+0.1591` (`0/5`) | `+0.4119` (`0/5`) | `+0.1226` (`0/5`) | `-0.1244` (`0/5`) | `friction_1.50`: `100%` surv, `vx=+0.1519`, `wz=+0.3702` |
| **Total Mass** *(uniform scale)* | `4.0 kg` | `+0.1707` (`0/5`) | `+0.4435` (`0/5`) | `+0.1396` (`0/5`) | `-0.1638` (`0/5`) | `mass_4.0kg`: `100%` surv, `vx=+0.1565`, `wz=+0.3886` |
| **Total Mass** | `5.0 kg` | `+0.1695` (`0/5`) | `+0.4358` (`0/5`) | `+0.1367` (`0/5`) | `-0.1583` (`0/5`) | `mass_5.0kg`: `100%` surv, `vx=+0.1536`, `wz=+0.3786` |
| **Total Mass** | `6.0 kg` | `+0.1662` (`0/5`) | `+0.4355` (`0/5`) | `+0.1306` (`0/5`) | `-0.1476` (`0/5`) | `mass_6.0kg`: `100%` surv, `vx=+0.1513`, `wz=+0.3732` |
| **Foot Radius** | `5 mm` | `+0.1653` (`0/5`) | `+0.4300` (`0/5`) | `+0.1346` (`0/5`) | `-0.1577` (`0/5`) | *Not swept in Isaac (`convexHull` fixed)* |
| **Foot Radius** | `10 mm` | `+0.1693` (`0/5`) | `+0.4384` (`0/5`) | `+0.1355` (`0/5`) | `-0.1578` (`0/5`) | *(Gazebo baseline)* |
| **Foot Radius** | `20 mm` | `+0.1718` (`0/5`) | `+0.4414` (`0/5`) | `+0.1365` (`0/5`) | `-0.1560` (`0/5`) | *Flat ground insensitive; `steps_up_2cm` jumps `30% -> 90%`* |
| **Obs Noise** *(Isaac `Unoise`)* | `1x` | `+0.1615` (`0/5`) | `+0.4024` (`0/5`) | `+0.1266` (`0/5`) | `-0.1449` (`0/5`) | *(Training baseline noise)* |
| **Obs Noise** | `2x` | `+0.1479` (`0/5`) | `+0.3632` (`0/5`) | `+0.1044` (`0/5`) | `-0.1243` (`0/5`) | `obs_noise_x2`: `100%` surv, `vx=+0.1430`, `wz=+0.3407` |

**Adversarial Comparison Note (VERIFIED):**
- On **friction, mass, and `2x` observation noise**, Gazebo tracks Isaac's exact directional slopes (`-2.6%` speed from `4 -> 6 kg`, `-11%` to `-23%` speed at `2x` obs noise, `100%` survival everywhere).
- On **delay**, Gazebo shows monotonic **`~-8%` speed loss per step** (`+0.1668 -> +0.1306 m/s`, `-21.7%` at `d=3`) with **`0/5` falls**, whereas Isaac's `delay_+1/+2/+3` drops survival to `83.9% / 70.8% / 62.8%`. Two verified reasons: (1) Isaac's `delay_+k` adds `+k` on top of `[0, 2]` DR (producing delays `3..5` steps = `60–100 ms`), whereas Gazebo's `d=0..3` tests exact fixed integer steps `0..3`; (2) Gazebo's flat-ground tests do not inject Isaac's random pushes/DR mass+kp perturbations simultaneously.

---

## B4. Foot Collision Geometry Audit (`hexa.usd` via `pxr` + `NFOOT1.stl`)

Verified via Isaac Sim `pxr` (`Usd.TraverseInstanceProxies()`) on `/home/rithwik/SpdrBot-main/hexapod/hexa/hexa.usd` and direct triangle/hull analysis of `NFOOT1.stl` -> [`b4_foot_geometry_audit.json`](../src/zoe_policy_sim/test/b4_foot_geometry_audit.json):

- **Exact Isaac USD Collision Shape (VERIFIED):**
  - Every `NFOOT1..6` has an instanceable collision Xform `/hexa/NFOOT*/collisions` with schemas `PhysicsCollisionAPI`, `PhysicsMeshCollisionAPI`, `PhysxMeshMergeCollisionAPI`, `CollectionAPI:collisionmeshes`, and **`approximation = "convexHull"`** (matching `hexa/config.yaml` `collider_type: convex_hull`).
  - Child mesh `/hexa/NFOOT*/collisions/NFOOT*_collision/mesh` contains the full tibia STL (`5,810` triangles, `2,823` unique vertices -> convex hull of `427` vertices / `850` faces), with no custom `PhysxCollisionAPI` `contactOffset`/`restOffset` overrides.
- **Measured `NFOOT1.stl` Distal Geometry (VERIFIED):**
  - Distal `0–3 mm` from tip: max radial extent `5.99 mm` (`width_x = 9.68 mm, width_y = 11.49 mm`).
  - Distal `3–6 mm`: max radial `7.98 mm`; `6–10 mm`: `8.54 mm`; `10–15 mm`: `9.06 mm`; `15–25 mm`: **`10.41 mm`** (`width_y = 20.0 mm`); `25–40 mm`: **`15.40 mm`**; main tibia shank (`40–80 mm`): **`28.04 mm`** (overall shank `20–120 mm` mean radial `17.48 mm`, max `38.25 mm`).
- **Which Gazebo Geometry Matches `hexa.usd`?**
  - **Neither `10 mm` sphere nor `20 mm` sphere is an exact match:** the actual CAD distal tip (`0–10 mm`) has radius **`~6–8.5 mm`** (closest to the `10 mm` Gazebo sphere), **NOT `20 mm`**. However, the USD **`convexHull`** spans the **entire tapered tibia** (`10.4 mm` radius at `15–25 mm`, `15.4 mm` at `25–40 mm`, widening smoothly into the `28–38 mm` proximal shank without any concave notch).
  - **Why `20 mm` sphere got `90%` vs `tibia_shank` (`10 mm` sphere + `10 mm` cylinder) `40%` on `steps_up_2cm` (INFERRED from verified geometry):** A `10 mm` sphere/cylinder presents a vertical face `<= 10 mm` above the ground, so a `20 mm` vertical riser strikes the upper hemisphere or vertical cylinder wall head-on (horizontal blocking normal), whereas a `20 mm` sphere's lower curved surface contacts a `20 mm` riser edge below its equator, generating an upward camming normal that rides over the riser — mimicking the tapered convex hull edge of `hexa.usd`.
- **Hardware Requirements Implied by the Policy (physical foot tip is UNMEASURED):**
  1. **Effective Rounded Foot Tip Radius:** Fit a smooth hemispherical/tapered rubber or TPU foot cap of **`R_tip = 12–18 mm`** (`>= 10 mm` minimum to prevent sharp-edge riser snagging; `<= 20 mm` maximum to preserve standing kinematics without distorting foot-tip radius `0.2157 m`).
  2. **Distal Tibia Clearance & Taper:** Keep the lower **`>= 40 mm`** of the tibia smoothly tapered (`<= 15°` half-angle from the tip cap, zero protruding fasteners, zip-ties, or sharp step shoulders) so risers up to `2–4 cm` deflect smoothly rather than hooking the shank.
  3. **Tip Friction Material:** High-friction compliant elastomer (`μ ∈ [0.6, 1.0]`, e.g., Shore 60A–70A rubber/TPU); B3 verified flat locomotion is insensitive across `μ ∈ [0.4, 1.2]` once actuator effort headroom is met.
  4. **Measure Real Tibia Before Hardware Tests:** Physically caliper the actual 3D-printed/machined `NFOOT` tip radius and length (`166.1 mm` CAD) before running any non-flat hardware trials.

---

## B5. M6 Transparency: Dual-Metric 16-World Table & Ablations

- **Metric Change Provenance (VERIFIED):**
  - Original evaluation (`terrain_eval_results.json`) scored falls using `h_local = odom.z - surface_z(x, y) < 0.08 m`.
  - Commit **`785966c`** (`M6: terrain benchmark worlds, foot-plane re-score, ablations, and friction sensitivity`) added [`foot_kinematics.py`](../src/zoe_policy_sim/zoe_policy_sim/foot_kinematics.py) (`h_foot_plane` = base height above mean Z of the 3 lowest FK foot tips) and wrote a **separate** artifact [`terrain_eval_foot_plane_results.json`](../src/zoe_policy_sim/test/terrain_eval_foot_plane_results.json) while **preserving** the original [`terrain_eval_results.json`](../src/zoe_policy_sim/test/terrain_eval_results.json) unchanged.
- **Rationale & Overlap (VERIFIED):**
  - On `slope_up_12deg` and `steps_down_4cm`, an upright robot straddling a step riser or steep ramp has its body center `(x, y)` over a higher surface point than its support feet, causing `h_local` to dip below `0.08 m` even when legs are fully extended (`slope_up_12deg`: `30%` `h_local` vs **`100%`** `h_foot_plane`; `steps_down_4cm`: `60%` vs **`90%`**).
  - Exact failure/overlap counts (`160` runs each):
    - `h_local`: `105` ok, **`55`** non-ok = `49` height-only + `3` height∩tilt overlap (`steps_down_4cm`) + `0` tilt-only + `3` stall-only (`rough_2p5cm`).
    - `h_foot_plane`: `116` ok, **`44`** non-ok = `32` height-only + `0` overlap + `1` tilt-only (`steps_down_4cm`) + `11` stall-only (`steps_up_3cm`: `3`, `steps_up_4cm`: `1`, `rough_2p5cm`: `7`).
- **Publication Recommendation:** Publish **`h_foot_plane`** as the primary physical posture metric (since `h_local` is geometrically biased by terrain slope/riser step discontinuities) **AND always report `h_local` alongside it in the table/appendix** for full transparency — never silently overwrite `h_local`.

### Full 16-World Dual-Metric Table (`10` runs/world, all `160/160` MP4s verified on disk under `/tmp/zoe_m6_videos/`)

| World | `h_local` Succ% / Surv% / Prog% | `h_local` Tilt (mean/max) | `h_foot_plane` Succ% / Surv% / Prog% | `h_foot_plane` Tilt (mean/max) | Isaac Stage 2 (Surv / Prog) | Video Path (`10/10` on disk) |
|---|---:|---:|---:|---:|---|---|
| `steps_up_1cm` | `100.0 / 100.0 / 100.1%` | `5.04° / 14.5°` | `100.0 / 100.0 / 100.1%` | `5.27° / 15.3°` | `100% / 101.9%` | `/tmp/zoe_m6_videos/steps_up_1cm_run0..9.mp4` |
| `steps_up_2cm` | `50.0 / 50.0 / 75.8%` | `7.03° / 44.5°` | `30.0 / 30.0 / 76.1%` | `7.21° / 41.3°` | `100% / 98.2%` | `/tmp/zoe_m6_videos/steps_up_2cm_run0..9.mp4` |
| `steps_up_3cm` | `0.0 / 0.0 / 48.2%` | `8.69° / 40.2°` | `0.0 / 30.0 / 56.7%` | `11.70° / 44.7°` | `100% / 93.2%` | `/tmp/zoe_m6_videos/steps_up_3cm_run0..9.mp4` |
| `steps_up_4cm` | `0.0 / 0.0 / 40.8%` | `9.16° / 38.2°` | `0.0 / 10.0 / 39.6%` | `10.72° / 48.2°` | `100% / 96.0%` | `/tmp/zoe_m6_videos/steps_up_4cm_run0..9.mp4` |
| `steps_down_1cm` | `100.0 / 100.0 / 100.0%` | `4.63° / 10.4°` | `100.0 / 100.0 / 100.0%` | `4.55° / 9.2°` | `100% / 101.4%` | `/tmp/zoe_m6_videos/steps_down_1cm_run0..9.mp4` |
| `steps_down_2cm` | `100.0 / 100.0 / 100.1%` | `5.06° / 14.2°` | `100.0 / 100.0 / 100.1%` | `5.05° / 15.0°` | `100% / 102.5%` | `/tmp/zoe_m6_videos/steps_down_2cm_run0..9.mp4` |
| `steps_down_3cm` | `100.0 / 100.0 / 100.1%` | `6.01° / 14.8°` | `100.0 / 100.0 / 100.1%` | `6.10° / 27.1°` | `100% / 101.5%` | `/tmp/zoe_m6_videos/steps_down_3cm_run0..9.mp4` |
| `steps_down_4cm` | `60.0 / 60.0 / 81.9%` | `8.72° / 178.0°` | `90.0 / 90.0 / 94.5%` | `7.06° / 53.2°` | `100% / 100.2%` | `/tmp/zoe_m6_videos/steps_down_4cm_run0..9.mp4` |
| `slope_up_5deg` | `100.0 / 100.0 / 100.0%` | `6.29° / 15.7°` | `100.0 / 100.0 / 100.1%` | `6.30° / 15.7°` | `100% / 93.5–103.7%` | `/tmp/zoe_m6_videos/slope_up_5deg_run0..9.mp4` |
| `slope_up_10deg` | `100.0 / 100.0 / 100.1%` | `9.74° / 23.3°` | `100.0 / 100.0 / 100.0%` | `9.65° / 22.4°` | `100% / 97.1%` | `/tmp/zoe_m6_videos/slope_up_10deg_run0..9.mp4` |
| `slope_up_12deg` | `30.0 / 30.0 / 83.7%` | `12.82° / 46.5°` | `100.0 / 100.0 / 90.3%` | `16.64° / 42.0°` | `100% / 97.1–103.2%` | `/tmp/zoe_m6_videos/slope_up_12deg_run0..9.mp4` |
| `slope_down_5deg` | `100.0 / 100.0 / 100.0%` | `5.19° / 11.0°` | `100.0 / 100.0 / 100.0%` | `5.16° / 10.6°` | `100% / 103.6%` | `/tmp/zoe_m6_videos/slope_down_5deg_run0..9.mp4` |
| `slope_down_10deg` | `100.0 / 100.0 / 100.0%` | `6.97° / 15.8°` | `100.0 / 100.0 / 100.0%` | `6.95° / 15.4°` | `100% / 105.9%` | `/tmp/zoe_m6_videos/slope_down_10deg_run0..9.mp4` |
| `slope_down_12deg` | `90.0 / 90.0 / 99.0%` | `8.15° / 31.4°` | `100.0 / 100.0 / 100.0%` | `8.07° / 24.5°` | `100% / 105.4–105.9%` | `/tmp/zoe_m6_videos/slope_down_12deg_run0..9.mp4` |
| `box_grid_4cm` | `20.0 / 20.0 / 50.5%` | `7.50° / 40.0°` | `40.0 / 40.0 / 68.1%` | `6.92° / 34.5°` | `100% / 91.5%` | `/tmp/zoe_m6_videos/box_grid_4cm_run0..9.mp4` |
| `rough_2p5cm` | `0.0 / 30.0 / 41.7%` | `7.17° / 38.7°` | `0.0 / 70.0 / 38.6%` | `6.53° / 25.7°` | `100% / 99.9%` | `/tmp/zoe_m6_videos/rough_2p5cm_run0..9.mp4` |

### M6 `steps_up_2cm` Non-Baseline Ablations ([`m6_ablations_steps_up_2cm.json`](../src/zoe_policy_sim/test/m6_ablations_steps_up_2cm.json))
- **Baseline (`r=10 mm` sphere, `2.5 Nm`):** `30.0%` (`h_fp`) / `50.0%` (`h_local` sep run), `76.1%` prog, `21.4%` torque sat.
- **`foot_sphere_20mm` (`r=20 mm` sphere, `2.5 Nm`):** **`90.0% / 90.0%`**, `98.3%` prog, `6.14° / 20.3°` tilt, `17.9%` sat.
- **`foot_tibia_shank` (`r=10 mm` sphere + `r=10 mm` shank cylinder, `2.5 Nm`):** `40.0%` succ / `50.0%` surv, `79.9%` prog, `6.56° / 32.3°` tilt, `19.9%` sat.
- **`torque_clamp_5nm` (`r=10 mm` sphere, `5.0 Nm` clamp):** **`100.0% / 100.0%`**, `100.0%` prog, `4.32° / 9.8°` tilt, **`1.2%`** sat.
- **`foot_mesh_collision` (raw `5,810`-tri `NFOOT1..6.stl`):** **Timed out in `STAND`** (`RTF = 0.019x`, advancing `0.155 s` in `8 s` wall time in DART).

---

## B6. Timing Audit, CPU Starvation Root Cause, 1-Worker `nav20`, & Jetson Script

Measured via [`timing_audit.py`](../src/zoe_policy_sim/tools/timing_audit.py) -> [`b6_timing_audit_results.json`](../src/zoe_policy_sim/test/b6_timing_audit_results.json) & [`b6_openblas_fix_results.json`](../src/zoe_policy_sim/test/b6_openblas_fix_results.json):

| Configuration (1 Worker) | RTF | `sim_p99` / `max` Err | `wall_p99` (vs med / vs 20 ms) | `zoe_policy_node` CPU | `ign_gazebo` CPU | Total Stack CPU | `/js` / `/clock` Hz |
|---|---:|---:|---:|---:|---:|---:|---:|
| **(a) Policy-only (default OpenBLAS)** | `0.701x` | `2.01 / 3.50 ms` | `15.33 / 24.48 ms` | **`2,959.3%`** (`39` thr) | `87.3%` | `3,077.1%` | `993 / 1955 Hz` |
| **(b) Nav2 + SLAM (default OpenBLAS)** | `0.326x` | `8.43 / 16.50 ms` | `55.27 / 96.01 ms` | **`2,757.9%`** | `91.0%` | `3,100.3%` | `994 / 1978 Hz` |
| **(c1) Policy-only + `OPENBLAS_NUM_THREADS=1`** | **`0.982x`** | **`0.00 / 0.00 ms`** (`1.3e-12`) | **`0.91 / 1.13 ms`** | **`98.9%`** | `86.3%` | **`222.4%`** | `1000 / 2000 Hz` |
| **(c2) Nav2 + SLAM + `OPENBLAS_NUM_THREADS=1`** | **`0.956x`** | **`0.50 / 1.50 ms`** | **`6.83 / 7.62 ms`** | **`92.9%`** | `169.4%` | **`707.4%`** | `1000 / 2001 Hz` |

- **Root Cause of Starvation (VERIFIED):**
  1. **Primary Bug (30-core OpenBLAS spinlock inside `zoe_policy_node`):** Because `OPENBLAS_NUM_THREADS` / `OMP_NUM_THREADS` were unset, NumPy's OpenBLAS backend spawned **`39` threads** inside `zoe_policy_node` spinning across ~30 logical cores (`2,758%–2,959%` CPU) just to compute tiny `(128, 63)` MLP matmuls at 50 Hz. Running **2 parallel workers** in M7 spawned ~60 spinning OpenBLAS threads on a 32-thread CPU, starving Gazebo, Nav2, and `zoe_policy_node` itself (`RTF=0.307x`, `sim_p99=20.77 ms`, `29.10 ms` max).
  2. **Secondary Overhead:** Even with `OPENBLAS_NUM_THREADS=1`, Python `rclpy` nodes (`zoe_policy_node` `92.9%`, `zoe_scan_tilt_filter` `67.2%`, `zoe_cmd_vel_mux` `63.6%`, `zoe_sim_odom_tf` `63.5%`) burn ~0.6–0.9 cores each handling **`2,000 Hz` `/clock`** (`use_sim_time:=True`) plus **`1,000 Hz` `/joint_states`** (since Humble's `joint_state_broadcaster` ignores `publish_rate: 100` unless configured on `controller_manager`). On physical hardware (wall clock, 50–100 Hz bus), `/clock` disappears completely.
  3. **Fix:** Export `OPENBLAS_NUM_THREADS=1`, `OMP_NUM_THREADS=1`, `MKL_NUM_THREADS=1` in launch files and systemd/Jetson environment (reduces `zoe_policy_node` CPU **30×**, triples Nav2 RTF from `0.326x -> 0.956x`, and slashes Nav2 `sim_p99` from `8.43 ms` (`20.77 ms` 2w) to **`0.50 ms`**).
- **1-Worker `nav20` Re-Run ([`b6_nav20_1worker_results.json`](../src/zoe_policy_sim/test/b6_nav20_1worker_results.json), un-fixed default env for apples-to-apples comparison vs M7 2w):**
  - **Result (VERIFIED):** **`20/20` (`100.0%`, Wilson 95% CI `[83.9%, 100.0%]`)**, **`0` collisions**, **`0` falls**, **`0` timeouts** (vs 2-worker M7 `18/20`, `2` timeouts); mean goal error `0.134 m` (max `0.163 m`), mean sim duration `25.8 s`, min clearance `0.390 m`, max tilt `17.5°`, `mean RTF = 0.335x` (min `0.306x`), `sim_period_err_p99 = 11.12 ms` (`16.74 ms` max), `wall_p99_vs_exp = 56.45 ms`.
- **Jetson Timing Benchmark Script:** Wrote [`src/zoe_policy_sim/tools/jetson_timing_test.py`](../src/zoe_policy_sim/tools/jetson_timing_test.py) (syntax-verified via `py_compile`; **not executed** on workstation per B6 rule).

---

## B7. Hardware-Like Sensors Evaluation (Software-Only Impairment Mode)

Implemented in [`sensor_impairment.py`](../src/zoe_policy_sim/zoe_policy_sim/sensor_impairment.py) (unit-tested in [`test_sensor_impairment.py`](../src/zoe_policy_sim/test/test_sensor_impairment.py)): `12-bit` position quantization (`0.08789°`), EMA filtered finite-difference joint velocity (`alpha=0.5`, `dt >= 15 ms`), `10–40 ms` random per-message latency, IMU noise (`gyro σ=0.02 rad/s`, `grav σ=0.01`), per-episode gyro bias (`±0.05 rad/s`), static mounting tilt error (`±3°` roll/pitch), and `0.1%` packet drops. Results in [`b7_hw_sensors_results.json`](../src/zoe_policy_sim/test/b7_hw_sensors_results.json):

| Mode / Condition | Falls | Measured Metric | Delta vs Clean S4 | Max Tilt | S4 Pass? |
|---|---:|---:|---:|---:|---|
| **Full HW-like (`10–40 ms`) — `c1_zero`** | `0/5` | `h = 0.1430 m` | `+0.04%` | `1.52°` | **PASS** |
| **Full HW-like (`10–40 ms`) — `stand30`** | `0/1` | `h = 0.1426 m` | `-0.25%` | `1.62°` | **PASS** |
| **Full HW-like (`10–40 ms`) — `c2_fwd`** | `0/5` | `vx = +0.1414 m/s` | **`-16.2%`** | `9.93°` | **PASS** (margin `+16.3%` above `0.1216`) |
| **Full HW-like (`10–40 ms`) — `c3_yaw`** | `0/5` | `wz = +0.3658 rad/s` | **`-16.4%`** | `4.44°` | **PASS** |
| **Full HW-like (`10–40 ms`) — `c4_strafe`** | `0/5` | `vy = +0.1158 m/s` | **`-14.3%`** | `5.22°` | **PASS** |
| **Full HW-like (`10–40 ms`) — `c5_bwd`** | `0/5` | `vx = -0.1415 m/s` | `-9.2%` | `5.19°` | **PASS** |

- **Ablation & Exact First Condition That Breaks (VERIFIED):**
  - `12-bit` quantization + filtered diff velocity alone (`s1`): only `-3.2%` on `c2_fwd`, `+0.2%` yaw, `+0.8%` strafe.
  - IMU noise + `±0.05` bias + `±3°` tilt error alone (`s5`): only `-1.2%` fwd, `-3.9%` yaw, `-4.5%` strafe.
  - **`10–40 ms` latency alone (`s4`) causes > 90% of the total degradation** (`-14.9%` fwd, `-15.5%` yaw, `-15.8%` strafe).
  - **Stress Breakpoint (`stress_breakpoint`):** Pushing sensor latency to **`60–80 ms`** (`d=0`) OR combining nominal **`10–40 ms` latency + `delay=2` (`50–80 ms` total loop lag)** causes **`c2_fwd` to be the FIRST condition that breaks S4** (`lat_60_80ms_d0`: `c2_fwd pass=False`, mean `vx=+0.127 m/s`; `lat_10_40ms_d2`: `c2_fwd pass=False`, mean `vx=+0.112 m/s`), while `c3_yaw`, `c4_strafe`, and `c5_bwd` still pass (`0/3` falls).

---

## B8. Hardware Adapter Specification

Completed at [`docs/HARDWARE_ADAPTER_SPEC.md`](HARDWARE_ADAPTER_SPEC.md) (design specification only; no hardware code written). Covers ROS 2 topics/types/QoS, `diag(+1,-1,-1)` transform table, 18-joint name/ID map, `st3215_calibration.yaml` schema (`-45.3°` coxa / `-51.8°` thigh limit warning), `50 Hz` timing budget (`<= 17.5 ms`), stale-data watchdogs, hold-on-fault (torque stays ON), E-stop interaction, startup handshake, `NOT_FOR_HARDWARE` unlock flag policy, and exact `esp.py` -> 1 Mbaud bidirectional ST3215 migration requirements.

---

## B9. Final Readiness Verdict

### Gate-by-Gate Scorecard

| Gate | Verdict | Justification (Verified Evidence) |
|---|---|---|
| **S0 (M1 Policy Core)** | **READY** | NumPy MLP parity `5.96e-7 <= 1e-4`; contract/obs/action/cmd tests pass (`onnxruntime` optional test skipped on host) |
| **S1 (M2 5.00 kg URDF)** | **READY** | Mass `5.0000 kg`, 21-config FK `<= 0.0003 mm` vs Isaac |
| **S2 (M3/M4 Stand)** | **READY** | `0.1426 m`, `0.028°` tilt, `v_rms < 1e-6`, reproduced `5/5` in B2 |
| **S3 (M4 Step Response)** | **NEEDS WORK** | Partial pass (`6/9` full, `8/9` sag, `7/9` `tr`): `NCCUP1` creep and `NFOOT1` 10° `2.5 Nm` clip differ from PhysX |
| **S4 (M5 Flat Sim-to-Sim)** | **READY** | `0/51` falls in M5, `0/26` falls in B2 (all `< 1.9%` delta), `0/300` falls in B3 |
| **M6 (Terrain Worlds)** | **NEEDS WORK** | Validated `100%` only on slopes `<= 10°` (`<= 12°` `h_fp`), steps up `<= 1 cm`, steps down `<= 3 cm`; `steps_up >= 2 cm`, `box_grid_4cm`, and `rough_2p5cm` fail (`0–40%`) vs Isaac (`100%`) |
| **M7 (Legged Nav2)** | **NEEDS WORK** | `nav20` reaches `20/20` (1 worker) / `18/20` (2 workers) with `0` collisions and `4/4` `~9.1°` tilt-floor mitigation, but `obstacle10` is `7/10` (`1` fall at `50.7°` tilt, `2` timeouts) and relies on **SIM-ONLY GT odom** |
| **B1 (Clean Checkout)** | **NEEDS WORK** | Clean build/tests/walk pass, but `README.md` has 6 verified documentation/clone-path/dependency gaps |
| **B2 (Reproduction)** | **READY** | `31/31` runs pass, max delta `+1.88%` (`<< 15%`) |
| **B3 (Sensitivity)** | **READY** | `0/300` falls across delay, friction, mass, foot radius, and `2x` obs noise; monotonic `-8%/step` speed decay with delay |
| **B4 (Foot Geometry)** | **NEEDS WORK** | `hexa.usd` uses full-tibia `convexHull` (`6–8.5 mm` tip widening to `15–28 mm` shank); real foot tip is unmeasured and M6 shows severe sensitivity (`30% -> 90%`) on `2 cm` risers |
| **B5 (M6 Transparency)** | **READY** | Both `h_local` and `h_foot_plane` preserved separately with commit `785966c`, full 16-world table, `160/160` MP4s, and ablations |
| **B6 (Timing / CPU)** | **NEEDS WORK** | **Critical bug found:** unset `OPENBLAS_NUM_THREADS` caused `2,959%` CPU & `20.8 ms` jitter; `OPENBLAS_NUM_THREADS=1` fixes it (`0.50 ms` `p99`, `0.956x` RTF) but is not yet committed into launch files, and Jetson timing test is unrun on real Jetson |
| **B7 (HW-Like Sensors)** | **READY (flat, `<= 40 ms`)** | `0/26` falls at `10–40 ms` latency (`-16.2%` fwd tracking); `c2_fwd` breaks first once total lag reaches `50–80 ms` |
| **B8 (HW Adapter Spec)** | **BLOCKED (on hardware)** | Spec written, but real ST3215 bidirectional driver, IMU driver, E-stop wiring, and bench calibration do not exist yet |

### Gazebo-Validated vs. Ready for Physical Hardware

- **Gazebo-Validated (TODAY):** Closed-loop 50 Hz RL flat locomotion (`c1..c5`, `stand30`), slopes `<= 10°` (`<= 12°` `h_foot_plane`), steps up `<= 1 cm`, steps down `<= 3 cm`, holonomic Nav2 + SLAM + `~9°` scan-tilt floor filtering on flat floors with SIM-ONLY GT odometry, and software-simulated hardware sensor impairments up to `40 ms` latency.
- **Ready for Physical Hardware:** **BLOCKED — NOT READY.**
  1. **Policy export is `NOT_FOR_HARDWARE_UNCALIBRATED`** (trained on datasheet ST3215 parameters and assumed 5.0 kg mass, never bench-fitted to real servos).
  2. **No bidirectional servo driver:** `src/rover/rover/esp.py` is open-loop `115200` baud ASCII write-only without position/velocity readback.
  3. **No real onboard IMU / non-GT odometry:** `zoe_sim_odom_tf` uses Gazebo ground truth; real hardware needs a calibrated REP-103 IMU + EKF/leg odometry.
  4. **Unmeasured physical mechanics:** Real foot tip radius/tibia taper (`B4`), real robot mass/CoM with sensors/battery, and mechanical clearance for `-45.3°` coxa / `-51.8°` thigh excursions (`B8`) are all unverified.
  5. **Untested Jetson compute timing & OpenBLAS env fix:** `tools/jetson_timing_test.py` has not been executed on the Jetson, and `OPENBLAS_NUM_THREADS=1` must be set in launch/systemd before deployment.
  6. **Unverified ONNX runtime on host** (`onnxruntime` absent; `test_onnx_parity_with_reference_rollout` skipped).

---

### What to Commit & Push (Exact Commands — Not Pushed)

M7 (`5850003`) is already committed and pushed on `origin/feature/isaac-policy-gazebo`. To commit and push the new **B1–B9 audit code, results JSONs, hardware spec, and audit report** (keeping `.mp4` files excluded via `.gitignore`):

```bash
cd /home/rithwik/gz-hexa-final
git status -s
git add \
  docs/HARDWARE_ADAPTER_SPEC.md \
  docs/READINESS_AUDIT.md \
  src/zoe_policy_sim/launch/gz_policy.launch.py \
  src/zoe_policy_sim/zoe_policy_sim/sensor_impairment.py \
  src/zoe_policy_sim/zoe_policy_sim/zoe_policy_node.py \
  src/zoe_policy_sim/tools/audit_b2_b3_b7.py \
  src/zoe_policy_sim/tools/jetson_timing_test.py \
  src/zoe_policy_sim/tools/timing_audit.py \
  src/zoe_policy_sim/test/test_sensor_impairment.py \
  src/zoe_policy_sim/test/b2_repro_results.json \
  src/zoe_policy_sim/test/b3_sensitivity_results.json \
  src/zoe_policy_sim/test/b4_foot_geometry_audit.json \
  src/zoe_policy_sim/test/b6_timing_audit_results.json \
  src/zoe_policy_sim/test/b6_openblas_fix_results.json \
  src/zoe_policy_sim/test/b6_nav20_1worker_results.json \
  src/zoe_policy_sim/test/b7_hw_sensors_results.json
git commit -m "Audit B1-B9: readiness audit, sensitivity/timing/HW-sensor suites, and HW adapter spec"
git push origin feature/isaac-policy-gazebo
```
*(Recommended follow-up commit after review: fix `README.md` B1 discrepancies and add `SetEnvironmentVariable('OPENBLAS_NUM_THREADS', '1')` + `OMP_NUM_THREADS=1` into `gz_policy.launch.py` and `gz_nav2_legged.launch.py`.)*

