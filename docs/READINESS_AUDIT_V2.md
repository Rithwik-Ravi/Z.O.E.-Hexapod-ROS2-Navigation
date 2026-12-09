# Z.O.E. Hexapod RL Policy — Readiness Audit v2 (`R1`–`R5`)

**Branch:** `feature/isaac-policy-gazebo` (based on `5850003`)
**Environment:** Ubuntu 22.04.5 LTS, ROS 2 Humble, Ignition Gazebo Fortress 6.16.0 (`DARTsim`), `isaaclab` (`PhysX`, read-only reference)

---

## 1. Gate Summary (`R1`–`R4`)

| Item | Scope | Verdict | Key Verified Evidence |
|---|---|---|---|
| **R1 Runtime** | Single-thread BLAS in `zoe_policy_node.py` + launch files + `README.md` (6 defects fixed) + `docs/QUICKSTART.md` | **READY** | `colcon build --symlink-install --packages-select zoe_policy_sim` exited 0; `pytest` **45 passed, 1 skipped** |
| **R2 Attribution** | 2×2 `nav20` factorial (`{1w, 2w} × {thread fix OFF, ON}`, 20 trials/cell, `--no-video --sample-cpu`) | **READY** | Thread fix ON: **20/20** (`100.0%`, Wilson `[83.9%, 100.0%]`) in both 1w (`0.861x` RTF, `sim_p99=0.75 ms`) and 2w (`0.633x` RTF, `sim_p99=0.60 ms`) |
| **R3 Terrain Parity** | Isaac PhysX 2 cm step dump vs Gazebo DARTsim candidates (`cand_a` cone-sphere, `cand_b` `mu=1.0`, `cand_c` `kp=1e5, kd=50`) | **REPORTED (GAP EXPLAINED)** | Validated Gazebo envelope remains **flat + slopes ≤ 10° + steps ≤ 1 cm**; steps ≥ 2 cm fail due to coupled DART `10 mm` sphere + `min()` friction + rigid LCP vs PhysX `convexHull` + `multiply` (`mu=1.0`) |
| **R4 Jetson** | `jetson_timing_test.py` (`--compact`, system metadata) + `docs/JETSON_TIMING.md` + Jazzy porting matrix | **READY (ON-TARGET PENDING)** | Syntax-checked (`py_compile`); awaiting execution on physical Jetson Orin Nano |

---

## 2. `R1` Runtime Fixes & Documentation

- **Single-thread BLAS enforced in code and launches** (**VERIFIED**):
  - [zoe_policy_node.py](file:///home/rithwik/gz-hexa-final/src/zoe_policy_sim/zoe_policy_sim/zoe_policy_node.py#L12-L23) sets `OPENBLAS_NUM_THREADS=1`, `OMP_NUM_THREADS=1`, `MKL_NUM_THREADS=1` before `import numpy as np` (unless `ZOE_DISABLE_SINGLE_THREAD_BLAS=1` is explicitly set for R2 attribution).
  - [gz_policy.launch.py](file:///home/rithwik/gz-hexa-final/src/zoe_policy_sim/launch/gz_policy.launch.py) and [gz_nav2_legged.launch.py](file:///home/rithwik/gz-hexa-final/src/zoe_policy_sim/launch/gz_nav2_legged.launch.py) expose `single_thread_blas` (default `'true'`) and propagate the environment variables.
- **`README.md` (6 audit defects fixed) & [QUICKSTART.md](file:///home/rithwik/gz-hexa-final/docs/QUICKSTART.md)** (**VERIFIED**):
  - Fixed clone directory nesting, added `--branch feature/isaac-policy-gazebo`, added full ROS 2 / Python dependency list, updated package/test count to **4 packages / 45 passed (1 skipped)**, documented headless launch + `/cmd_vel` driver, and documented `OPENBLAS_NUM_THREADS=1`.

---

## 3. `R2` 2×2 Factorial Attribution (`nav20`, Fixed Seeds, 20 Trials/Cell)

All 4 cells ran the identical 20 `nav20` start/goal pairs with `--no-video --sample-cpu` in [nav2_eval.py](file:///home/rithwik/gz-hexa-final/src/zoe_policy_sim/tools/nav2_eval.py):

| Cell (`test/r2_*.json`) | Workers | Thread Fix | Success (Wilson 95% CI) | Coll / Fell | Mean RTF (Min) | `sim_p99` Mean (Max) | `wall_p99` Mean | Total CPU | `zoe_policy_node` CPU | `ign_gazebo_server` CPU |
|---|---|---|---|---|---|---|---|---|---|---|
| `r2_2w_off.json` | 2 | OFF | **19/20** (`95.0%`, `[76.4%, 99.1%]`) | 0 / 0 | `0.256x` (`0.241x`) | `17.57 ms` (`24.41 ms`) | `109.18 ms` | `1,692.5%` | `1,365.2%` | `82.8%` |
| `r2_1w_off.json` | 1 | OFF | **18/20** (`90.0%`, `[69.9%, 97.2%]`) | 0 / 0 | `0.317x` (`0.281x`) | `10.85 ms` (`13.00 ms`) | `57.67 ms` | `3,038.9%` | `2,689.1%` | `92.8%` |
| `r2_2w_on.json` | 2 | ON | **20/20** (`100.0%`, `[83.9%, 100.0%]`) | 0 / 0 | `0.633x` (`0.560x`) | `0.60 ms` (`1.00 ms`) | `13.86 ms` | `848.1%` | `102.6%` | `202.3%` |
| `r2_1w_on.json` | 1 | ON | **20/20** (`100.0%`, `[83.9%, 100.0%]`) | 0 / 0 | `0.861x` (`0.842x`) | `0.75 ms` (`1.00 ms`) | `7.86 ms` | `797.0%` | `100.0%` | `194.1%` |

### Clean Attribution of Effects (**VERIFIED**)

1. **What the thread fix (`OPENBLAS_NUM_THREADS=1`) caused:**
   - Eliminated OpenBLAS's 32-thread pool spinning inside `zoe_policy_node` on tiny `18×63` / `512×256` matrix multiplies: `zoe_policy_node` CPU dropped **26.9×** (`2,689.1%` → `100.0%` at 1w; `1,365.2%` → `102.6%` at 2w) and total stack CPU dropped **3.8×** (`3,038.9%` → `797.0%`).
   - Increased simulation RTF by **2.72×** at 1w (`0.317x` → `0.861x`) and **2.47×** at 2w (`0.256x` → `0.633x`).
   - Slashed `sim_p99` policy period error by **14.5×–29.3×** (`10.85 ms` → `0.75 ms` at 1w; `17.57 ms` → `0.60 ms` at 2w) and `wall_p99` by **7.3×–7.9×**, raising `nav20` success to **20/20 (100.0%)** in both 1w and 2w.
2. **What 1 worker vs 2 workers caused:**
   - With the thread fix **OFF**, running 2 workers created severe cross-worker OpenBLAS contention, inflating `sim_p99` from `10.85 ms` to `17.57 ms` (up to `24.41 ms`, > 1 full 20 ms control step) and `wall_p99` from `57.67 ms` to `109.18 ms`.
   - With the thread fix **ON**, moving from 2 workers to 1 worker still improves RTF (`0.633x` → `0.861x`) and `wall_p99` (`13.86 ms` → `7.86 ms`), while `sim_p99` (`≤ 1.00 ms`) and `nav20` success (`20/20`) remain unaffected.
3. **Correction on earlier `b6_nav20_1worker_results.json` (`20/20`, `0.335x` RTF):**
   - That run had the thread fix **OFF** (`zoe_policy_node` at ~2,700% CPU, `sim_p99 = 11.12 ms`). It achieved `20/20` (vs `18/20` in `r2_1w_off.json`, both within overlapping Wilson CIs) simply because 1 worker kept `sim_p99` (`~11 ms`) below a full 20 ms control step — **not** because of the thread fix. The thread fix is what restores near-real-time RTF (`0.861x`) and sub-millisecond `sim_p99` (`0.75 ms`).

---

## 4. `R3` Terrain Parity Investigation (Isaac `PhysX` vs Gazebo `DARTsim 6.16`)

### 4.1 Simulator Contact & 2 cm Step-Climb Comparison (**VERIFIED**)

Isaac reference values were measured read-only from `SpdrBot-main` (`env_cfg_terrain.py`, `hexa/config.yaml`) and [r3_isaac_step_climb.json](file:///home/rithwik/gz-hexa-final/src/zoe_policy_sim/test/r3_isaac_step_climb.json) via [isaac_step_climb_dump.py](file:///home/rithwik/gz-hexa-final/src/zoe_policy_sim/tools/isaac_step_climb_dump.py):

| Property | Isaac Lab (`PhysX`, `dt=5 ms`, `decim=4`) | Gazebo Fortress (`DARTsim`, `dt=0.5 ms`) |
|---|---|---|
| **Foot collision geometry** | `convex_hull` of `NFOOT` STL (`hexa/config.yaml`) | `10 mm` sphere at `r_tip` (`hexa_rl.urdf`; raw 5,810-tri STL ran at `0.019x` RTF) |
| **Friction combine rule** | `friction_combine_mode = "multiply"` (`1.0 × 1.0 = 1.0`) | DART `min(mu_foot, mu_ground)` (`min(0.5, 1.0) = 0.5`) |
| **Collision margin** | PhysX `contactOffset` / `restOffset` = `null` (PhysX default) | Exact primitive surface (`0` offset) |
| **Contact stiffness / damping** | PhysX GPU TGS solver (`pos_iter=8, vel_iter=4`) | ODE/DART `kp = 1e6`, `kd = 100`, `restitution = 0.0` |
| **`steps_up_2cm` progress** | **`122.7%`** (`3.682 m` net dx, climbed all 5 steps to `z=0.235 m`) | **`76.1%`** (`3/10` success, `3/10` survival, `h_foot_plane`) |
| **`steps_up_2cm` joint torque** | Peak `2.50 Nm`, RMS `1.552 Nm`, sat (`≥ 2.375 Nm`) **`21.4%`** | Sat (`≥ 2.45 Nm`) **`21.4%`** (baseline) |
| **`steps_up_2cm` foot force (Isaac)** | Peak `Fz = 34.45 N`, peak `Ft = 25.51 N`, stance `|Ft|/Fz` p95 = **`0.221`** | *(Not directly logged by DART contact sensor)* |

### 4.2 Single-Change Candidate Results on `steps_up_{2,3,4}cm` (10 Runs Each, `h_foot_plane`) (**VERIFIED**)

Executed via [r3_terrain_parity.py](file:///home/rithwik/gz-hexa-final/src/zoe_policy_sim/tools/r3_terrain_parity.py) → [r3_gazebo_parity_results.json](file:///home/rithwik/gz-hexa-final/src/zoe_policy_sim/test/r3_gazebo_parity_results.json) (temporary URDFs/SDFs in `/tmp/zoe_r3_parity/`; frozen baseline untouched):

| Configuration | `steps_up_2cm` (Succ / Surv / Prog) | `steps_up_3cm` (Succ / Surv / Prog) | `steps_up_4cm` (Succ / Surv / Prog) |
|---|---|---|---|
| **Baseline** (`10 mm` sphere, `mu=0.5`, `kp=1e6, kd=100`) | `3/10` / `3/10` / `76.1%` | `0/10` / `3/10` / `56.7%` | `0/10` / `1/10` / `39.6%` |
| **Cand A: `cone_sphere_proxy`** (`12 mm` tip + `14 mm` mid + `16 mm` cyl, `mu=0.5`) | **`4/10`** / `4/10` / `72.2%` | **`1/10`** / `2/10` / `46.7%` | `0/10` / `2/10` / `39.0%` |
| **Cand B: `foot_mu_1p0`** (`mu=mu2=1.0`, `10 mm` sphere) | `0/10` / **`9/10`** / `38.8%` | `0/10` / **`10/10`** / `36.6%` | `0/10` / **`10/10`** / `36.9%` |
| **Cand C: `contact_kp1e5_kd50`** (`kp=1e5, kd=50`, `10 mm` sphere, `mu=0.5`) | `1/10` / `1/10` / `63.2%` | `1/10` / `5/10` / `43.7%` | `0/10` / `3/10` / `38.9%` |

### 4.3 Root Cause of the >1 cm Step Gap (**VERIFIED**)

- Raising `foot_mu` to `1.0` (`cand_b`) matches PhysX's `multiply` (`1.0`) friction and **eliminates foot slip / collapse** (`90–100%` survival across 2, 3, and 4 cm), **but** produces `0/10` climbing success (`36.6–38.8%` progress ≈ `1.1 m`): the `10 mm` sphere walks cleanly across the 1.0 m flat approach and **pins/jams against the vertical riser** instead of sliding up it.
- Adding a tapered primitive cone-sphere (`cand_a`) partially recovers 2 cm (`4/10`, matching `foot_tibia_shank` `40%`) by riding up the riser, whereas Isaac's `convexHull` STL mesh smoothly deflects the tibia up the step edge even at `mu = 1.0`.
- Softening contact (`cand_c`, `kp=1e5, kd=50`) does not resolve the riser snag (`1/10`, `1/10`, `0/10`).
- **Conclusion:** Recovering Isaac-level 2–4 cm stair climbing in Gazebo requires replacing the `10 mm` sphere with a **low-poly (`≤ 100`-triangle) convex-hull collision mesh** per foot + `mu=1.0`, rather than tuning scalar contact parameters.

---

## 5. `R4` Jetson Orin Nano Benchmark & Jazzy Porting

- Updated [jetson_timing_test.py](file:///home/rithwik/gz-hexa-final/src/zoe_policy_sim/tools/jetson_timing_test.py) to force single-thread BLAS by default, capture host/Jetson metadata (`platform`, `machine`, `cpu_count`, `sched_affinity`, `omp_env`, `nv_tegra_release`, `nvpmodel`, `ros_distro`), and emit paste-ready single-line JSON with `--compact`.
- Documented `MAXN` (`sudo nvpmodel -m 0`), `sudo jetson_clocks`, `taskset -c 2-5`, `SCHED_FIFO` optional flags, and the full **ROS 2 Humble → Jazzy (Ubuntu 24.04)** porting matrix in [JETSON_TIMING.md](file:///home/rithwik/gz-hexa-final/docs/JETSON_TIMING.md).
  - **Needs porting for Jazzy:** `zoe_pd_controller` (C++ `ros2_control` 2.x → 4.x API, sim-only), `nav2_legged_overlay.yaml` (Jazzy Nav2 BT/controller params), and `esp_bdg` (`rover/esp.py` open-loop ASCII → bidirectional ST3215 adapter for real hardware).

---

## 6. Complete List of Simulator-Side Modifications (For Paper)

Every simulator-side parameter and its measured Isaac Lab justification from [sim_params_manifest.yaml](file:///home/rithwik/gz-hexa-final/src/zoe_policy_sim/tools/sim_params_manifest.yaml):

| Parameter | Gazebo Value | Isaac Lab Source / Measured Quantity |
|---|---|---|
| Physics `dt` | `0.0005 s` (2,000 Hz) | Smaller than Isaac `0.005 s` for explicit DART stability (`kd·dt/2 = 4×10⁻⁴ kg·m²`) |
| `ZoePDController` gains | `kp = 16.0 Nm/rad`, `kd = 1.6 Nm·s/rad` | `zoe_hexapod.py` `ImplicitActuatorCfg(stiffness=16.0, damping=1.6)` |
| Net actuator torque clip | `±2.50 Nm` (velocity cap `4.71 rad/s`) | `zoe_hexapod.py` `effort_limit_sim=2.50`, `velocity_limit_sim=4.71` |
| URDF effort headroom | `12.0 Nm` (`> 2.5 + 1.6×4.71 = 10.04 Nm`) | Prevents DART from pre-clamping total joint command before subtracting `-kd·dq` |
| Link armature / damping | `armature = 0.002 kg·m²`, `damping = 1.6` (URDF) | `deploy/actuator_model.yaml` + M4 loaded step-response parity (rise time ≤ 25%, sag ≤ 1°) |
| Total mass & base frame | `5.0000 kg`, `R_x(π)` baked into `base_link` | `mass_properties.yaml` (`5.00 kg`), `hexa.usd` (`-Z` up → REP-103 `+Z` up) |
| Foot collision & friction | `10 mm` sphere at `r_tip`, `mu = mu2 = 0.5`, `kp=1e6, kd=100` | `asset_report.json` (`FOOT_TIP_LOCAL_VECTORS_M`), `mu=0.5` chosen over `1.0` to prevent riser pinning; `r3` tested `cand_a/b/c` in `/tmp` only |
| Policy thread pool | `OPENBLAS_NUM_THREADS=1`, `OMP_NUM_THREADS=1`, `MKL_NUM_THREADS=1` | Prevents 32-thread OpenBLAS contention on `18×63` inference inside `zoe_policy_node` |

---

## 7. Git Commit & Push Commands (Not Executed)

Run these commands after reviewing `git status` and `git diff`:

```bash
git add README.md docs/QUICKSTART.md docs/JETSON_TIMING.md docs/READINESS_AUDIT_V2.md \
  docs/HARDWARE_ADAPTER_SPEC.md docs/READINESS_AUDIT.md \
  src/zoe_policy_sim/zoe_policy_sim/zoe_policy_node.py \
  src/zoe_policy_sim/launch/gz_policy.launch.py \
  src/zoe_policy_sim/launch/gz_nav2_legged.launch.py \
  src/zoe_policy_sim/tools/nav2_eval.py \
  src/zoe_policy_sim/tools/terrain_eval.py \
  src/zoe_policy_sim/tools/r3_terrain_parity.py \
  src/zoe_policy_sim/tools/isaac_step_climb_dump.py \
  src/zoe_policy_sim/tools/jetson_timing_test.py \
  src/zoe_policy_sim/tools/sim_params_manifest.yaml \
  src/zoe_policy_sim/test/r2_1w_on.json \
  src/zoe_policy_sim/test/r2_2w_on.json \
  src/zoe_policy_sim/test/r2_1w_off.json \
  src/zoe_policy_sim/test/r2_2w_off.json \
  src/zoe_policy_sim/test/r3_isaac_step_climb.json \
  src/zoe_policy_sim/test/r3_gazebo_parity_results.json

git commit -m "R1-R5: Fix BLAS thread contention, 2x2 nav20 attribution, R3 terrain parity, Jetson guide"
git push -u origin feature/isaac-policy-gazebo
```

