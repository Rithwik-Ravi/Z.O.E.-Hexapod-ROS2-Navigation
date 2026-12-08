# Z.O.E. Hexapod ROS 2 Workspace Inventory (`gz-hexa-final`)

**Audit Date:** 2026-12-05  
**Workspace:** `/home/rithwik/gz-hexa-final`  
**Audit Method:** Strictly read-only inspection of source, configs, URDFs, launch files, unit tests, git history, and `/home/rithwik/SpdrBot-main/deploy/`; temporary out-of-tree build (`colcon build --build-base /tmp/gz_b --install-base /tmp/gz_i`) and `pytest` run. No nodes were launched, no serial ports were opened, no hardware was touched, and Gazebo was not launched.  
**Legend:** Every fact is marked **VERIFIED** (with `file:line` or command output) or **INFERRED**. Items not present are marked **not found**.

---

## One-Page Executive Summary

- **What this repo is:** `Z.O.E.-Hexapod-ROS2-Navigation` (workspace `gz-hexa-final`, commit `997d993` on `main`) is a full-stack ROS 2 Humble/Jazzy autonomy, SLAM, Nav2, Gazebo Sim, ESP32 hardware bridge, NVIDIA NIM AI brain, and prototype 50 Hz RL policy bridge for an 18-DOF hexapod (**VERIFIED**: `README.md:1-21`, `git log -20`).
- **Machine & Toolchain Match:** Host is **Ubuntu 22.04.5 LTS**, **ROS 2 Humble**, **Python 3.10.12**, **Ignition Gazebo 6.16.0** (`ros-humble-ros-gz-sim 0.244.25`, `ros-humble-gz-ros2-control 0.7.19`, `ros-humble-ign-ros2-control 0.7.19`, `ros-humble-ros2-control 2.54.0`), **NVIDIA GeForce RTX 4070 Laptop GPU** (`590.48.01`) (**VERIFIED**: `lsb_release -a`, `printenv ROS_DISTRO`, `ign gazebo --version`, `dpkg -l`, `nvidia-smi`). The workspace targets both Humble (Fortress) and Jazzy (Harmonic) via `sim_compat.py` and **matches what is installed on this machine** (**VERIFIED**: `sim_compat.py:1-12`).
- **Build & Tests:** Out-of-tree build `colcon build --build-base /tmp/gz_b --install-base /tmp/gz_i` **PASSED** in `11.1 s` across all 3 packages (`rover_interfaces`, `rplidar_ros`, `rover`). Unit tests `python3 -m pytest -v src/rover/test/` **PASSED 17/17** in `0.35 s` (**VERIFIED**).
- **Critical Reality Check — How Gazebo Moves Today:** Active simulation launches (`2_gazebo.launch.py`, `3_gazebo.launch.py`, `sim_navigation.launch.py`, `autonomous.launch.py`) spawn `src/rover/urdf/hexa.urdf` (`58.5084 kg` total, 30 links, 29 joints). It is a **hybrid wheeled differential-drive base (`gz::sim::systems::DiffDrive`) with the 18-DOF hexapod bolted `0.25 m` above it** (`hexa.urdf:224-268`). `hxp_cmd` publishes `/joint_states` at 8 Hz for RViz visualization, while **no `gz_ros2_control` plugin tag or `controller_manager` is loaded in Gazebo** (**VERIFIED**: `hexa.urdf:1142-1264`, `sim_navigation.launch.py:75-110`). Thus, **the legs are not physically actuated in Gazebo today**.
- **RL Policy Bridge (`rl_policy_bridge.py`) vs. Isaac Lab Export (`/home/rithwik/SpdrBot-main/deploy/stage2_swtest/`):** A prototype 50 Hz RL bridge already exists (`src/rover/rover/rl_policy_bridge.py`), **but it has 7 concrete mismatches against `stage2_swtest/deploy.yaml` and `policy_mlp.npz`**:
  1. **Joint order:** `rl_policy_bridge.py:41-48` uses **leg-grouped** order (`NCCUP1, NTHIGH1, NFOOT1, ...`), whereas `deploy.yaml:12-101` uses **type-grouped** order (`6 coxa, 6 thigh, 6 foot` in leg order `6, 1, 5, 4, 3, 2`).
  2. **Observation scaling:** `rl_policy_bridge.py:94-114` omits `ang_vel * 0.25` and `joint_vel * 0.05` (and `[-5, 5]` clipping) required by `deploy.yaml:138-159`.
  3. **NPZ tensor keys:** `NumpyMLPPolicy` (`rl_policy_bridge.py:124-132`) looks for `obs_std` and lowercase `w0/b0`, whereas `stage2_swtest/policy_mlp.npz` stores `obs_var`, `eps`, and uppercase `W0..W3` (`(63,512)`, `(512,256)`, `(256,128)`, `(128,18)`).
  4. **Action clip & cmd limits:** `rl_policy_bridge.py:142,199-201` clips actions to `[-1, 1]` and `cmd_vel` to `vx [-0.25, 0.30], vy ±0.20, wz ±0.60`, whereas `deploy.yaml:6,161-169` has `action_clip: null` and `vx [0.1, 0.25], vy [-0.1, 0.1], wz [-0.3, 0.3]`.
  5. **URDF mass & joint axes/limits:** `hexa.urdf` weighs `58.51 kg` (vs `5.00 kg` in `mass_properties.yaml`), has `±1.5 rad` limits on all 18 joints (vs coxa `[-0.7854, 2.3562]`, thigh `[-1.5708, 1.5708]`, foot `[-3.1416, 0.0]` in `deploy.yaml:122-136`), and has **per-leg rotated thigh/foot joint axes** (`hexa.urdf:958-1101`) vs `SpdrBot-main/hexapod/hexa.urdf` (`5.00 kg`, continuous CAD-named joints).
  6. **Gazebo control & sensors:** `hexa.urdf` lacks the `<gazebo><plugin filename="libgz_ros2_control-system.so">` block needed to run `gz_ros2_control`, and `controllers.yaml` uses `p: 40, d: 2` (vs `kp: 16, kd: 1.6` in `actuator_model.yaml`) and `JointTrajectoryController` at 100 Hz.
  7. **No ONNX loader:** `rl_policy_bridge.py` only implements `NumpyMLPPolicy` (docstring mentions `onnxruntime`, but no ONNX loader class is implemented).

---

## 1. Overview

### 1.1 What This Package Does
`Z.O.E.-Hexapod-ROS2-Navigation` is a complete ROS 2 autonomy, mapping, simulation, and hardware-bridge workspace for the 18-DOF Z.O.E. hexapod robot (**VERIFIED**: `README.md:13`). It combines URDF/mesh robot descriptions (`hexa.urdf`), Gazebo Sim world/sensor bridging (`ros_gz_sim` + `ros_gz_bridge` with automatic Humble/Fortress and Jazzy/Harmonic translation via `sim_compat.py`), 2D LiDAR SLAM (`slam_toolbox`), Nav2 navigation (`NavfnPlanner` + `DWBLocalPlanner`), an open-loop 8 Hz analytical tripod-gait IK controller (`hxp_command.py`) with an ESP32 serial servo bridge (`esp.py`), an NVIDIA NIM multimodal LLM/VLM tool-calling brain (`nvidia_brain_node.py`, `sensor_bridge_node.py`, `tool_dispatcher_node.py`, `voice_bridge_node.py`) backed by custom services (`rover_interfaces`), and a prototype 50 Hz RL policy bridge (`rl_policy_bridge.py`) (**VERIFIED**: `README.md:62-73`, `src/rover/setup.py:30-56`).

### 1.2 New or Unusual Features (vs. a Basic Hexapod Description Package)
- **Dual-distro Gazebo/Nav2 runtime patcher (`sim_compat.py`):** Dynamically translates `gz-sim-*` / `gz::sim::systems::*` / `gz.msgs` to `ignition-gazebo-*` / `ignition::gazebo::systems::*` / `ignition.msgs`, injects `ignition-gazebo-imu-system` into the SDF world, and rewrites Jazzy Nav2 BT plugin keys to Humble `plugin_lib_names` in `/tmp/zoe_gz_compat/` (**VERIFIED**: `sim_compat.py:172-287`).
- **Hybrid wheeled + legged Gazebo URDF (`hexa.urdf`):** Mounts the 18-DOF hexapod body `0.25 m` above a 2-wheel + 2-caster differential-drive base (`gz::sim::systems::DiffDrive`) so Nav2/SLAM work in Gazebo without legged physics (**VERIFIED**: `hexa.urdf:224-268`).
- **Nav2 + SLAM Toolbox profiles:** Separate sim (`nav2_params.yaml`, `slam_toolbox_params.yaml`) and field-tuned hardware (`nav2_real_params.yaml`, `slam_toolbox_real_params.yaml`) configs, plus `odom_from_tf.py` for encoderless 20 Hz body-frame odometry (**VERIFIED**: `src/rover/config/`, `odom_from_tf.py`).
- **Sensors & drivers:** Vendored `rplidar_ros` v2.1.4 (C++), Gazebo `gpu_lidar`, `depth` camera, and two `imu` sensors (`imu_link` and `base_link-v1`) (**VERIFIED**: `src/rplidar_ros/package.xml:4`, `hexa.urdf:312-356,1105-1139`).
- **Gait generators & IK:** `hxp_command.py` (active 8 Hz tripod gait + 3-DOF IK), plus legacy/unused `hexapod_nav_controller.py`, `hexapod_ik_controller.py`, `rviz_hexa_ik.py`, `tripod_gait.py`, `imu_stabalizer.py`, `arm_control.py`, `arm_ik_commander.py` (**VERIFIED**: `src/rover/setup.py:35-48`).
- **Custom ROS 2 interfaces (`rover_interfaces`):** `ExecuteTool.srv` (`tool_name`, `args_json` -> `success`, `result_json`, `error_message`) and `SensorSnapshot.srv` (`json_data`, `success`) (**VERIFIED**: `src/rover_interfaces/srv/`).
- **AI Brain ("Zoe") & Vision/Voice:** `nvidia_brain_node.py` (NVIDIA NIM OpenAI-compatible tool calling), `tool_dispatcher_node.py` (16 tools + LiDAR obstacle shield), `sensor_bridge_node.py`, `frontier_exploration.py`, `object_detector.py`, `box_tracker.py`, `voice_bridge_node.py` (**VERIFIED**: `src/rover/rover/`).
- **RL Policy Bridge & Docs:** `rl_policy_bridge.py`, `docs/RL_POLICY_INTEGRATION.md`, `test_rl_bridge_contract.py` (**VERIFIED**).
- **Tools, Scripts, CAD & FEA:** `run_brain.sh`, `test_brain_e2e.py`, `test_voice_talk.py`, `.flake8`, `.github/workflows/ci.yml`, `CAD/Hexapod.step`, `FEA/` (Ansys MAPDL), `media/` (**VERIFIED**: `ls -la`, `find`).

### 1.3 Git State and Recent Commits (`git log -20`)
- **Branch & status:** `## main...origin/main` (clean working tree) (**VERIFIED**: `git status -sb`).
- **Commit history (7 commits total):** (**VERIFIED**: `git log -20 --oneline --decorate`)
  1. `997d993` (`HEAD -> main, origin/main`) `fix(ci): align flake8 config and docstrings for ROS 2 Jazzy lint plugins`
  2. `348d7dd` `feat: Z.O.E. Hexapod ROS 2 Humble/Jazzy autonomy, RL bridge, tests, CI & live demo media`
  3. `c5c0210` `fix(jazzy): ensure full ROS 2 Jazzy compatibility for launch files and nodes`
  4. `a08b048` `Store STEP and MAPDL logs byte-for-byte (no EOL conversion)`
  5. `61da5c3` `Add hexapod CAD (STEP) and Ansys FEA results`
  6. `840df2d` `Add Autonomous Hexapod ROS 2 stack with NVIDIA NIM AI brain, Nav2, SLAM and hardware bridges`
  7. `46bf4a1` `Initial commit`

### 1.4 README and Docs
- `README.md` (312 lines): Documents dual Humble/Jazzy support, `sim_navigation.launch.py`, `real_navigation.launch.py`, NVIDIA NIM brain, `rl_policy_bridge`, and empirical Humble/Ignition 6.16.0 verification (**VERIFIED**: `README.md:1-250`).
- `docs/RL_POLICY_INTEGRATION.md` (50 lines): Defines the 63-D observation / 18-DOF action contract, nodes to disable (`hxp_cmd`, `esp_bdg`, `gz DiffDrive`), Nav2 holonomic updates, and ST3215 hardware prerequisites (**VERIFIED**: `docs/RL_POLICY_INTEGRATION.md:1-50`).
- `docs/ROS_PACKAGE_INVENTORY.md` (372 lines): An older 2026-11-21 audit snapshot predating commit `348d7dd` (**VERIFIED**: `docs/ROS_PACKAGE_INVENTORY.md:1-10`).
- `autonomous_brain_plan.md` / `src/autonomous_brain_plan.md`: Design plan for the AI brain stack (**VERIFIED**).

---

## 2. Machine and Versions

| Component | Installed / Observed | Workspace Target | Match? | Evidence |
|---|---|---|---|---|
| **OS** | Ubuntu 22.04.5 LTS (`jammy`, kernel `6.8.0-149-generic x86_64`) | Ubuntu 22.04 (Humble) or 24.04 (Jazzy) | **Yes** | **VERIFIED** (`uname -a`, `lsb_release -a`, `README.md:172`) |
| **ROS Distro** | `humble` (`ROS_DISTRO=humble`) | Humble or Jazzy (via `sim_compat.py`) | **Yes** | **VERIFIED** (`printenv ROS_DISTRO`, `sim_compat.py:6-8`) |
| **Python** | `3.10.12` | Python 3.10 (Humble) / 3.12 (Jazzy) | **Yes** | **VERIFIED** (`python3 --version`) |
| **Gazebo Flavor & Version** | **Ignition Gazebo 6.16.0** (`/usr/bin/ign`, `libignition-gazebo6 6.16.0-2~jammy`) + Gazebo Classic `11.10.2` also installed | Ignition Fortress 6 (Humble) or Harmonic (Jazzy) | **Yes** | **VERIFIED** (`ign gazebo --version`, `dpkg -l`) |
| **ros_gz Packages** | `ros-humble-ros-gz 0.244.25`, `ros-humble-ros-gz-sim 0.244.25`, `ros-humble-ros-gz-bridge 0.244.25`, `ros-humble-ros-gz-interfaces 0.244.24` | `ros_gz_sim`, `ros_gz_bridge` | **Yes** | **VERIFIED** (`dpkg -l`, `rover/package.xml:28-29`) |
| **ros2_control Packages** | `ros-humble-ros2-control 2.54.0`, `ros-humble-ros2-controllers 2.53.1`, `ros-humble-hardware-interface 2.53.0`, `ros-humble-gz-ros2-control 0.7.19`, `ros-humble-ign-ros2-control 0.7.19`, `ros-humble-gazebo-ros2-control 0.4.10` | `gz_ros2_control/GazeboSimSystem` (in `hexa.urdf:1144`) | **Yes** (Note: `ign-ros2-control` may be needed for Fortress 6) | **VERIFIED** (`dpkg -l`, `hexa.urdf:1144`) |
| **GPU & Rendering** | `NVIDIA GeForce RTX 4070 Laptop GPU`, driver `590.48.01` | `ogre2` (`gz::sim::systems::Sensors`) | **Yes** | **VERIFIED** (`nvidia-smi`, `hexa.urdf:270-272`) |

---

## 3. Packages & Temporary Build

| Package | Version | Build Type | Key Dependencies | Tests Present |
|---|---|---|---|---|
| `rover` | `1.0.0` | `ament_python` | `rclpy`, `rover_interfaces`, `geometry_msgs`, `sensor_msgs`, `nav_msgs`, `std_msgs`, `trajectory_msgs`, `tf2_ros`, `tf2_geometry_msgs`, `cv_bridge`, `ros_gz_sim`, `ros_gz_bridge`, `slam_toolbox`, `nav2_*`, `rplidar_ros` (**VERIFIED**: `src/rover/package.xml:4-48`) | 5 pytest files, 17 tests in `src/rover/test/` (**VERIFIED**) |
| `rover_interfaces` | `1.0.0` | `ament_cmake` | `ament_cmake`, `rosidl_default_generators`, `rosidl_default_runtime` (**VERIFIED**: `src/rover_interfaces/package.xml:4-18`) | None (**VERIFIED**) |
| `rplidar_ros` | `2.1.4` | `ament_cmake` | `ament_cmake_auto`, `ament_cmake_ros`, `rclcpp`, `sensor_msgs`, `std_srvs`, `rclcpp_components` (**VERIFIED**: `src/rplidar_ros/package.xml:4-30`) | None (**VERIFIED**) |

- **Temporary Build (`colcon build --build-base /tmp/gz_b --install-base /tmp/gz_i`):** **SUCCEEDED** (`Summary: 3 packages finished [11.1s]`, exit code `0`, only C++ `-Wunused-function` / `-Wpedantic` warnings in `rplidar_ros` SDK) (**VERIFIED**).
- **Unit Tests (`source /tmp/gz_i/setup.bash && python3 -m pytest -v src/rover/test/`):** **17 / 17 PASSED** in `0.35 s` across `test_esp_mapping.py` (4), `test_frontier_exploration.py` (2), `test_ik_and_gait.py` (3), `test_odom_from_tf.py` (3), and `test_rl_bridge_contract.py` (5) (**VERIFIED**).

---

## 4. Robot Description

### 4.1 URDF/Xacro Files Inventory
No `.xacro` files exist (**not found**). Plain `.urdf` files (**VERIFIED**):
- `src/rover/urdf/hexa.urdf` (**ACTIVE** in all Gazebo & RViz launches): `robot name="hexa_body"`, **30 links, 29 joints, 58.5084 kg total** (**VERIFIED**).
- `src/rover/urdf/hexa_b1.urdf`: `hexa_body`, 21 links, 20 joints, `14.5941 kg`, Gazebo Classic `libgazebo_ros2_control.so` (**VERIFIED**).
- `src/rover/urdf/hexa1.urdf`: `hexa_body`, 20 links, 19 joints, `12.7581 kg`, continuous CAD-named joints, no plugins (**VERIFIED**).
- `src/rover/urdf/rover.urdf`: `rover`, 7 links, 6 joints, `11.0000 kg`, wheeled rover (**VERIFIED**).
- `src/rover/grip.urdf`, `grip3.urdf` (`4.0000 kg`), `grip_final.urdf` (`22.5900 kg`): wheeled + 5-DOF arm; `grip2.urdf`: XML parse error at line 241 (**VERIFIED**).

### 4.2 `hexa.urdf` Masses, Inertias, Meshes, Collisions, Transmissions, `<ros2_control>`
- **Total Mass (`58.5084 kg`) — ABSURD VALUES FLAGGED:**
  - Wheeled base (`11.10 kg`): `base_link` (`2.0`), `wheel_front_right` (`2.0`), `wheel_front_left` (`2.0`), `front_castor_wheel` (`2.0`), `back_castor_wheel` (`2.0`), `camera` (`0.5`), `lidar` (`0.5`), `imu_link` (`0.1`) (**VERIFIED**: `hexa.urdf`).
  - Hexapod (`47.4084 kg`): `base_link-v1` (`8.8091 kg`, `ixx/iyy/izz ~ 1.9/1.9/3.74`), `top-plate-v2` (`5.0858 kg`, `I ~ 0.92–1.16`), 6×`NCCUPi` (`2.0586 kg` each = `12.35 kg`, `I ~ 1.1–1.23`), 6×`NTHIGHi` (`1.5224 kg` each = `9.13 kg`, `I ~ 1.0–1.78`), 6×`NFOOTi` (`2.0046 kg` each = `12.03 kg`, `I ~ 0.88–1.20`) (**VERIFIED**). Both the masses (~11.7× the 5.0 kg real/Isaac robot) and inertias (~1.0 kg·m² for small ~10 cm links) are physically absurd for a 5 kg tabletop hexapod.
- **Meshes & Scale:** All 20 STL meshes (`package://rover/meshes/*.stl` for `base_link-v1`, `top-plate-v2`, `NCCUP1..6`, `NTHIGH1..6`, `NFOOT1..6`) use `scale="0.001 0.001 0.001"` (mm -> m) (**VERIFIED**).
- **Collision Geometry:** `base_link` uses `box`, wheels use `cylinder`, casters use `sphere`, `camera` uses `box`, `lidar` uses `cylinder`; `base_link-v1`, `top-plate-v2`, `NCCUP1..6`, `NTHIGH1..6` use STL `mesh` collisions; **`NFOOT1..6` use primitive `cylinder` collisions** (**VERIFIED**).
- **Transmissions:** **not found** (0 `<transmission>` tags in `hexa.urdf`) (**VERIFIED**).
- **`<ros2_control>` Block:** `<ros2_control name="HexaSystem" type="system">` at `hexa.urdf:1142-1264` with `<plugin>gz_ros2_control/GazeboSimSystem</plugin>` and all 18 leg joints (`position` command interface; `position`, `velocity` state interfaces). **However, there is NO `<gazebo><plugin filename="libgz_ros2_control-system.so" ...>` tag in `hexa.urdf` to instantiate `controller_manager` in Gazebo** (**VERIFIED**).

### 4.3 Complete Joint Table (`hexa.urdf` — 29 Joints)

| Joint Name | Type | Parent -> Child | Origin `rpy` | Axis | Limits (`lower`, `upper`, `effort`, `vel`) | Dynamics (`damp`, `fric`) |
|---|---|---|---|---|---|---|
| `base_footprint_joint` | `fixed` | `base_footprint -> base_link` | `0 0 0` | — | — | — |
| `wheel_front_right_joint` | `continuous` | `base_link -> wheel_front_right` | `-1.5708 0 0` | `0 0 1` | — | — |
| `wheel_front_left_joint` | `continuous` | `base_link -> wheel_front_left` | `-1.5708 0 0` | `0 0 1` | — | — |
| `castor_wheel_joint` | `fixed` | `base_link -> front_castor_wheel` | `1.57 0 0` | — | — | — |
| `castor_wheel_joint_2` | `fixed` | `base_link -> back_castor_wheel` | `1.57 0 0` | — | — | — |
| `camera_joint` | `fixed` | `base_link -> camera` | `0 0 3.14` | — | — | — |
| `camera_optical_joint` | `fixed` | `camera -> camera_link_optical` | `-1.5708 0 -1.5708` | — | — | — |
| `lidar_joint` | `fixed` | `base_link -> lidar` | `0 0 0` | — | — | — |
| `imu_joint` | `fixed` | `base_link -> imu_link` | `0 0 0` | — | — | — |
| `wheel_fixed_joint` | `fixed` | `base_link -> base_link-v1` | `0 0 0` (`z=+0.25`) | — | — | — |
| `TOP_PLATE_joint` | `fixed` | `base_link-v1 -> top-plate-v2` | `π 0 0` | — | — | — |
| `NCCUP1_joint` | `revolute` | `base_link-v1 -> NCCUP1` | `π 0 0` | `0 0 1` | `[-1.5, 1.5]`, `30`, `6` | `10.0`, `1.0` |
| `NTHIGH1_joint` | `revolute` | `NCCUP1 -> NTHIGH1` | `π/2 0 0` | `0.7071 0 0.7071` | `[-1.5, 1.5]`, `30`, `6` | `10.0`, `1.0` |
| `NFOOT1_joint` | `revolute` | `NTHIGH1 -> NFOOT1` | `-π/2 0 0` | `-0.7071 0.7071 0` | `[-1.5, 1.5]`, `30`, `6` | `10.0`, `1.0` |
| `NCCUP2_joint` | `revolute` | `base_link-v1 -> NCCUP2` | `π 0 0` | `0 0 1` | `[-1.5, 1.5]`, `30`, `6` | `10.0`, `1.0` |
| `NTHIGH2_joint` | `revolute` | `NCCUP2 -> NTHIGH2` | `π/2 0 0` | `1 0 0` | `[-1.5, 1.5]`, `30`, `6` | `10.0`, `1.0` |
| `NFOOT2_joint` | `revolute` | `NTHIGH2 -> NFOOT2` | `-π/2 0 0` | `-1 0 0` | `[-1.5, 1.5]`, `30`, `6` | `10.0`, `1.0` |
| `NCCUP3_joint` | `revolute` | `base_link-v1 -> NCCUP3` | `π 0 0` | `0 0 1` | `[-1.5, 1.5]`, `30`, `6` | `10.0`, `1.0` |
| `NTHIGH3_joint` | `revolute` | `NCCUP3 -> NTHIGH3` | `π/2 0 0` | `0 0 -1` | `[-1.5, 1.5]`, `30`, `6` | `10.0`, `1.0` |
| `NFOOT3_joint` | `revolute` | `NTHIGH3 -> NFOOT3` | `-π/2 0 0` | `0 -1 0` | `[-1.5, 1.5]`, `30`, `6` | `10.0`, `1.0` |
| `NCCUP4_joint` | `revolute` | `base_link-v1 -> NCCUP4` | `π 0 0` | `0 0 1` | `[-1.5, 1.5]`, `30`, `6` | `10.0`, `1.0` |
| `NTHIGH4_joint` | `revolute` | `NCCUP4 -> NTHIGH4` | `π/2 0 0` | `-0.7071 0 -0.7071` | `[-1.5, 1.5]`, `30`, `6` | `10.0`, `1.0` |
| `NFOOT4_joint` | `revolute` | `NTHIGH4 -> NFOOT4` | `-π/2 0 0` | `0.7071 -0.7071 0` | `[-1.5, 1.5]`, `30`, `6` | `10.0`, `1.0` |
| `NCCUP5_joint` | `revolute` | `base_link-v1 -> NCCUP5` | `π 0 0` | `0 0 1` | `[-1.5, 1.5]`, `30`, `6` | `10.0`, `1.0` |
| `NTHIGH5_joint` | `revolute` | `NCCUP5 -> NTHIGH5` | `π/2 0 0` | `-1 0 0` | `[-1.5, 1.5]`, `30`, `6` | `10.0`, `1.0` |
| `NFOOT5_joint` | `revolute` | `NTHIGH5 -> NFOOT5` | `-π/2 0 0` | `1 0 0` | `[-1.5, 1.5]`, `30`, `6` | `10.0`, `1.0` |
| `NCCUP6_joint` | `revolute` | `base_link-v1 -> NCCUP6` | `π 0 0` | `0 0 1` | `[-1.5, 1.5]`, `30`, `6` | `10.0`, `1.0` |
| `NTHIGH6_joint` | `revolute` | `NCCUP6 -> NTHIGH6` | `π/2 0 0` | `0 0 1` | `[-1.5, 1.5]`, `30`, `6` | `10.0`, `1.0` |
| `NFOOT6_joint` | `revolute` | `NTHIGH6 -> NFOOT6` | `-π/2 0 0` | `0 1 0` | `[-1.5, 1.5]`, `30`, `6` | `10.0`, `1.0` |

**Comparison with Isaac Lab Policy Joints:** The 18 leg joint names (`NCCUP1..6_joint`, `NTHIGH1..6_joint`, `NFOOT1..6_joint`) **match** the ROS joint names in `stage2_swtest/deploy.yaml:12-101` (**VERIFIED**). However, `hexa.urdf` has 2 extra continuous wheel joints (`wheel_front_right_joint`, `wheel_front_left_joint`), and `NTHIGH*` / `NFOOT*` have per-leg rotated axes (while `deploy.yaml` lists `axis: [Z]` for all 18 in the USD frame).

---

## 5. Simulation

- **World File (`src/rover/worlds/sim_world.sdf`):** SDF 1.8 (`sim_world`), loads `Physics`, `UserCommands`, `SceneBroadcaster` (plus `Imu` injected at runtime by `sim_compat.py:208-213` on Humble), directional `sun`, `100×100 m` `ground_plane`, 4 outer walls (`10×10 m` room), and 3 obstacle boxes (**VERIFIED**: `sim_world.sdf:1-173`).
- **Physics Step & RTF:** `<max_step_size>0.001</max_step_size>` (1 kHz), `<real_time_factor>1.0</real_time_factor>` (**VERIFIED**: `sim_world.sdf:5-8`).
- **Friction & Contact Settings:** **not found** in `sim_world.sdf` or `hexa.urdf` (no `<surface>`, `<friction>`, `<mu1>`, `<mu2>`, `<kp>`, `<kd>` tags; Gazebo uses engine defaults) (**VERIFIED**).
- **Launch Files:**
  - `2_gazebo.launch.py` & `3_gazebo.launch.py`: Start `robot_state_publisher`, `ros_gz_sim` (`gz_sim.launch.py -r sim_world.sdf`), `ros_gz_sim/create` (`-name rover -z 0.25`), `ros_gz_bridge/parameter_bridge`, and `rviz2`. **Do NOT load `controller_manager` or `controllers.yaml`** (**VERIFIED**).
  - `sim_navigation.launch.py`: Adds `hxp_cmd` (`ik_controller`), `mapping.launch.py` (`slam_toolbox`), 7 Nav2 nodes, and `nav2_lifecycle_manager` (15 s timer) (**VERIFIED**).
  - `autonomous.launch.py`: Includes `sim_navigation.launch.py` + `sensor_bridge` (20 s), `tool_dispatcher` (21 s), `nvidia_brain` (22 s), `voice_bridge` (23 s, optional) (**VERIFIED**).
- **Simulated Sensors (`hexa.urdf` + `sim_compat.py`):**
  - `gpu_lidar` (`lidar` link, `10 Hz`, 360 samples, `[-π, π]`, `0.12–12.0 m`) -> `/scan` (**VERIFIED**: `hexa.urdf:332-356`).
  - `depth` camera (`camera` link, `30 Hz`, `640×480 R8G8B8`, patched to `type="camera"` with `<topic>/camera/camera/image_raw</topic>` on Humble) -> `/camera/camera/image_raw` (**VERIFIED**: `hexa.urdf:312-329`, `sim_compat.py:217`).
  - 2× `imu` (`imu_sensor` on `imu_link`, `imu_sensor_base` on `base_link-v1`, `100 Hz`; `imu_sensor` patched with `<topic>/imu/data</topic>` on Humble) -> `/imu/data` (**VERIFIED**: `hexa.urdf:1105-1139`, `sim_compat.py:218`).
- **Use of Sim Time:** `use_sim_time: true` across `2_gazebo`, `3_gazebo`, `sim_navigation`, `autonomous`, `mapping`, `nav2_params.yaml`, `slam_toolbox_params.yaml`, and `/clock` bridged in `sim_compat.py:176` (**VERIFIED**).

---

## 6. Control

- **`src/rover/config/controllers.yaml`:**
  - `controller_manager`: `update_rate: 100` Hz (**VERIFIED**: `controllers.yaml:1-3`).
  - `joint_state_broadcaster`: `joint_state_broadcaster/JointStateBroadcaster` (**VERIFIED**: `controllers.yaml:5-6`).
  - `hexapod_controller`: `joint_trajectory_controller/JointTrajectoryController`, `command_interfaces: [position]`, `state_interfaces: [position, velocity]` (duplicated keys at lines 33-38 and 65-70), `gains`: `{p: 40.0, d: 2.0, i: 0.0}` on all 18 joints in **leg-grouped order** (`NCCUP1, NTHIGH1, NFOOT1, ...`) (**VERIFIED**: `controllers.yaml:8-70`).
  - **Not loaded anywhere:** No launch file starts `ros2_control` `spawner`s or `controller_manager` (**VERIFIED**: `grep` across `launch/`).
- **Command Topics & Publishers:**
  - `/cmd_vel` (`geometry_msgs/msg/Twist`): Published by `velocity_smoother` (20 Hz sim / 10 Hz real), `tool_dispatcher_node` (20 Hz direct), `teleop`, `box_tracker`. Consumed by `hxp_cmd`, `rl_policy_bridge`, and Gazebo `DiffDrive` (**VERIFIED**).
  - `/hexapod_controller/joint_trajectory` (`trajectory_msgs/msg/JointTrajectory`): Published by `hxp_cmd` (8 Hz), `rl_policy_bridge` (50 Hz, when `dry_run:=false`), `imu_stabalizer` (20 Hz, unused), `tripod_gait` (1 Hz, unused). Consumed by `esp_bdg` (`esp.py`) on real hardware; **no consumer in Gazebo today** (**VERIFIED**).
  - `/joint_states` (`sensor_msgs/msg/JointState`): Published by `hxp_cmd` (8 Hz) and `joint_state_publisher_gui` (`1_rviz`). Consumed by `robot_state_publisher`, `rl_policy_bridge`, `cal_servo` (`test_esp.py`) (**VERIFIED**).
- **How a node would send 18 joint position targets at 50 Hz today:** On real hardware, publishing `JointTrajectory` at 50 Hz to `/hexapod_controller/joint_trajectory` reaches `esp_bdg` -> ESP32 serial (no feedback). **In Gazebo today, nothing executes `/hexapod_controller/joint_trajectory`** — `gz_ros2_control` plugin + `controller_manager` spawners (`joint_state_broadcaster`, `hexapod_controller`) must be wired into `hexa.urdf` and the launch file, and `hxp_cmd` + `DiffDrive` disabled (**VERIFIED**).

---

## 7. Runtime Graph

### 7.1 Entry Points (`src/rover/setup.py:31-55` + `rplidar_ros`)
- **Active in `sim_navigation` / `autonomous`:** `hxp_cmd` (`hxp_command:main`), `sensor_bridge` (`sensor_bridge_node:main`), `tool_dispatcher` (`tool_dispatcher_node:main`), `nvidia_brain` (`nvidia_brain_node:main`), `voice_bridge` (`voice_bridge_node:main`).
- **Active in `real_navigation` / `real_autonomous`:** `esp_bdg` (`esp:main`), `odom_from_tf` (`odom_from_tf:main`), `hxp_cmd`, `rplidar_node` (`rplidar_ros`), plus AI brain nodes.
- **Standalone / unused in launch:** `rl_policy_bridge` (`rl_policy_bridge:main`), `teleop`, `cal_servo` (`test_esp:main`), `hxp_nav_ctrl`, `hxp_ik`, `rviz_ik`, `tripod_gait`, `imu_stabilizer`, `armc`, `arm_ik`, `object_detector`, `box_tracker`.

### 7.2 Data Flow Diagram (Goal/Key -> Joints & Sensors Back)
```text
Goal / Key / Voice ("Hey Zoe...")
  │
  ▼ (nvidia_brain -> /execute_tool -> tool_dispatcher -> NavigateToPose)
Nav2 (bt_navigator -> planner_server [Navfn] -> controller_server [DWB @ 20Hz sim / 5Hz real])
  │ /cmd_vel_nav (Twist)
  ▼
velocity_smoother (20Hz sim / 10Hz real) ──▶ /cmd_vel (Twist) ◀── teleop / tool_dispatcher
                                               │
                 ┌─────────────────────────────┴─────────────────────────────┐
                 ▼ (GAZEBO SIM TODAY)                                        ▼ (RL BRIDGE TARGET)
     ros_gz_bridge -> gz DiffDrive (wheels!)                     rl_policy_bridge (50 Hz)
     hxp_cmd (8 Hz) -> /joint_states (RViz only)                 ├──▶ /hexapod_controller/joint_trajectory
                                                                 └──▶ (needs gz_ros2_control in sim)
================ SENSOR FLOW BACK ================
Gazebo Sim:
  gpu_lidar (10 Hz) ──▶ ros_gz_bridge ──▶ /scan ──▶ slam_toolbox (/map, map->odom) & Nav2 costmaps
  DiffDrive (50 Hz) ──▶ ros_gz_bridge ──▶ /odom & TF (odom -> base_footprint)
  imu_sensor (100 Hz) ▶ ros_gz_bridge ──▶ /imu/data (bridged by sim_compat.py!)
  camera (30 Hz)    ──▶ ros_gz_bridge ──▶ /camera/camera/image_raw (bridged by sim_compat.py!)
```
**TF Tree (Sim):** `map` -> `odom` (`slam_toolbox`) -> `base_footprint` (`DiffDrive`) -> `base_link` -> `{wheels, casters, camera->camera_link_optical, lidar, imu_link, base_link-v1 -> {top-plate-v2, NCCUP1..6 -> NTHIGH1..6 -> NFOOT1..6}}` (**VERIFIED**: `hexa.urdf`, `README.md:127-138`).

---

## 8. Learned Policy Artifacts & Isaac Repo (`/home/rithwik/SpdrBot-main/deploy/`)

- **In this workspace (`gz-hexa-final`):**
  - `src/rover/rover/rl_policy_bridge.py`: 50 Hz `RLPolicyBridgeNode` + `NumpyMLPPolicy` + `build_actor_observation` + `apply_slew_rate_limit` + `project_gravity_from_quat`. **No ONNX loader**, **no `deploy.yaml`**, **no `.npz`/`.onnx` weights**, **no reference rollouts** (**VERIFIED**).
  - `src/rover/test/test_rl_bridge_contract.py`: 5 unit tests for `rl_policy_bridge.py` (**VERIFIED**).
  - `docs/RL_POLICY_INTEGRATION.md`: Integration checklist (**VERIFIED**).
- **In `/home/rithwik/SpdrBot-main/deploy/` (READ-ONLY):**
  - `deploy/hexapod/`: **not found** (located at `/home/rithwik/SpdrBot-main/hexapod/`: `hexa.urdf` `5.0000 kg`, `hexa.sdf`, `hexa/hexa.usd`, `hexa/config.yaml`) (**VERIFIED**).
  - Available exports in `/home/rithwik/SpdrBot-main/deploy/`:
    - `stage2_swtest/` (`deploy.yaml`, `policy_mlp.npz`, `policy.onnx`, `reference_rollout.npz`) — task `Zoe-Hexapod-Terrain-v0`, `model_2998.pt`, Isaac Lab `v2.3.2`, `2026-11-13` (**VERIFIED**).
    - `test_export_not_for_hardware/` (`deploy.yaml`, `policy_mlp.npz`, `policy.onnx`, `reference_rollout.npz`) (**VERIFIED**).
    - Top-level configs: `actuator_model.yaml`, `mass_properties.yaml`, `asset_report.json`, `probe1_skills.json`, `stage1_skills_baseline.json`, `stage1_winner_skills.json` (**VERIFIED**).

---

## 9. Compatibility Pre-Check Against Policy Contract

| Contract Item (Prompt / `deploy.yaml`) | Status | Evidence in `gz-hexa-final` |
|---|---|---|
| Actor input 63 values | **Matches** (shape) | `rl_policy_bridge.py:104-114` builds 63-D vector |
| Angular velocity `×0.25` | **Differs** | `rl_policy_bridge.py:105,205` passes raw `ang_vel` (`×1.0`, no `[-5,5]` clip) |
| Projected gravity | **Matches** | `rl_policy_bridge.py:60-76,210-221` uses `q^{-1}*[0,0,-1]*q` |
| Command `vx, vy, wz` | **Differs** (clamp) | `rl_policy_bridge.py:199-201` clamps `[-0.25,0.30], ±0.20, ±0.60`; `stage2_swtest/deploy.yaml:161-169` specifies `[0.1,0.25], ±0.1, ±0.3` |
| Joint pos relative to default | **Matches** | `rl_policy_bridge.py:108` computes `joint_pos - DEFAULT_JOINT_POS` |
| Joint velocities `×0.05` | **Differs** | `rl_policy_bridge.py:109,231` passes raw `joint_vel` (`×1.0`, no `[-5,5]` clip) |
| Previous action | **Matches** | `rl_policy_bridge.py:110,255` stores previous raw `action` |
| 18 targets @ 50 Hz, scale `0.5` | **Matches** (in bridge); **Missing** (in Gazebo) | `rl_policy_bridge.py:56,152,253` (`50 Hz`, `0.5`); Gazebo has no `gz_ros2_control` running |
| Default pose `0, 0, -pi/2` | **Matches** | `rl_policy_bridge.py:51-54` |
| Limits: coxa/thigh `±45°`, foot `-135° to -45°` | **Differs** | `hexa.urdf` has `[-1.5, 1.5]` rad (`±85.9°`) on all 18 joints; `deploy.yaml:122-136` has coxa `[-45°, +135°]`, thigh `±90°`, foot `[-180°, 0°]` |
| Target rate limit `6°/step` | **Matches** | `rl_policy_bridge.py:57,79-86` (`MAX_SLEW_PER_STEP_RAD = radians(6.0)`) |
| Action delay `0 to 2 steps` | **Missing** | Not simulated in `rl_policy_bridge.py` or `controllers.yaml` |
| PD `kp=16, kd=1.6`, effort `2.5 Nm`, vel `~4.71 rad/s` | **Differs** | `controllers.yaml:41-63` has `p=40, d=2`; `hexa.urdf` has `effort=30`, `velocity=6`, `damping=10`, `friction=1` |
| Total mass `~5.0 kg` | **Differs** | `hexa.urdf` is `58.5084 kg` (legs+body `47.41 kg`); `hexa_b1.urdf` is `14.59 kg` |
| Joint order: type-grouped `(6 coxa, 6 thigh, 6 foot)`, legs `6,1,5,4,3,2` | **Differs** | `rl_policy_bridge.py:41-48` and `controllers.yaml:13-31` use **leg-grouped** `(1..6 × [coxa, thigh, foot])` |

---

## 10. Gaps & Architecture Options for Running the Policy in Gazebo

### 10.1 Key Gaps & Physics Differences (Gazebo vs. Isaac Lab)
1. **Actuation gap:** `hexa.urdf` has `<ros2_control>` but no `<gazebo><plugin filename="libgz_ros2_control-system.so">` and no `controller_manager` spawners; `DiffDrive` + wheeled base must be removed for true legged locomotion.
2. **Mass/inertia/dynamics mismatch:** `hexa.urdf` (`58.5 kg`, `damping=10`, `friction=1`, `effort=30`) vs Isaac Lab (`5.0 kg`, `kp=16`, `kd=1.6`, `effort=2.5`, `vel=4.71`).
3. **Joint axis & frame convention:** `hexa.urdf` rotates `NTHIGH*` and `NFOOT*` axes per leg, whereas `SpdrBot-main/hexapod/hexa.urdf` uses CAD-origin joint frames.
4. **Bridge bugs:** `rl_policy_bridge.py` must be updated for `deploy.yaml` joint order, `0.25`/`0.05` obs scaling, `obs_var` + `W0..W3` uppercase keys (or ONNX), and `action_clip`.
5. **Physics engine differences:** Isaac Lab (PhysX 5 GPU implicit PD actuator + compliant contact) vs Ignition Gazebo 6 (DARTsim default, `max_step_size=0.001` s, `JointTrajectoryController` PID/position interface).

### 10.2 Architecture Options
- **Option A — `gz_ros2_control` + `JointGroupPositionController` (recommended for 50 Hz RL):**
  - Remove wheeled base & `DiffDrive` from a legged URDF (e.g., `hexa_rl.urdf` using `5.0 kg` masses), add `ign_ros2_control` plugin, switch `controllers.yaml` to `position_controllers/JointGroupPositionController` (direct position targets at 50–100 Hz without trajectory interpolation), and fix `rl_policy_bridge.py` to load `deploy.yaml` + `policy_mlp.npz`/`policy.onnx`.
  - *Pros:* Minimal latency, matches 50 Hz position-target RL contract, uses standard `ros2_control`. *Cons:* Requires custom `effort`/`kp`/`kd` tuning in DARTsim (`JointGroupPositionController` passes position directly to Gazebo joint unless `effort` interface + PD loop is used).
- **Option B — `gz_ros2_control` with `effort` interface + Python/C++ PD Actuator Node:**
  - Expose `effort` command interface in `ros2_control`, compute `tau = clip(kp*(q_target - q) - kd*dq, -2.5, 2.5)` at 200–500 Hz in a `ros2_control` controller or node.
  - *Pros:* Faithfully reproduces `kp=16, kd=1.6, effort_limit=2.5 Nm` from `actuator_model.yaml`. *Cons:* More complex `ros2_control` C++ plugin or high-rate loop required.
- **Option C — Keep `JointTrajectoryController` (`controllers.yaml` as-is):**
  - Add `ign_ros2_control` plugin and spawn `hexapod_controller` (`JointTrajectoryController`), publishing 1-point `JointTrajectory` at 50 Hz.
  - *Pros:* Zero change to `controllers.yaml` type or `rl_policy_bridge.py` topic. *Cons:* `JointTrajectoryController` spline interpolation between 20 ms points adds phase lag/smoothing and `p=40, d=2` gains do not match `kp=16, kd=1.6`.

---

## 11. Ten Most Important Unanswered Risks / Questions

1. **Which URDF kinematic convention does `stage2_swtest` expect?** `src/rover/urdf/hexa.urdf` has per-leg rotated `NTHIGH*`/`NFOOT*` axes (`±0.707`, `±1`), whereas `/home/rithwik/SpdrBot-main/hexapod/hexa.urdf` has `base_link_Revolute-*` joints. Does `-pi/2` on `NFOOT*_joint` in `hexa.urdf` fold the legs inward/downward identically to `hexa.usd`?
2. **Does `gz_ros2_control` (`0.7.19`) or `ign_ros2_control` (`0.7.19`) load cleanly with `libignition-gazebo6` (`6.16.0`) on this Humble host?** Both are installed, but neither was tested in a live Gazebo launch.
3. **In `gz_ros2_control` `position` interface, how does Ignition Gazebo 6 / DARTsim enforce `effort=2.5` and `kp=16, kd=1.6`?** Standard `position` interface in `gz_ros2_control` may ignore `controllers.yaml` `gains` unless `effort` interface is used.
4. **What is the exact foot-ground friction coefficient (`mu1/mu2`) in Isaac Lab vs Ignition Gazebo 6?** Neither `sim_world.sdf` nor `hexa.urdf` specifies `<friction>`, so DARTsim defaults may slip or stick differently.
5. **What is the exact `NFOOT*` collision shape in `hexa.usd`?** `hexa.urdf` uses `cylinder` primitives for `NFOOT1..6`; if radius/length differs from `hexa.usd`, stance height and foot clearance will differ.
6. **Is `rl_policy_bridge.py` `obs_mean`/`obs_var` normalization formula identical to Isaac Lab's `EmpiricalNormalization`?** `policy_mlp.npz` has `obs_mean`, `obs_var`, `eps` — `std = sqrt(obs_var + eps)` must be verified against `reference_rollout.npz`.
7. **Does `imu_sensor` on `imu_link` in `hexa.urdf` align with Isaac Lab's `base` frame?** `imu_joint` has `rpy="0 0 0"` on `base_link`, which is `0.25 m` below `base_link-v1` (the hexapod body).
8. **Can `reference_rollout.npz` (`500` steps) be replayed open-loop against `policy_mlp.npz` and `policy.onnx` to verify exact numerical parity?** Not yet tested.
9. **Are `cmd_vel` limits in `stage2_swtest/deploy.yaml` (`vx: [0.1, 0.25]`) strict?** Notice `vx` min is `+0.1` (no backward or zero `vx` in `command_limits`), which may affect standing still (`0, 0, 0`) or `is_cmd_stopped` behavior.
10. **Does `sim_navigation.launch.py` work if `DiffDrive` is removed?** `odom -> base_footprint` TF and `/odom` currently come from `DiffDrive`; removing `DiffDrive` requires another odometry source (e.g., Gazebo `OdometryPublisher` or `slam_toolbox` + `odom_from_tf`) for Nav2.

