# Jetson Orin Nano 50 Hz Timing Benchmark & ROS 2 Jazzy Porting Guide

This guide documents how to benchmark the 50 Hz RL locomotion policy loop on a **Jetson Orin Nano** (Ubuntu 24.04 + ROS 2 Jazzy, or JetPack 6 / Ubuntu 22.04 + ROS 2 Humble) using [jetson_timing_test.py](file:///home/rithwik/gz-hexa-final/src/zoe_policy_sim/tools/jetson_timing_test.py), and lists which workspace nodes require porting or verification for **ROS 2 Jazzy**.

---

## 1. Jetson Orin Nano Preparation (MAXN + Clocks + Threading)

Run these commands on the Jetson before benchmarking or running the real-robot stack:

```bash
# 1. Switch power mode to MAXN (15W/25W depending on carrier/JetPack) and lock max clocks
sudo nvpmodel -m 0
sudo jetson_clocks

# Verify active power mode and CPU frequencies
sudo nvpmodel -q
cat /sys/devices/system/cpu/cpu*/cpufreq/scaling_cur_freq

# 2. Prevent OpenBLAS / OpenMP / MKL from spawning multi-core thread pools on 18x63 matmuls
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
```

> [!IMPORTANT]
> Even though `zoe_policy_node.py` and `jetson_timing_test.py` set `OPENBLAS_NUM_THREADS=1`, `OMP_NUM_THREADS=1`, and `MKL_NUM_THREADS=1` before importing `numpy`, exporting them in the shell ensures C++ libraries, Nav2, SLAM Toolbox, and any child processes also remain single-threaded per worker.

---

## 2. Running the 50 Hz Jitter Benchmark

Build `zoe_policy_sim` (pure Python, no Gazebo needed on the Jetson if only running the policy benchmark):

```bash
source /opt/ros/jazzy/setup.bash   # or /opt/ros/humble/setup.bash on JetPack 6
cd ~/gz-hexa-final
colcon build --symlink-install --packages-select zoe_policy_sim
source install/setup.bash
```

### A. Unpinned baseline under 4-core background load (60 s)

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
python3 src/zoe_policy_sim/tools/jetson_timing_test.py \
  --hz 50 --duration 60 --cpu-load-workers 4 --compact \
  --out /tmp/jetson_timing_unpinned.json
```

### B. Core-pinned to isolated CPUs 2–5 (`taskset -c 2-5`)

On the 6-core Jetson Orin Nano (CPUs 0–5), pinning the policy loop off CPU 0–1 avoids IRQ / USB-serial / Wi-Fi softirq contention:

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
taskset -c 2-5 python3 src/zoe_policy_sim/tools/jetson_timing_test.py \
  --hz 50 --duration 60 --cpu-load-workers 4 --compact \
  --out /tmp/jetson_timing_pinned.json
```

### C. Core-pinned + `SCHED_FIFO` real-time priority + `mlockall` (if `CAP_SYS_NICE` / `sudo`)

```bash
sudo -E env PATH="$PATH" PYTHONPATH="$PYTHONPATH" \
  OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  taskset -c 4-5 python3 src/zoe_policy_sim/tools/jetson_timing_test.py \
  --hz 50 --duration 60 --cpu-load-workers 4 \
  --sched-fifo --rt-priority 80 --mlock --compact \
  --out /tmp/jetson_timing_rt.json
```

### D. Optional ONNX Runtime check

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
taskset -c 2-5 python3 src/zoe_policy_sim/tools/jetson_timing_test.py \
  --hz 50 --duration 60 --cpu-load-workers 4 --use-onnx --compact \
  --out /tmp/jetson_timing_onnx.json
```

### What to paste back for review

The `--compact` flag prints a single-line JSON containing:
- `system`: `platform`, `machine`, `cpu_count`, `sched_affinity`, `omp_env`, `nv_tegra_release`, `nvpmodel`, `ros_distro`
- `abs_period_err_ms`: `p50`, `p95`, `p99`, `p99_9`, `max`
- `compute_latency_ms`: `mean`, `p99`, `max`
- `misses_gt_22ms`, `misses_gt_25ms`, `misses_gt_40ms`, `pass_p99_lt_2ms`

Acceptance target for onboard 50 Hz control: **`abs_period_err_ms.p99 < 2.0 ms`** and **`misses_gt_40ms == 0`** (no skipped control step).

---

## 3. ROS 2 Humble → ROS 2 Jazzy (Ubuntu 24.04) Porting Matrix

This repository was developed and verified on **Ubuntu 22.04 / ROS 2 Humble + Ignition Fortress 6.16**. Moving to **Ubuntu 24.04 / ROS 2 Jazzy** on the Jetson Orin Nano affects packages differently:

| Component / Node | Package | Jazzy Status | Required Action for ROS 2 Jazzy (Ubuntu 24.04) |
|---|---|---|---|
| `zoe_policy_node` | `zoe_policy_sim` | **Needs minor verification** | Pure Python (`rclpy`, `numpy`, `sensor_msgs`, `geometry_msgs`, `std_msgs`). No Humble-only APIs used. Verify `rclpy` QoS / timer behavior and `python3-numpy` ABI on 24.04. |
| `zoe_cmd_vel_mux` | `zoe_policy_sim` | **Ready (verify)** | Pure Python `rclpy` + `geometry_msgs/Twist` (`Twist` remains standard on Jazzy alongside `TwistStamped` in `ros2_control`). |
| `zoe_scan_tilt_filter` | `zoe_policy_sim` | **Ready (verify)** | Pure Python `rclpy` + `sensor_msgs/LaserScan`, `sensor_msgs/Imu`. |
| `zoe_sim_odom_tf` | `zoe_policy_sim` | **Sim-only** | Not needed on real Jetson unless replaying Gazebo bags. |
| `zoe_teleop` / `teleop` | `zoe_policy_sim` / `rover` | **Ready (verify)** | Pure Python `termios` + `rclpy`. |
| `zoe_pd_controller` (C++) | `zoe_pd_controller` | **NEEDS PORTING (Sim-only)** | Uses `controller_interface::ControllerInterface` (Humble `ros2_control` 2.x API). On Jazzy (`ros2_control` 4.x), `on_init()` / `command_interface_configuration()` / `realtime_tools::RealtimeBuffer` signatures changed (`generate_parameter_library` / `update(time, period)`). **Not needed on real hardware** if ST3215 servos run onboard PD in firmware, unless running Gazebo Harmonic on 24.04. |
| `rover/sim_compat.py` | `rover` | **Already Jazzy-aware** | Translates `ign_ros2_control` ↔ `gz_ros2_control` and Ignition ↔ Gazebo Harmonic plugin/bridge names when `ROS_DISTRO=jazzy`. Verify Harmonic SDF sensor plugin names (`gz-sim-*`). |
| `gz_policy.launch.py`, `gz_nav2_legged.launch.py` | `zoe_policy_sim` | **Needs Jazzy sim testing** | Uses `ros_ign_gazebo` / `ros_ign_bridge` on Humble and `ros_gz_sim` / `ros_gz_bridge` via `sim_compat.py` on Jazzy. Tested only on Humble + Fortress so far. |
| `nav2_legged_overlay.yaml` | `zoe_policy_sim` | **NEEDS PORTING (Nav2 Jazzy)** | Nav2 on Jazzy updated BT Navigator (`bt_navigator` default XMLs / plugin names), `velocity_smoother`, and `controller_server` (`MPPI` / `DWB` parameter names and `enable_stamped_cmd_vel`). Re-validate all Nav2 params against `ros-jazzy-navigation2`. |
| `slam_toolbox` | external (`apt`) | **Verify package** | Install `ros-jazzy-slam-toolbox`; verify `odom_frame` / `scan_topic` lifecycle auto-activate behavior. |
| `rplidar_ros` & `realsense2_camera` | external (`apt` / source) | **Install / build for Jazzy** | Install `ros-jazzy-rplidar-ros` (or `sllidar_ros2`) and `ros-jazzy-realsense2-camera` (or build `librealsense` + `realsense-ros` for Jetson ARM64). |
| `esp_bdg` (`rover/esp.py`) | `rover` | **NEEDS REPLACEMENT for RL** | Currently open-loop 115200 ASCII command bridge (`serial` TX only). Must be replaced or rewritten for bidirectional ST3215 feedback at ≥ 50 Hz (see [HARDWARE_ADAPTER_SPEC.md](file:///home/rithwik/gz-hexa-final/docs/HARDWARE_ADAPTER_SPEC.md)). |
| `hxp_cmd`, `hxp_ik`, `tripod_gait`, `imu_stabilizer`, `armc`, `arm_ik` | `rover` | **Legacy (not used by RL policy)** | Legacy IK/gait stack; not launched with `zoe_policy_node`. |

