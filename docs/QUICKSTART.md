# Z.O.E. Hexapod — Clean Quickstart (ROS 2 Humble)

This guide gives the exact verified sequence to clone, build, test, and run the 5.00 kg legged RL hexapod (`zoe_policy_sim` + `zoe_pd_controller`) on **Ubuntu 22.04 LTS / ROS 2 Humble / Ignition Gazebo Fortress 6.16**.

---

## 1. Clone & Build

```bash
# Clone directly into your workspace root (repository already contains src/)
git clone --branch feature/isaac-policy-gazebo \
  https://github.com/Rithwik-Ravi/Z.O.E.-Hexapod-ROS2-Navigation.git ~/zoe_ros2_ws
cd ~/zoe_ros2_ws

source /opt/ros/humble/setup.bash
rosdep update
rosdep install --from-paths src --ignore-src -r -y

# Build all 5 packages cleanly
colcon build --symlink-install
source install/setup.bash
```

*(Required ROS/Python packages beyond base `ros-humble-desktop`: `nav2_bringup`, `slam_toolbox`, `ros_gz_sim`, `ros_gz_bridge`, `ign_ros2_control`, `ros2_control`, `ros2_controllers`, `controller_manager`, `joint_state_broadcaster`, `robot_state_publisher`, `xacro`, `rviz2`, `numpy`, `pyyaml`, `scipy`, `opencv-python`.)*

---

## 2. Verify Unit Tests

```bash
source /opt/ros/humble/setup.bash
source install/setup.bash
python3 -m pytest -v src/rover/test/ src/zoe_policy_sim/test/
```
Expected: `45 passed, 1 skipped` (`test_onnx_parity_with_reference_rollout` is skipped when `onnxruntime` is not installed).

---

## 3. Run in Gazebo (GUI or Headless)

`OPENBLAS_NUM_THREADS=1`, `OMP_NUM_THREADS=1`, and `MKL_NUM_THREADS=1` are pinned automatically in `zoe_policy_node` and all `zoe_policy_sim` launch files.

### Option A — Flat World RL Walking (GUI + Teleop)
```bash
# Terminal 1
source /opt/ros/humble/setup.bash && source install/setup.bash
ros2 launch zoe_policy_sim gz_policy.launch.py gui:=true

# Terminal 2 (interactive TTY required)
source /opt/ros/humble/setup.bash && source install/setup.bash
ros2 run zoe_policy_sim zoe_teleop
```

### Option B — Headless Stand + Scripted `/cmd_vel` Walk
```bash
# Terminal 1
source /opt/ros/humble/setup.bash && source install/setup.bash
ros2 launch zoe_policy_sim gz_policy.launch.py gui:=false headless:=true stand_ramp_sec:=2.0

# Terminal 2: wait until mode reports WALK, then stream /cmd_vel at >= 2 Hz (0.5 s timeout)
ros2 topic echo /zoe_policy/mode --once
ros2 topic pub -r 10 /cmd_vel geometry_msgs/msg/Twist \
  "{linear: {x: 0.15, y: 0.0, z: 0.0}, angular: {z: 0.0}}"
```

### Option C — Full Sensorized Legged Nav2 + SLAM Toolbox
```bash
source /opt/ros/humble/setup.bash && source install/setup.bash
ros2 launch zoe_policy_sim gz_nav2_legged.launch.py gui:=true open_rviz:=true

# Optional keyboard teleop override (priority over Nav2 via zoe_cmd_vel_mux):
ros2 run zoe_policy_sim zoe_teleop --ros-args -r /cmd_vel:=/cmd_vel_teleop
```

