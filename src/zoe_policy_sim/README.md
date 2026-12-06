# `zoe_policy_sim` — Isaac Lab RL Policy in Ignition Gazebo (ROS 2 Humble)

Closed-loop 50 Hz RL locomotion stack for the 18-DOF Z.O.E. hexapod (`5.00 kg`, legs-only `hexa_rl.urdf`) running inside Ignition Gazebo Fortress 6.16.0 (`DARTsim`, `0.5 ms` physics step) with a 1 kHz C++ `ros2_control` PD effort controller (`zoe_pd_controller`).

## Quick Start (GUI + Teleop)

1. **Launch Gazebo GUI + `zoe_pd_controller` + 50 Hz RL policy node (`stage2_swtest`):**
   ```bash
   source /opt/ros/humble/setup.bash
   source install/setup.bash
   ros2 launch zoe_policy_sim gz_policy.launch.py gui:=true
   ```
   Defaults enabled by `gz_policy.launch.py`:
   - `gui:=true`, `headless:=false`, `use_sim_time:=true`
   - `sim:=true` (explicitly acknowledges the `NOT_FOR_HARDWARE_UNCALIBRATED` export flag)
   - `control_mode:=effort` (`zoe_pd_controller` @ 1 kHz)
   - `run_policy:=true`, `delay:=0`, `stand_ramp_sec:=3.0`

2. **Drive with keyboard teleop (in a second terminal):**
   ```bash
   source /opt/ros/humble/setup.bash
   source install/setup.bash
   ros2 run zoe_policy_sim zoe_teleop
   ```
   *(Your existing `ros2 run rover teleop` also publishes `geometry_msgs/msg/Twist` to `/cmd_vel`, though `zoe_teleop` continuously republishes at 20 Hz so the policy node's 0.5 s command timeout never triggers between keystrokes.)*

### Teleop Keybindings

Matches `src/rover/rover/teleop.py`:

| Key | Command | Default Magnitude |
|---|---|---|
| `w` / Up arrow | Forward (`+vx`) | `+0.15 m/s` |
| `s` / Down arrow | Backward (`-vx`) | `-0.12 m/s` |
| `a` / Left arrow | Turn Left (`+wz`) | `+0.40 rad/s` |
| `d` / Right arrow | Turn Right (`-wz`) | `-0.40 rad/s` |
| `q` | Strafe Left (`+vy`) | `+0.12 m/s` |
| `e` | Strafe Right (`-vy`) | `-0.12 m/s` |
| `+` / `-` | Scale speed ±10% | Clamped to `vx [-0.25, 0.30]`, `vy ±0.20`, `wz ±0.60` |
| `Space` / `x` | Zero stop | `(0.0, 0.0, 0.0)` |
| `Esc` / `k` / `Ctrl-C` | Stop & quit | Publishes zero Twist on exit |

### Mode & Fault Topics

- `/zoe_policy/mode` (`std_msgs/msg/String`): `STAND`, `WALK`, `SIT`, `FAULT`
- `/zoe_policy/state` (`std_msgs/msg/String`): JSON telemetry (`step`, `sim_t`, `tilt_deg`, `cmd_vx/vy/wz`, `max_abs_action`)
- `/zoe_policy/set_mode` (`std_msgs/msg/String`): publish `STAND`, `WALK`, `SIT`, or `RESET` (clears `FAULT`)

## Sample Demo Rosbag & Video Recording

A 15 s scripted walking demo rosbag (`16.6 MiB`, `48,948` messages across `/clock`, `/odom`, `/imu`, `/joint_states`, `/cmd_vel`, `/zoe_pd_controller/commands`, `/zoe_policy/mode`, `/zoe_policy/state`) was recorded at `/tmp/zoe_policy_demo_bag`:

```bash
ros2 bag info /tmp/zoe_policy_demo_bag
ros2 bag play /tmp/zoe_policy_demo_bag --clock
```

To record your own video directly from the Ignition Gazebo GUI:
- Launch `ros2 launch zoe_policy_sim gz_policy.launch.py gui:=true`.
- Open the top-right Gazebo menu (`⋮`) -> **Video Recorder**, choose MP4/OGV, and click record while driving with `zoe_teleop` (or from CLI: `ign service -s /gui/record_video ...`).

## Verification Tools & Tests

```bash
# Pure-Python unit tests (32 passed, 1 skipped without onnxruntime)
python3 -m pytest -v src/rover/test/ src/zoe_policy_sim/test/

# Gate S2 (30 s headless stand)
python3 src/zoe_policy_sim/tools/measure_stand.py --control-mode effort --duration 30.0

# Gate S3 (step response comparison vs Isaac golden_step_response.json)
python3 src/zoe_policy_sim/tools/gz_step_response.py

# Gate S4 (10-run sim-to-sim sweep across zero, fwd, yaw, strafe, bwd, and 30 s stand)
python3 src/zoe_policy_sim/tools/sim2sim_eval.py --runs 10
```

