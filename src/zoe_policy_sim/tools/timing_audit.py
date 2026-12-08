#!/usr/bin/env python3
"""
timing_audit.py — B6 Timing, Per-Node CPU Profiling, and Starvation Root-Cause Audit.

Measures:
  (a) Policy-only stack (`gz_policy.launch.py`, single worker, flat world)
  (b) Full Legged Nav2 + SLAM + Sensors (`gz_nav2_legged.launch.py`, single worker)
  (c) Targeted executor / JS-throttle / bridge ablation to verify root cause & fix.
"""

import argparse
from collections import defaultdict
import json
import os
import signal
import subprocess
import sys
import time
from typing import Dict, List, Optional, Tuple
from geometry_msgs.msg import PoseStamped, Twist
from lifecycle_msgs.srv import GetState
from nav2_msgs.action import NavigateToPose
import numpy as np
import rclpy
from rclpy.action import ActionClient
from rclpy.node import Node
from rosgraph_msgs.msg import Clock
from sensor_msgs.msg import Imu, JointState
from std_msgs.msg import String

TOOLS_DIR = os.path.dirname(os.path.abspath(__file__))
PKG_ROOT = os.path.abspath(os.path.join(TOOLS_DIR, '..'))
if TOOLS_DIR not in sys.path:
    sys.path.insert(0, TOOLS_DIR)

from friction_sensitivity import _collect_descendants, stop_isolated_launch
from nav2_eval import FASTDDS_UDP_XML, _compute_jitter_stats
from zoe_policy_sim.sim_odom_tf import rpy_to_quat_xyzw

TMP_ROOT = '/tmp/zoe_b6_audit'


def _classify_proc(cmd: str) -> str:
    if 'ruby' in cmd and 'ign' in cmd:
        if ' -g ' in cmd or 'gui' in cmd:
            return 'ign_gazebo_gui'
        return 'ign_gazebo_server'
    if 'ign gazebo' in cmd:
        return 'ign_gazebo_server'
    if 'parameter_bridge' in cmd:
        return 'parameter_bridge'
    for name in (
        'zoe_policy_node', 'robot_state_publisher', 'controller_server',
        'planner_server', 'behavior_server', 'bt_navigator',
        'velocity_smoother', 'async_slam_toolbox_node', 'lifecycle_manager',
        'zoe_sim_odom_tf', 'zoe_cmd_vel_mux', 'zoe_scan_tilt_filter',
        'spawner', 'ros2 launch',
    ):
        if name in cmd:
            return name
    return cmd.split()[0] if cmd else 'unknown'


def _read_proc_ticks(pid: int) -> Optional[Tuple[int, str]]:
    try:
        with open(f'/proc/{pid}/stat', 'r', encoding='utf-8') as f:
            parts = f.read().split()
        # utime (13) + stime (14) in 0-indexed after comm, wait: find closing ')'
        with open(f'/proc/{pid}/stat', 'r', encoding='utf-8') as f:
            raw = f.read()
        rparen = raw.rfind(')')
        rest = raw[rparen + 2:].split()
        utime = int(rest[11])
        stime = int(rest[12])
        with open(f'/proc/{pid}/cmdline', 'rb') as cf:
            cmd = cf.read().replace(b'\x00', b' ').decode('utf-8', errors='replace').strip()
        return utime + stime, cmd
    except Exception:
        return None


def sample_cpu_tree(root_pid: int, prev: Dict[int, Tuple[int, str, float]]) -> Tuple[Dict[int, Tuple[int, str, float]], Dict[str, float]]:
    now_t = time.monotonic()
    clk_tck = os.sysconf(os.sysconf_names['SC_CLK_TCK'])
    pids = _collect_descendants(root_pid)
    new_prev: Dict[int, Tuple[int, str, float]] = {}
    per_label = defaultdict(float)
    for pid in pids:
        info = _read_proc_ticks(pid)
        if info is None:
            continue
        ticks, cmd = info
        new_prev[pid] = (ticks, cmd, now_t)
        if pid in prev:
            dt = max(1e-6, now_t - prev[pid][2])
            cpu_pct = 100.0 * ((ticks - prev[pid][0]) / float(clk_tck)) / dt
            if cpu_pct >= 0.0:
                per_label[_classify_proc(cmd)] += cpu_pct
    return new_prev, dict(per_label)


def measure_policy_only(tag: str = 'b6_a_policy_only', controllers_yaml: str = '', extra_launch_args: Optional[List[str]] = None) -> Dict:
    os.makedirs(TMP_ROOT, exist_ok=True)
    rt = os.path.join(TMP_ROOT, f'rt_{tag}')
    logf = open(os.path.join(TMP_ROOT, f'{tag}.log'), 'w', encoding='utf-8')
    os.environ['FASTRTPS_DEFAULT_PROFILES_FILE'] = FASTDDS_UDP_XML
    os.environ['ROS_DOMAIN_ID'] = '93'
    os.environ['IGN_PARTITION'] = f'zoe_{tag}'

    cmd = [
        'ros2', 'launch', 'zoe_policy_sim', 'gz_policy.launch.py',
        'gui:=false', 'headless:=true', 'run_policy:=true', 'control_mode:=effort',
        'sim:=true', 'stand_ramp_sec:=1.5', f'runtime_dir:={rt}',
    ]
    if controllers_yaml:
        cmd.append(f'controllers_yaml:={controllers_yaml}')
    if extra_launch_args:
        cmd.extend(extra_launch_args)

    proc = subprocess.Popen(cmd, preexec_fn=os.setsid, stdout=logf, stderr=subprocess.STDOUT)
    rclpy.init()
    node = Node(f'timing_audit_{tag}')
    node.set_parameters([rclpy.parameter.Parameter('use_sim_time', rclpy.Parameter.Type.BOOL, True)])

    st = {
        'mode': '',
        'policy_samples': [],
        'clock_sim': [],
        'clock_wall': [],
        'js_count': 0,
        'imu_count': 0,
        'collecting': False,
    }

    def on_mode(m: String):
        st['mode'] = m.data.strip()

    def on_state(m: String):
        if not st['collecting']:
            return
        try:
            d = json.loads(m.data)
            if d.get('mode') == 'WALK' and 'sim_t' in d and 'wall_t' in d:
                st['policy_samples'].append((float(d['sim_t']), float(d['wall_t'])))
        except Exception:
            pass

    def on_clock(m: Clock):
        if not st['collecting']:
            return
        st['clock_sim'].append(m.clock.sec + m.clock.nanosec * 1e-9)
        st['clock_wall'].append(time.monotonic())

    def on_js(_m: JointState):
        if st['collecting']:
            st['js_count'] += 1

    def on_imu(_m: Imu):
        if st['collecting']:
            st['imu_count'] += 1

    node.create_subscription(String, '/zoe_policy/mode', on_mode, 20)
    node.create_subscription(String, '/zoe_policy/state', on_state, 100)
    node.create_subscription(Clock, '/clock', on_clock, 200)
    node.create_subscription(JointState, '/joint_states', on_js, 200)
    node.create_subscription(Imu, '/imu', on_imu, 100)
    pub_cmd = node.create_publisher(Twist, '/cmd_vel', 10)

    try:
        t0 = time.monotonic()
        while (time.monotonic() - t0) < 45.0 and st['mode'] != 'WALK':
            rclpy.spin_once(node, timeout_sec=0.02)
        assert st['mode'] == 'WALK', f'Policy never reached WALK: {st["mode"]}'

        st['collecting'] = True
        tw = Twist()
        tw.linear.x = 0.15
        sim_start = node.get_clock().now().nanoseconds * 1e-9
        wall_start = time.monotonic()
        prev_proc, _ = sample_cpu_tree(proc.pid, {})
        last_cpu_t = time.monotonic()
        cpu_hist = defaultdict(list)

        while (node.get_clock().now().nanoseconds * 1e-9 - sim_start) < 12.0 and (time.monotonic() - wall_start) < 60.0:
            pub_cmd.publish(tw)
            rclpy.spin_once(node, timeout_sec=0.005)
            now_m = time.monotonic()
            if (now_m - last_cpu_t) >= 0.5:
                prev_proc, deltas = sample_cpu_tree(proc.pid, prev_proc)
                for k, v in deltas.items():
                    cpu_hist[k].append(v)
                last_cpu_t = now_m

        sim_span = (node.get_clock().now().nanoseconds * 1e-9) - sim_start
        jitter = _compute_jitter_stats(st['policy_samples'])
        clk_dts_ms = np.diff(np.array(st['clock_sim'])) * 1000.0 if len(st['clock_sim']) > 2 else np.array([0.0])
        return {
            'tag': tag,
            'sim_span_s': float(sim_span),
            'jitter': jitter,
            'joint_states_hz_sim': float(st['js_count'] / max(1e-6, sim_span)),
            'imu_hz_sim': float(st['imu_count'] / max(1e-6, sim_span)),
            'clock_hz_sim': float(len(st['clock_sim']) / max(1e-6, sim_span)),
            'clock_dt_sim_ms_mean': float(np.mean(clk_dts_ms)),
            'clock_dt_sim_ms_p99': float(np.percentile(clk_dts_ms, 99)),
            'clock_dt_sim_ms_max': float(np.max(clk_dts_ms)),
            'cpu_pct_mean_by_node': {k: round(float(np.mean(v)), 2) for k, v in sorted(cpu_hist.items(), key=lambda kv: -np.mean(kv[1]))},
            'total_cpu_pct_mean': round(sum(float(np.mean(v)) for v in cpu_hist.values()), 2),
        }
    finally:
        rclpy.shutdown()
        stop_isolated_launch(proc, rt)
        logf.close()


def measure_nav2_stack(tag: str = 'b6_b_nav2_slam', controllers_yaml: str = '', use_slam: bool = True, bridge_camera: bool = True) -> Dict:
    os.makedirs(TMP_ROOT, exist_ok=True)
    rt = os.path.join(TMP_ROOT, f'rt_{tag}')
    logf = open(os.path.join(TMP_ROOT, f'{tag}.log'), 'w', encoding='utf-8')
    os.environ['FASTRTPS_DEFAULT_PROFILES_FILE'] = FASTDDS_UDP_XML
    os.environ['ROS_DOMAIN_ID'] = '94'
    os.environ['IGN_PARTITION'] = f'zoe_{tag}'

    cmd = [
        'ros2', 'launch', 'zoe_policy_sim', 'gz_nav2_legged.launch.py',
        'gui:=false', 'headless:=true', 'headless_rendering:=true', 'open_rviz:=false',
        f'use_slam:={"true" if use_slam else "false"}', 'use_nav2:=true',
        f'bridge_camera:={"true" if bridge_camera else "false"}',
        'spawn_x:=-2.678', 'spawn_y:=-0.357', 'spawn_yaw:=0.9039',
        'stand_ramp_sec:=1.5', f'runtime_dir:={rt}',
    ]
    if controllers_yaml:
        cmd.append(f'controllers_yaml:={controllers_yaml}')

    proc = subprocess.Popen(cmd, preexec_fn=os.setsid, stdout=logf, stderr=subprocess.STDOUT)
    rclpy.init()
    node = Node(f'timing_nav2_{tag}')
    node.set_parameters([rclpy.parameter.Parameter('use_sim_time', rclpy.Parameter.Type.BOOL, True)])

    st = {
        'mode': '',
        'policy_samples': [],
        'clock_sim': [],
        'js_count': 0,
        'imu_count': 0,
        'collecting': False,
    }

    def on_mode(m: String):
        st['mode'] = m.data.strip()

    def on_state(m: String):
        if not st['collecting']:
            return
        try:
            d = json.loads(m.data)
            if d.get('mode') == 'WALK' and 'sim_t' in d and 'wall_t' in d:
                st['policy_samples'].append((float(d['sim_t']), float(d['wall_t'])))
        except Exception:
            pass

    def on_clock(m: Clock):
        if st['collecting']:
            st['clock_sim'].append(m.clock.sec + m.clock.nanosec * 1e-9)

    def on_js(_m: JointState):
        if st['collecting']:
            st['js_count'] += 1

    def on_imu(_m: Imu):
        if st['collecting']:
            st['imu_count'] += 1

    node.create_subscription(String, '/zoe_policy/mode', on_mode, 20)
    node.create_subscription(String, '/zoe_policy/state', on_state, 100)
    node.create_subscription(Clock, '/clock', on_clock, 200)
    node.create_subscription(JointState, '/joint_states', on_js, 200)
    node.create_subscription(Imu, '/imu', on_imu, 100)
    bt_cli = node.create_client(GetState, '/bt_navigator/get_state')
    nav_ac = ActionClient(node, NavigateToPose, '/navigate_to_pose')

    try:
        t0 = time.monotonic()
        while (time.monotonic() - t0) < 90.0:
            rclpy.spin_once(node, timeout_sec=0.05)
            if st['mode'] == 'WALK' and bt_cli.service_is_ready():
                fut = bt_cli.call_async(GetState.Request())
                t_s = time.monotonic()
                while not fut.done() and (time.monotonic() - t_s) < 2.0:
                    rclpy.spin_once(node, timeout_sec=0.05)
                if fut.done() and fut.result() is not None and fut.result().current_state.id == 3:
                    if nav_ac.wait_for_server(timeout_sec=0.5):
                        break

        assert st['mode'] == 'WALK', f'Nav2 stack not active (mode={st["mode"]})'

        goal = NavigateToPose.Goal()
        goal.pose = PoseStamped()
        goal.pose.header.frame_id = 'map'
        goal.pose.pose.position.x = -0.93
        goal.pose.pose.position.y = 3.073
        qx, qy, qz, qw = rpy_to_quat_xyzw(0.0, 0.0, 2.028)
        goal.pose.pose.orientation.x = qx
        goal.pose.pose.orientation.y = qy
        goal.pose.pose.orientation.z = qz
        goal.pose.pose.orientation.w = qw
        send_f = nav_ac.send_goal_async(goal)
        while not send_f.done():
            rclpy.spin_once(node, timeout_sec=0.05)
        gh = send_f.result()
        res_f = gh.get_result_async()

        st['collecting'] = True
        sim_start = node.get_clock().now().nanoseconds * 1e-9
        prev_proc, _ = sample_cpu_tree(proc.pid, {})
        last_cpu_t = time.monotonic()
        cpu_hist = defaultdict(list)

        while not res_f.done() and (node.get_clock().now().nanoseconds * 1e-9 - sim_start) < 25.0:
            rclpy.spin_once(node, timeout_sec=0.005)
            now_m = time.monotonic()
            if (now_m - last_cpu_t) >= 0.5:
                prev_proc, deltas = sample_cpu_tree(proc.pid, prev_proc)
                for k, v in deltas.items():
                    cpu_hist[k].append(v)
                last_cpu_t = now_m

        sim_span = (node.get_clock().now().nanoseconds * 1e-9) - sim_start
        jitter = _compute_jitter_stats(st['policy_samples'])
        clk_dts_ms = np.diff(np.array(st['clock_sim'])) * 1000.0 if len(st['clock_sim']) > 2 else np.array([0.0])
        return {
            'tag': tag,
            'sim_span_s': float(sim_span),
            'jitter': jitter,
            'joint_states_hz_sim': float(st['js_count'] / max(1e-6, sim_span)),
            'imu_hz_sim': float(st['imu_count'] / max(1e-6, sim_span)),
            'clock_hz_sim': float(len(st['clock_sim']) / max(1e-6, sim_span)),
            'clock_dt_sim_ms_mean': float(np.mean(clk_dts_ms)),
            'clock_dt_sim_ms_p99': float(np.percentile(clk_dts_ms, 99)),
            'clock_dt_sim_ms_max': float(np.max(clk_dts_ms)),
            'cpu_pct_mean_by_node': {k: round(float(np.mean(v)), 2) for k, v in sorted(cpu_hist.items(), key=lambda kv: -np.mean(kv[1]))},
            'total_cpu_pct_mean': round(sum(float(np.mean(v)) for v in cpu_hist.values()), 2),
        }
    finally:
        rclpy.shutdown()
        stop_isolated_launch(proc, rt)
        logf.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', default=os.path.join(PKG_ROOT, 'test', 'b6_timing_audit_results.json'))
    args = parser.parse_args()

    os.makedirs(TMP_ROOT, exist_ok=True)
    # Create temporary controllers_effort_js100hz.yaml (throttles joint_state_broadcaster ONLY in C ablation, controller_manager remains 1000 Hz)
    base_ctrl = open(os.path.join(PKG_ROOT, 'config', 'controllers_effort.yaml'), 'r', encoding='utf-8').read()
    ctrl_100hz = os.path.join(TMP_ROOT, 'controllers_effort_js100hz.yaml')
    with open(ctrl_100hz, 'w', encoding='utf-8') as f:
        f.write(base_ctrl + '\njoint_state_broadcaster:\n  ros__parameters:\n    publish_rate: 100\n')

    results = {}
    print('=== B6 (a) Policy-Only Stack (1 worker, flat_policy.sdf) ===', flush=True)
    results['a_policy_only'] = measure_policy_only('b6_a_policy_only')
    print(json.dumps(results['a_policy_only'], indent=2), flush=True)

    print('=== B6 (b) Full Nav2 + SLAM Stack (1 worker, sim_world_legged.sdf) ===', flush=True)
    results['b_nav2_slam'] = measure_nav2_stack('b6_b_nav2_slam')
    print(json.dumps(results['b_nav2_slam'], indent=2), flush=True)

    print('=== B6 (c1) Policy-Only + 100 Hz JS Broadcaster Throttle ===', flush=True)
    results['c1_policy_only_js100hz'] = measure_policy_only('b6_c1_js100', controllers_yaml=ctrl_100hz)
    print(json.dumps(results['c1_policy_only_js100hz'], indent=2), flush=True)

    print('=== B6 (c2) Full Nav2 + SLAM + 100 Hz JS Broadcaster Throttle ===', flush=True)
    results['c2_nav2_slam_js100hz'] = measure_nav2_stack('b6_c2_nav2_js100', controllers_yaml=ctrl_100hz)
    print(json.dumps(results['c2_nav2_slam_js100hz'], indent=2), flush=True)

    with open(args.out, 'w', encoding='utf-8') as f:
        json.dump(results, f, indent=2)
    print(f'[B6] Saved {args.out}', flush=True)


if __name__ == '__main__':
    main()

