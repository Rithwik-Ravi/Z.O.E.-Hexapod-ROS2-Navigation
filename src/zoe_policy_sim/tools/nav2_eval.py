#!/usr/bin/env python3
"""
nav2_eval.py — M7 Benchmark Suite for Holonomic Legged Nav2 + SLAM + 50 Hz RL Policy in Gazebo.

Modes:
  - `stopping`: Measures stopping distance (m) and settling time (s) from 0.10, 0.15, and 0.25 m/s.
  - `nav20`: Evaluates 20 deterministic-seed random start/goal pairs in `sim_world_legged.sdf`
    (success = goal within 0.20 m, no obstacle collision, no fall, <= 120 s; Wilson 95% CI),
    records videos for runs 0..4 under `/tmp/zoe_m7_videos/`, and logs policy loop jitter + RTF.
  - `obstacle10`: Evaluates 10 obstacle-avoidance trials where the straight path intersects an
    obstacle, forcing Nav2 around it, with Wilson 95% CI, videos (runs 0..4), jitter, and RTF.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from collections import defaultdict
import json
import math
import os
import subprocess
import sys
import time
from typing import Dict, List, Optional, Tuple
from geometry_msgs.msg import PoseStamped, Twist
from lifecycle_msgs.srv import GetState
from nav2_msgs.action import NavigateToPose
from nav_msgs.msg import OccupancyGrid, Odometry
import numpy as np
import rclpy
from rclpy.action import ActionClient
from rclpy.node import Node
from sensor_msgs.msg import Image
from std_msgs.msg import String
import tf2_ros

TOOLS_DIR = os.path.dirname(os.path.abspath(__file__))
PKG_ROOT = os.path.abspath(os.path.join(TOOLS_DIR, '..'))
if TOOLS_DIR not in sys.path:
    sys.path.insert(0, TOOLS_DIR)
if PKG_ROOT not in sys.path:
    sys.path.insert(0, PKG_ROOT)

from friction_sensitivity import _collect_descendants, stop_isolated_launch
from record_video import VideoFrameRecorder
from rover.sim_compat import prepare_nav2_params
from sim2sim_eval import quat_xyzw_to_yaw_and_tilt_deg
from zoe_policy_sim.sim_odom_tf import quat_xyzw_to_rpy, rpy_to_quat_xyzw

DEFAULT_STOP_JSON = os.path.join(PKG_ROOT, 'test', 'm7_stopping_distance_results.json')
DEFAULT_NAV_JSON = os.path.join(PKG_ROOT, 'test', 'm7_nav2_eval_results.json')
DEFAULT_VIDEO_DIR = '/tmp/zoe_m7_videos'
TMP_LOG_DIR = '/tmp/zoe_m7_logs'
FOOTPRINT_RADIUS_M = 0.275
FASTDDS_UDP_XML = os.path.join(PKG_ROOT, 'config', 'fastdds_udp_only.xml')


def wilson_95_ci(k: int, n: int) -> Tuple[float, float]:
    """Return exact Wilson 95% binomial confidence interval `(low, high)` in [0, 1]."""
    if n <= 0:
        return 0.0, 0.0
    z = 1.959963984540054
    p = float(k) / float(n)
    denom = 1.0 + (z * z) / n
    center = (p + (z * z) / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + (z * z) / (4.0 * n)) / n)) / denom
    return max(0.0, center - half), min(1.0, center + half)


def _box_sdf_2d(px: float, py: float, cx: float, cy: float, hx: float, hy: float, yaw: float = 0.0) -> float:
    dx, dy = px - cx, py - cy
    if yaw != 0.0:
        c, s = math.cos(-yaw), math.sin(-yaw)
        dx, dy = c * dx - s * dy, s * dx + c * dy
    qx = abs(dx) - hx
    qy = abs(dy) - hy
    out_d = math.hypot(max(qx, 0.0), max(qy, 0.0))
    in_d = min(max(qx, qy), 0.0)
    return out_d + in_d


def min_obstacle_clearance_m(x: float, y: float) -> float:
    """
    Signed distance from `(x, y)` to the nearest wall/obstacle boundary in `sim_world_legged.sdf`.
    Positive outside all obstacles/walls; <= 0 inside.
    """
    # Room inner wall faces lie at x = +-4.9, y = +-4.9 (wall centers +-5.0, thickness 0.2)
    d_walls = min(4.9 - abs(x), 4.9 - abs(y))
    d_b1 = _box_sdf_2d(x, y, 1.5, 1.5, 0.5, 0.5, 0.0)
    d_b2 = _box_sdf_2d(x, y, -2.0, 2.0, 0.6, 0.4, 0.4)
    d_b3 = _box_sdf_2d(x, y, -1.5, -2.0, 0.4, 0.75, 0.0)
    d_cyl = math.hypot(x - 2.0, y + 2.0) - 0.4
    return float(min(d_walls, d_b1, d_b2, d_b3, d_cyl))


def sample_nav20_pairs(n: int = 20, seed: int = 42) -> List[Dict]:
    rng = np.random.default_rng(seed)
    pairs = []
    while len(pairs) < n:
        sx, sy = rng.uniform(-3.6, 3.6, size=2)
        gx, gy = rng.uniform(-3.6, 3.6, size=2)
        if min_obstacle_clearance_m(sx, sy) < 0.80 or min_obstacle_clearance_m(gx, gy) < 0.80:
            continue
        dist = math.hypot(gx - sx, gy - sy)
        if not (1.5 <= dist <= 4.6):
            continue
        pairs.append({
            'id': len(pairs),
            'start_x': round(float(sx), 3),
            'start_y': round(float(sy), 3),
            'start_yaw': round(float(rng.uniform(-math.pi, math.pi)), 4),
            'goal_x': round(float(gx), 3),
            'goal_y': round(float(gy), 3),
            'goal_yaw': round(float(rng.uniform(-math.pi, math.pi)), 4),
            'straight_dist_m': round(dist, 3),
        })
    return pairs


def sample_obstacle10_pairs(n: int = 10, seed: int = 1337) -> List[Dict]:
    """Sample 10 valid pairs whose straight segment collides (< 0.10 m clearance) with an obstacle."""
    rng = np.random.default_rng(seed)
    pairs = []
    while len(pairs) < n:
        sx, sy = rng.uniform(-3.6, 3.6, size=2)
        gx, gy = rng.uniform(-3.6, 3.6, size=2)
        if min_obstacle_clearance_m(sx, sy) < 0.85 or min_obstacle_clearance_m(gx, gy) < 0.85:
            continue
        dist = math.hypot(gx - sx, gy - sy)
        if not (2.4 <= dist <= 5.2):
            continue
        ts = np.linspace(0.0, 1.0, 50)
        seg_clear = min(min_obstacle_clearance_m(sx + t * (gx - sx), sy + t * (gy - sy)) for t in ts)
        # Straight segment must pass through or close enough (< 0.15 m) to violate 0.275 m footprint
        if seg_clear >= 0.15:
            continue
        pairs.append({
            'id': len(pairs),
            'start_x': round(float(sx), 3),
            'start_y': round(float(sy), 3),
            'start_yaw': round(float(math.atan2(gy - sy, gx - sx)), 4),
            'goal_x': round(float(gx), 3),
            'goal_y': round(float(gy), 3),
            'goal_yaw': round(float(math.atan2(gy - sy, gx - sx)), 4),
            'straight_dist_m': round(dist, 3),
            'straight_min_clearance_m': round(float(seg_clear), 3),
        })
    return pairs


def _compute_jitter_stats(samples: List[Tuple[float, float]]) -> Dict:
    if len(samples) < 5:
        return {}
    arr = np.asarray(samples, dtype=np.float64)
    sim_t = arr[:, 0]
    wall_t = arr[:, 1]
    dt_sim = np.diff(sim_t)
    dt_wall = np.diff(wall_t)
    valid_s = dt_sim[dt_sim > 1e-6]
    valid_w = dt_wall[dt_wall > 1e-6]
    sim_err = np.abs(valid_s - 0.020)
    med_w = float(np.median(valid_w)) if len(valid_w) else 0.020
    wall_err_vs_med = np.abs(valid_w - med_w)
    wall_err_vs_20ms = np.abs(valid_w - 0.020)
    sim_span = float(sim_t[-1] - sim_t[0])
    wall_span = float(wall_t[-1] - wall_t[0])
    rtf = sim_span / wall_span if wall_span > 1e-6 else 0.0
    return {
        'samples': int(len(samples)),
        'rtf': rtf,
        'sim_dt_mean_ms': 1000.0 * float(np.mean(valid_s)),
        'sim_period_err_p50_ms': 1000.0 * float(np.percentile(sim_err, 50)),
        'sim_period_err_p99_ms': 1000.0 * float(np.percentile(sim_err, 99)),
        'sim_period_err_max_ms': 1000.0 * float(np.max(sim_err)),
        'wall_dt_median_ms': 1000.0 * med_w,
        'wall_period_err_vs_expected_p99_ms': 1000.0 * float(np.percentile(wall_err_vs_med, 99)),
        'wall_period_err_vs_20ms_p99_ms': 1000.0 * float(np.percentile(wall_err_vs_20ms, 99)),
    }


def run_stopping_eval(out_json: str = DEFAULT_STOP_JSON) -> Dict:
    rt = '/tmp/zoe_m7_stopping_rt'
    os.environ['FASTRTPS_DEFAULT_PROFILES_FILE'] = FASTDDS_UDP_XML
    os.environ['ROS_DOMAIN_ID'] = '98'
    os.environ['IGN_PARTITION'] = 'zoe_m7_stopping'
    os.makedirs(TMP_LOG_DIR, exist_ok=True)
    logf = open(os.path.join(TMP_LOG_DIR, 'stopping.log'), 'w', encoding='utf-8')
    proc = subprocess.Popen(
        [
            'ros2', 'launch', 'zoe_policy_sim', 'gz_nav2_legged.launch.py',
            f'world:={os.path.join(PKG_ROOT, "worlds", "flat_policy.sdf")}',
            'gui:=false', 'headless:=true', 'headless_rendering:=true', 'open_rviz:=false',
            'use_slam:=false', 'use_nav2:=false', 'use_scan_tilt_filter:=false',
            'stand_ramp_sec:=2.0', f'runtime_dir:={rt}',
        ],
        preexec_fn=os.setsid, stdout=logf, stderr=subprocess.STDOUT,
    )
    rclpy.init()
    node = Node('m7_stopping_eval')
    node.set_parameters([rclpy.parameter.Parameter('use_sim_time', rclpy.Parameter.Type.BOOL, True)])

    state = {'mode': '', 'odom_hist': []}

    def on_mode(m: String):
        state['mode'] = m.data.strip()

    def on_odom(m: Odometry):
        now = node.get_clock().now().nanoseconds * 1e-9
        if now <= 0.0:
            return
        p = m.pose.pose.position
        q = m.pose.pose.orientation
        yaw, _ = quat_xyzw_to_yaw_and_tilt_deg(q.x, q.y, q.z, q.w)
        # Convert Gazebo base_link linear twist into forward body x velocity
        vx = float(m.twist.twist.linear.x)
        state['odom_hist'].append((now, float(p.x), float(p.y), yaw, vx))

    node.create_subscription(String, '/zoe_policy/mode', on_mode, 20)
    node.create_subscription(Odometry, '/odom_gt_3d', on_odom, 50)
    pub_tel = node.create_publisher(Twist, '/cmd_vel_teleop', 10)

    def sim_s() -> float:
        return node.get_clock().now().nanoseconds * 1e-9

    try:
        t_w0 = time.monotonic()
        while (time.monotonic() - t_w0) < 45.0 and state['mode'] != 'WALK':
            rclpy.spin_once(node, timeout_sec=0.05)
        assert state['mode'] == 'WALK', f'Did not enter WALK (mode={state["mode"]})'

        results = {}
        for target_vx in (0.10, 0.15, 0.25):
            trials = []
            for r in range(3):
                # 1. Idle 1.5s sim to settle zero speed
                t_s0 = sim_s()
                while (sim_s() - t_s0) < 1.5:
                    pub_tel.publish(Twist())
                    rclpy.spin_once(node, timeout_sec=0.02)

                # 2. Cruise at target_vx for 3.0s sim time
                state['odom_hist'].clear()
                t_c0 = sim_s()
                cmd = Twist()
                cmd.linear.x = target_vx
                while (sim_s() - t_c0) < 3.0:
                    pub_tel.publish(cmd)
                    rclpy.spin_once(node, timeout_sec=0.02)

                cruise = [s for s in state['odom_hist'] if (s[0] - t_c0) >= 2.2]
                vx_steady = float(np.mean([s[4] for s in cruise])) if len(cruise) >= 2 else target_vx
                if len(cruise) >= 2:
                    dt_c = cruise[-1][0] - cruise[0][0]
                    vx_fd = (
                        math.cos(cruise[-1][3]) * (cruise[-1][1] - cruise[0][1])
                        + math.sin(cruise[-1][3]) * (cruise[-1][2] - cruise[0][2])
                    ) / max(1e-6, dt_c)
                else:
                    vx_fd = vx_steady

                # 3. Release command (0 m/s) and monitor until |vx_body| < 0.01 m/s for 0.30s continuous
                t_rel = sim_s()
                x0, y0, yaw0 = state['odom_hist'][-1][1], state['odom_hist'][-1][2], state['odom_hist'][-1][3]
                state['odom_hist'].clear()
                settled_t = None
                quiet_start = None
                while (sim_s() - t_rel) < 4.0:
                    pub_tel.publish(Twist())
                    rclpy.spin_once(node, timeout_sec=0.02)
                    if len(state['odom_hist']) >= 2:
                        dt_s = state['odom_hist'][-1][0] - state['odom_hist'][-2][0]
                        if dt_s > 1e-4:
                            v_inst = math.hypot(
                                state['odom_hist'][-1][1] - state['odom_hist'][-2][1],
                                state['odom_hist'][-1][2] - state['odom_hist'][-2][2],
                            ) / dt_s
                            t_cur = state['odom_hist'][-1][0]
                            if v_inst < 0.015:
                                if quiet_start is None:
                                    quiet_start = t_cur
                                elif (t_cur - quiet_start) >= 0.30 and settled_t is None:
                                    settled_t = quiet_start
                            else:
                                quiet_start = None
                    if settled_t is not None and (sim_s() - settled_t) >= 0.35:
                        break

                if settled_t is None:
                    settled_t = state['odom_hist'][-1][0]
                post_pts = [s for s in state['odom_hist'] if s[0] <= settled_t] or state['odom_hist']
                xf, yf = post_pts[-1][1], post_pts[-1][2]
                d_stop = math.cos(yaw0) * (xf - x0) + math.sin(yaw0) * (yf - y0)
                t_stop = settled_t - t_rel
                trials.append({
                    'trial': r,
                    'cmd_vx_m_s': target_vx,
                    'steady_vx_world_m_s': float(vx_fd),
                    'stopping_distance_m': float(d_stop),
                    'settling_time_s': float(t_stop),
                })
                print(
                    f'  [stopping vx={target_vx:.2f} t{r+1}/3] steady={vx_fd:.3f}m/s '
                    f'd_stop={d_stop:.4f}m t_stop={t_stop:.3f}s',
                    flush=True,
                )

            results[f'{target_vx:.2f}'] = {
                'cmd_vx_m_s': target_vx,
                'mean_steady_vx_m_s': float(np.mean([t['steady_vx_world_m_s'] for t in trials])),
                'mean_stopping_distance_m': float(np.mean([t['stopping_distance_m'] for t in trials])),
                'std_stopping_distance_m': float(np.std([t['stopping_distance_m'] for t in trials])),
                'mean_settling_time_s': float(np.mean([t['settling_time_s'] for t in trials])),
                'trials': trials,
            }

        os.makedirs(os.path.dirname(os.path.abspath(out_json)), exist_ok=True)
        with open(out_json, 'w', encoding='utf-8') as f:
            json.dump({'results': results}, f, indent=2)
        print(f'\n[nav2_eval stopping] Saved {out_json}', flush=True)
        return results
    finally:
        node.destroy_node()
        rclpy.shutdown()
        stop_isolated_launch(proc, rt)
        logf.close()


def _classify_proc_cpu(cmd: str) -> str:
    if 'ruby' in cmd and 'ign' in cmd:
        return 'ign_gazebo_gui' if (' -g ' in cmd or 'gui' in cmd) else 'ign_gazebo_server'
    if 'ign gazebo' in cmd:
        return 'ign_gazebo_server'
    if 'parameter_bridge' in cmd:
        return 'parameter_bridge'
    for name in (
        'zoe_policy_node', 'robot_state_publisher', 'controller_server',
        'planner_server', 'behavior_server', 'bt_navigator',
        'velocity_smoother', 'async_slam_toolbox_node', 'lifecycle_manager',
        'zoe_sim_odom_tf', 'zoe_cmd_vel_mux', 'zoe_scan_tilt_filter',
        'smoother_server', 'waypoint_follower',
    ):
        if name in cmd:
            return name
    return cmd.split()[0] if cmd else 'unknown'


def _sample_proc_cpu_tree(root_pid: int, prev: Dict[int, Tuple[int, str, float]]) -> Tuple[Dict[int, Tuple[int, str, float]], Dict[str, float]]:
    now_t = time.monotonic()
    clk_tck = os.sysconf(os.sysconf_names['SC_CLK_TCK'])
    pids = _collect_descendants(root_pid)
    new_prev: Dict[int, Tuple[int, str, float]] = {}
    per_label: Dict[str, float] = defaultdict(float)
    for pid in pids:
        try:
            with open(f'/proc/{pid}/stat', 'r', encoding='utf-8') as f:
                raw = f.read()
            rparen = raw.rfind(')')
            rest = raw[rparen + 2:].split()
            ticks = int(rest[11]) + int(rest[12])
            with open(f'/proc/{pid}/cmdline', 'rb') as cf:
                cmd = cf.read().replace(b'\x00', b' ').decode('utf-8', errors='replace').strip()
        except Exception:
            continue
        new_prev[pid] = (ticks, cmd, now_t)
        if pid in prev:
            dt = max(1e-6, now_t - prev[pid][2])
            cpu_pct = 100.0 * ((ticks - prev[pid][0]) / float(clk_tck)) / dt
            if cpu_pct >= 0.0:
                per_label[_classify_proc_cpu(cmd)] += cpu_pct
    return new_prev, dict(per_label)


def _run_nav_trial(job: Tuple) -> Dict:
    if len(job) == 5:
        job_idx, suite, pair, record_vid, video_dir = job
        single_thread_blas, sample_cpu = True, False
    else:
        job_idx, suite, pair, record_vid, video_dir, single_thread_blas, sample_cpu = job
    last_exc = None
    for attempt in range(3):
        try:
            return _run_nav_trial_once(
                (job_idx + attempt * 40, suite, pair, record_vid, video_dir, single_thread_blas, sample_cpu)
            )
        except Exception as exc:
            last_exc = exc
            time.sleep(0.5)
    raise RuntimeError(f'Trial {suite}_r{pair["id"]} failed after 2 attempts: {last_exc}')


def _run_nav_trial_once(job: Tuple[int, str, Dict, bool, str, bool, bool]) -> Dict:
    job_idx, suite, pair, record_vid, video_dir, single_thread_blas, sample_cpu = job
    tid = pair['id']
    tag = f'{suite}_r{tid}_j{job_idx}'
    rt = f'/tmp/zoe_m7_rt_{tag}'
    os.environ['FASTRTPS_DEFAULT_PROFILES_FILE'] = FASTDDS_UDP_XML
    os.environ['ROS_DOMAIN_ID'] = str(40 + (job_idx % 75))
    os.environ['IGN_PARTITION'] = f'zoe_m7_{tag}'
    os.makedirs(TMP_LOG_DIR, exist_ok=True)
    log_path = os.path.join(TMP_LOG_DIR, f'{tag}.log')
    video_path = os.path.join(video_dir, f'{suite}_run{tid}.mp4') if record_vid else ''

    launch_cmd = [
        'ros2', 'launch', 'zoe_policy_sim', 'gz_nav2_legged.launch.py',
        'gui:=false', 'headless:=true', 'headless_rendering:=true', 'open_rviz:=false',
        f'bridge_chase_camera:={"true" if record_vid else "false"}',
        'use_slam:=true', 'use_nav2:=true', 'use_scan_tilt_filter:=true',
        'publish_3d_attitude_tf:=true', 'sim:=true', 'delay:=0', 'stand_ramp_sec:=2.0',
        f'single_thread_blas:={"true" if single_thread_blas else "false"}',
        f'spawn_x:={pair["start_x"]:.4f}', f'spawn_y:={pair["start_y"]:.4f}',
        'spawn_z:=0.1620', f'spawn_yaw:={pair["start_yaw"]:.6f}',
        f'runtime_dir:={rt}',
    ]
    logf = open(log_path, 'w', encoding='utf-8')
    proc = subprocess.Popen(launch_cmd, preexec_fn=os.setsid, stdout=logf, stderr=subprocess.STDOUT)

    rclpy.init()
    node = Node(f'nav_eval_{tag}')
    node.set_parameters([rclpy.parameter.Parameter('use_sim_time', rclpy.Parameter.Type.BOOL, True)])
    recorder = VideoFrameRecorder(out_path=video_path, fps=12.0) if record_vid else None

    state = {
        'mode': '',
        'saw_fault': False,
        'got_map': False,
        'x': pair['start_x'],
        'y': pair['start_y'],
        'tilt': 0.0,
        'min_clear': min_obstacle_clearance_m(pair['start_x'], pair['start_y']),
        'max_tilt': 0.0,
        'active': False,
        't0_sim': None,
        'time_pairs': [],  # (sim_t, wall_t)
    }

    def on_mode(m: String):
        state['mode'] = m.data.strip()
        if state['mode'] == 'FAULT':
            state['saw_fault'] = True

    def on_state(m: String):
        if not state['active']:
            return
        try:
            d = json.loads(m.data)
            if d.get('mode') == 'WALK' and 'sim_t' in d and 'wall_t' in d:
                state['time_pairs'].append((float(d['sim_t']), float(d['wall_t'])))
        except Exception:
            pass

    def on_odom(m: Odometry):
        p = m.pose.pose.position
        q = m.pose.pose.orientation
        _, tilt = quat_xyzw_to_yaw_and_tilt_deg(q.x, q.y, q.z, q.w)
        state['x'] = float(p.x)
        state['y'] = float(p.y)
        state['tilt'] = tilt
        if state['active']:
            clr = min_obstacle_clearance_m(state['x'], state['y'])
            if clr < state['min_clear']:
                state['min_clear'] = clr
            if tilt > state['max_tilt']:
                state['max_tilt'] = tilt

    def on_img(m: Image):
        if recorder is not None and state['active']:
            sim_el = (node.get_clock().now().nanoseconds * 1e-9) - (state['t0_sim'] or 0.0)
            dist_g = math.hypot(pair['goal_x'] - state['x'], pair['goal_y'] - state['y'])
            hud = f'{suite} r{tid} | t={sim_el:.1f}s dist={dist_g:.2f}m clr={state["min_clear"]:.2f}m'
            recorder.push_image_msg(m, hud_text=hud)

    node.create_subscription(String, '/zoe_policy/mode', on_mode, 20)
    node.create_subscription(String, '/zoe_policy/state', on_state, 50)
    node.create_subscription(Odometry, '/odom_gt_3d', on_odom, 50)
    node.create_subscription(OccupancyGrid, '/map', lambda m: state.__setitem__('got_map', True), 5)
    if recorder is not None:
        node.create_subscription(Image, '/chase_camera/image', on_img, 10)

    tf_buf = tf2_ros.Buffer()
    tf_lst = tf2_ros.TransformListener(tf_buf, node)
    bt_cli = node.create_client(GetState, '/bt_navigator/get_state')
    nav_ac = ActionClient(node, NavigateToPose, 'navigate_to_pose')

    try:
        t_wall0 = time.monotonic()
        bt_active = False
        while rclpy.ok() and (time.monotonic() - t_wall0) < 150.0:
            rclpy.spin_once(node, timeout_sec=0.05)
            if not bt_active and bt_cli.service_is_ready():
                fut = bt_cli.call_async(GetState.Request())
                rclpy.spin_until_future_complete(node, fut, timeout_sec=1.0)
                if fut.done() and fut.result() is not None and fut.result().current_state.label == 'active':
                    bt_active = True
            if (
                state['mode'] == 'WALK'
                and state['got_map']
                and bt_active
                and tf_buf.can_transform('map', 'odom', rclpy.time.Time())
                and nav_ac.wait_for_server(timeout_sec=0.05)
            ):
                break
        if not (state['mode'] == 'WALK' and state['got_map'] and bt_active):
            raise RuntimeError(f'Timed out waiting for stack ready (mode={state["mode"]}, map={state["got_map"]}, bt={bt_active})')

        # Transform odom(=world) goal pose into map frame to absorb SLAM origin offset
        tf_mo = tf_buf.lookup_transform('map', 'odom', rclpy.time.Time())
        _, _, yaw_mo = quat_xyzw_to_rpy(
            tf_mo.transform.rotation.x, tf_mo.transform.rotation.y,
            tf_mo.transform.rotation.z, tf_mo.transform.rotation.w,
        )
        tx, ty = tf_mo.transform.translation.x, tf_mo.transform.translation.y
        c, s = math.cos(yaw_mo), math.sin(yaw_mo)
        gx_map = tx + c * pair['goal_x'] - s * pair['goal_y']
        gy_map = ty + s * pair['goal_x'] + c * pair['goal_y']
        gyaw_map = pair['goal_yaw'] + yaw_mo
        gq = rpy_to_quat_xyzw(0.0, 0.0, gyaw_map)

        goal_msg = NavigateToPose.Goal()
        goal_msg.pose = PoseStamped()
        goal_msg.pose.header.frame_id = 'map'
        goal_msg.pose.header.stamp = node.get_clock().now().to_msg()
        goal_msg.pose.pose.position.x = gx_map
        goal_msg.pose.pose.position.y = gy_map
        goal_msg.pose.pose.orientation.x = gq[0]
        goal_msg.pose.pose.orientation.y = gq[1]
        goal_msg.pose.pose.orientation.z = gq[2]
        goal_msg.pose.pose.orientation.w = gq[3]

        state['t0_sim'] = node.get_clock().now().nanoseconds * 1e-9
        state['active'] = True
        send_fut = nav_ac.send_goal_async(goal_msg)
        while rclpy.ok() and not send_fut.done() and (time.monotonic() - t_wall0) < 180.0:
            rclpy.spin_once(node, timeout_sec=0.02)
        goal_handle = send_fut.result()
        if not goal_handle or not goal_handle.accepted:
            raise RuntimeError('NavigateToPose goal rejected')

        res_fut = goal_handle.get_result_async()
        nav_status = 'UNKNOWN'
        prev_proc: Dict[int, Tuple[int, str, float]] = {}
        last_cpu_t = time.monotonic()
        t_nav_wall0 = time.monotonic()
        cpu_hist: Dict[str, List[float]] = defaultdict(list)
        if sample_cpu:
            prev_proc, _ = _sample_proc_cpu_tree(proc.pid, {})
        while rclpy.ok():
            rclpy.spin_once(node, timeout_sec=0.02)
            if sample_cpu and (time.monotonic() - last_cpu_t) >= 1.0:
                prev_proc, deltas = _sample_proc_cpu_tree(proc.pid, prev_proc)
                for k, v in deltas.items():
                    cpu_hist[k].append(v)
                last_cpu_t = time.monotonic()
            sim_el = (node.get_clock().now().nanoseconds * 1e-9) - state['t0_sim']
            if res_fut.done():
                st = res_fut.result().status
                nav_status = f'STATUS_{st}'
                break
            if state['saw_fault'] or state['max_tilt'] > 50.0:
                nav_status = 'FELL_FAULT'
                break
            if sim_el >= 120.0:
                nav_status = 'TIMEOUT_120S'
                break
            if (time.monotonic() - t_nav_wall0) >= 450.0:
                nav_status = 'WALL_TIMEOUT_450S'
                break
                try:
                    cancel_fut = goal_handle.cancel_goal_async()
                    t_c = time.monotonic()
                    while not cancel_fut.done() and (time.monotonic() - t_c) < 2.0:
                        rclpy.spin_once(node, timeout_sec=0.02)
                except Exception:
                    pass
                break
            if (time.monotonic() - t_wall0) > 650.0:
                raise RuntimeError('Wall timeout 650s')

        sim_dur = (node.get_clock().now().nanoseconds * 1e-9) - state['t0_sim']
        frames = recorder.close() if recorder is not None else 0
        dist_err = math.hypot(state['x'] - pair['goal_x'], state['y'] - pair['goal_y'])
        collided = bool(state['min_clear'] < FOOTPRINT_RADIUS_M)
        fell = bool(state['saw_fault'] or state['max_tilt'] > 50.0)
        success = (dist_err <= 0.20) and (not collided) and (not fell) and (sim_dur <= 120.0)
        jitter = _compute_jitter_stats(state['time_pairs'])

        out_row = {
            'suite': suite,
            'id': tid,
            'pair': pair,
            'nav_status': nav_status,
            'final_goal_err_m': float(dist_err),
            'min_clearance_m': float(state['min_clear']),
            'collided': collided,
            'fell': fell,
            'max_tilt_deg': float(state['max_tilt']),
            'sim_dur_s': float(sim_dur),
            'success': success,
            'video_frames': frames,
            'video_path': video_path,
            'jitter': jitter,
        }
        if sample_cpu and cpu_hist:
            out_row['cpu_pct_mean_by_node'] = {
                k: round(float(np.mean(v)), 2) for k, v in sorted(cpu_hist.items(), key=lambda kv: -np.mean(kv[1]))
            }
            out_row['total_cpu_pct_mean'] = round(sum(out_row['cpu_pct_mean_by_node'].values()), 2)
        return out_row
    finally:
        if recorder is not None:
            recorder.close()
        node.destroy_node()
        rclpy.shutdown()
        stop_isolated_launch(proc, rt)
        logf.close()


def _summarize_suite(suite_name: str, runs: List[Dict]) -> Dict:
    n = len(runs)
    k = sum(1 for r in runs if r['success'])
    ci_lo, ci_hi = wilson_95_ci(k, n)
    p99_sims = [r['jitter']['sim_period_err_p99_ms'] for r in runs if r.get('jitter')]
    p99_walls = [r['jitter']['wall_period_err_vs_expected_p99_ms'] for r in runs if r.get('jitter')]
    rtfs = [r['jitter']['rtf'] for r in runs if r.get('jitter')]
    out = {
        'suite': suite_name,
        'runs': n,
        'successes': k,
        'success_rate': float(k / n) if n else 0.0,
        'wilson_95_ci': [ci_lo, ci_hi],
        'collisions': sum(1 for r in runs if r['collided']),
        'falls': sum(1 for r in runs if r['fell']),
        'mean_goal_err_m': float(np.mean([r['final_goal_err_m'] for r in runs])) if n else 0.0,
        'mean_sim_dur_s': float(np.mean([r['sim_dur_s'] for r in runs])) if n else 0.0,
        'mean_rtf': float(np.mean(rtfs)) if rtfs else 0.0,
        'min_rtf': float(np.min(rtfs)) if rtfs else 0.0,
        'sim_period_err_p99_ms_mean': float(np.mean(p99_sims)) if p99_sims else 0.0,
        'sim_period_err_p99_ms_max': float(np.max(p99_sims)) if p99_sims else 0.0,
        'wall_period_err_vs_expected_p99_ms_mean': float(np.mean(p99_walls)) if p99_walls else 0.0,
        'per_run': runs,
    }
    cpu_runs = [r['cpu_pct_mean_by_node'] for r in runs if r.get('cpu_pct_mean_by_node')]
    if cpu_runs:
        all_keys = sorted({k for c in cpu_runs for k in c.keys()})
        cpu_agg = {k: round(float(np.mean([c.get(k, 0.0) for c in cpu_runs])), 2) for k in all_keys}
        out['cpu_pct_mean_by_node'] = dict(sorted(cpu_agg.items(), key=lambda kv: -kv[1]))
        out['total_cpu_pct_mean'] = round(sum(out['cpu_pct_mean_by_node'].values()), 2)
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--mode', choices=['stopping', 'nav20', 'obstacle10', 'all'], default='all')
    parser.add_argument('--workers', type=int, default=2)
    parser.add_argument('--limit', type=int, default=0)
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--video-dir', type=str, default=DEFAULT_VIDEO_DIR)
    parser.add_argument('--out-stop', type=str, default=DEFAULT_STOP_JSON)
    parser.add_argument('--out-nav', type=str, default=DEFAULT_NAV_JSON)
    parser.add_argument('--single-thread-blas', choices=['true', 'false'], default='true')
    parser.add_argument('--no-video', action='store_true')
    parser.add_argument('--sample-cpu', action='store_true')
    args = parser.parse_args()

    # Pre-create Humble Nav2 YAML before launching concurrent workers to avoid tmp write races
    prepare_nav2_params(os.path.join(PKG_ROOT, 'config', 'nav2_legged_overlay.yaml'))
    os.makedirs(args.video_dir, exist_ok=True)

    if args.mode in ('stopping', 'all'):
        print('=== Running M7 Stopping Distance Evaluation ===', flush=True)
        run_stopping_eval(out_json=args.out_stop)

    if args.mode in ('nav20', 'obstacle10', 'all'):
        suites_to_run = []
        if args.mode in ('nav20', 'all'):
            pairs20 = sample_nav20_pairs(20)
            if args.limit > 0:
                pairs20 = pairs20[:args.limit]
            suites_to_run.append(('nav20', pairs20))
        if args.mode in ('obstacle10', 'all'):
            pairs10 = sample_obstacle10_pairs(10)
            if args.limit > 0:
                pairs10 = pairs10[:args.limit]
            suites_to_run.append(('obstacle10', pairs10))

        existing = {}
        if args.resume and os.path.isfile(args.out_nav):
            with open(args.out_nav, 'r', encoding='utf-8') as f:
                existing = json.load(f)

        all_runs_by_suite = {s: list(existing.get(s, {}).get('per_run', [])) for s, _ in suites_to_run}
        job_counter = 0

        for sname, pairs in suites_to_run:
            done_ids = {r['id'] for r in all_runs_by_suite[sname]}
            pending = [p for p in pairs if p['id'] not in done_ids]
            print(f'\n=== Running M7 Suite [{sname}] ({len(pending)} pending / {len(pairs)} total, {args.workers} workers) ===', flush=True)
            jobs = []
            for p in pending:
                rec = (not args.no_video) and (p['id'] < 5)
                jobs.append((
                    job_counter, sname, p, rec, args.video_dir,
                    (args.single_thread_blas == 'true'), bool(args.sample_cpu),
                ))
                job_counter += 1

            with ProcessPoolExecutor(max_workers=args.workers) as ex:
                futs = [ex.submit(_run_nav_trial, j) for j in jobs]
                for fut in as_completed(futs):
                    res = fut.result()
                    all_runs_by_suite[sname].append(res)
                    all_runs_by_suite[sname].sort(key=lambda x: x['id'])
                    j = res.get('jitter', {})
                    print(
                        f'  [{sname} r{res["id"]+1}/{len(pairs)}] {res["nav_status"]} '
                        f'err={res["final_goal_err_m"]:.3f}m clr={res["min_clearance_m"]:.3f}m '
                        f't={res["sim_dur_s"]:.1f}s rtf={j.get("rtf",0):.3f}x '
                        f'p99_sim={j.get("sim_period_err_p99_ms",0):.2f}ms '
                        f'vid={res["video_frames"]}f ok={res["success"]}',
                        flush=True,
                    )
                    existing[sname] = _summarize_suite(sname, all_runs_by_suite[sname])
                    os.makedirs(os.path.dirname(os.path.abspath(args.out_nav)), exist_ok=True)
                    with open(args.out_nav, 'w', encoding='utf-8') as f:
                        json.dump(existing, f, indent=2)

            if not pending and sname in existing:
                existing[sname] = _summarize_suite(sname, all_runs_by_suite[sname])

        print('\n=== M7 NAV2 SUMMARY ===')
        for sname, _ in suites_to_run:
            s = existing[sname]
            lo, hi = s['wilson_95_ci']
            print(
                f'{sname:10s}: {s["successes"]}/{s["runs"]} ({100*s["success_rate"]:.1f}%, '
                f'Wilson 95% CI [{100*lo:.1f}%, {100*hi:.1f}%]), coll={s["collisions"]}, '
                f'fell={s["falls"]}, rtf={s["mean_rtf"]:.3f}x, '
                f'p99_sim={s["sim_period_err_p99_ms_mean"]:.2f}ms'
            )


if __name__ == '__main__':
    main()

