#!/usr/bin/env python3
"""
test_scan_floor_tilt.py — Verify M7 scan-plane-hits-floor behavior at ~9 deg tilt in Gazebo.

Tests both configured RPLidar A1 mounting heights:
  - `lidar_z = 0.250 m` (hexa.urdf base_link-v1 offset default)
  - `lidar_z = 0.144 m` (top-plate + A1 scan plane height)

For each mounting height, stands upright until SLAM + Nav2 activate, then holds a
closed-loop pitched stance (~+9.0 deg nose-down in `sim_world_legged.sdf` at `(0, 0)`,
where walls are 5.0 m away and the straight-ahead +/-15 deg corridor has zero obstacles),
comparing:
  1. **Flat TF bug (`publish_3d_attitude_tf:=false`, `use_scan_tilt_filter:=false`)**:
     Shows exact floor-hit range `r_meas` vs analytical `h_lidar_world / sin(pitch)`, count of
     floor-hit beams `< 3.5 m` in the +/-15 deg front sector, and Nav2 `local_costmap` marking
     phantom lethal obstacle cells directly ahead.
  2. **3D Attitude TF + Tilt Filter (`publish_3d_attitude_tf:=true`, `use_scan_tilt_filter:=true`)**:
     Verifies `zoe_scan_tilt_filter` drops those tilted floor returns (`/scan_tilt_filter/dropped_count`)
     while keeping real walls untouched and keeping the forward `local_costmap` corridor clear.
"""

import json
import math
import os
import subprocess
import sys
import time
from typing import Dict, List, Optional, Tuple
import numpy as np
import rclpy
from lifecycle_msgs.srv import GetState
from nav_msgs.msg import OccupancyGrid, Odometry
from rclpy.node import Node
from sensor_msgs.msg import LaserScan
from std_msgs.msg import Float64MultiArray, Int32

TOOLS_DIR = os.path.dirname(os.path.abspath(__file__))
PKG_ROOT = os.path.abspath(os.path.join(TOOLS_DIR, '..'))
if TOOLS_DIR not in sys.path:
    sys.path.insert(0, TOOLS_DIR)
if PKG_ROOT not in sys.path:
    sys.path.insert(0, PKG_ROOT)

from friction_sensitivity import stop_isolated_launch
from zoe_policy_sim.foot_kinematics import compute_foot_tips_in_base
from zoe_policy_sim.sim_odom_tf import quat_xyzw_to_rpy

DEFAULT_OUT_JSON = os.path.join(PKG_ROOT, 'test', 'm7_scan_floor_tilt_results.json')
FASTDDS_UDP_XML = os.path.join(PKG_ROOT, 'config', 'fastdds_udp_only.xml')

_LEG_ORDER = [6, 1, 5, 4, 3, 2]
_Q_DEFAULT = np.array([0.0] * 12 + [-math.pi / 2.0] * 6, dtype=np.float64)
_DEFAULT_TIPS = compute_foot_tips_in_base(_Q_DEFAULT)
_X_RATIOS = [float(_DEFAULT_TIPS[f'NFOOT{leg}'][0]) / 0.2157 for leg in _LEG_ORDER]


def _pitched_stance_cmd(dt_max: float) -> List[float]:
    """Coplanar 6-leg stance holding upright height (~0.141 m) at +9.1 deg pitch when dt_max=0.45."""
    q = _Q_DEFAULT.copy()
    for i, xr in enumerate(_X_RATIOS):
        d = -float(dt_max) * xr
        q[6 + i] = d
        q[12 + i] = -math.pi / 2.0 + d
    return [float(v) for v in q]


def _run_case_once(
    job_idx: int,
    lidar_z: float,
    mitigation_on: bool,
) -> Dict:
    tag = f'z{int(round(lidar_z * 1000))}_{"mitigated" if mitigation_on else "flat_tf"}'
    rt = f'/tmp/zoe_m7_tilt_{tag}'
    os.environ['FASTRTPS_DEFAULT_PROFILES_FILE'] = FASTDDS_UDP_XML
    os.environ['ROS_DOMAIN_ID'] = str(94 + job_idx)
    os.environ['IGN_PARTITION'] = f'zoe_m7_tilt_{tag}'
    log_path = f'/tmp/zoe_m7_tilt_{tag}.log'
    logf = open(log_path, 'w', encoding='utf-8')

    launch_cmd = [
        'ros2', 'launch', 'zoe_policy_sim', 'gz_nav2_legged.launch.py',
        'gui:=false', 'headless:=true', 'headless_rendering:=true', 'open_rviz:=false',
        'use_slam:=true', 'use_nav2:=true', 'run_policy:=false',
        f'lidar_z:={lidar_z:.4f}',
        f'publish_3d_attitude_tf:={"true" if mitigation_on else "false"}',
        f'use_scan_tilt_filter:={"true" if mitigation_on else "false"}',
        f'runtime_dir:={rt}',
    ]
    proc = subprocess.Popen(launch_cmd, preexec_fn=os.setsid, stdout=logf, stderr=subprocess.STDOUT)
    rclpy.init()
    node = Node(f'tilt_eval_{tag}')
    node.set_parameters([rclpy.parameter.Parameter('use_sim_time', rclpy.Parameter.Type.BOOL, True)])

    state = {
        'base_z': None,
        'roll_deg': 0.0,
        'pitch_deg': 0.0,
        'scan': None,
        'scan_raw': None,
        'costmap': None,
        'dropped': 0,
    }

    def on_odom(msg: Odometry):
        r, p, _ = quat_xyzw_to_rpy(
            msg.pose.pose.orientation.x,
            msg.pose.pose.orientation.y,
            msg.pose.pose.orientation.z,
            msg.pose.pose.orientation.w,
        )
        state['base_z'] = float(msg.pose.pose.position.z)
        state['roll_deg'] = math.degrees(r)
        state['pitch_deg'] = math.degrees(p)

    node.create_subscription(Odometry, '/odom_gt_3d', on_odom, 20)
    node.create_subscription(LaserScan, '/scan', lambda m: state.__setitem__('scan', m), 10)
    if mitigation_on:
        node.create_subscription(LaserScan, '/scan_raw', lambda m: state.__setitem__('scan_raw', m), 10)
        node.create_subscription(Int32, '/scan_tilt_filter/dropped_count', lambda m: state.__setitem__('dropped', int(m.data)), 10)
    node.create_subscription(OccupancyGrid, '/local_costmap/costmap', lambda m: state.__setitem__('costmap', m), 10)
    pub_pd = node.create_publisher(Float64MultiArray, '/zoe_pd_controller/commands', 10)
    bt_cli = node.create_client(GetState, '/bt_navigator/get_state')

    try:
        # 1. Stand upright (delta=0) until SLAM + Nav2 bt_navigator are active
        t0 = time.monotonic()
        bt_active = False
        q_zero = _pitched_stance_cmd(0.0)
        while (time.monotonic() - t0) < 75.0:
            msg = Float64MultiArray()
            msg.data = q_zero
            pub_pd.publish(msg)
            rclpy.spin_once(node, timeout_sec=0.05)
            if not bt_active and bt_cli.service_is_ready():
                fut = bt_cli.call_async(GetState.Request())
                rclpy.spin_until_future_complete(node, fut, timeout_sec=1.0)
                if fut.done() and fut.result() is not None and fut.result().current_state.label == 'active':
                    bt_active = True
            if bt_active and state['base_z'] is not None and state['base_z'] > 0.12 and state['scan'] is not None:
                break

        # 2. Smoothly ramp coplanar pitch target to dt_max=0.45 (~+9.1 deg nose-down, base_z ~0.141 m)
        t_ramp = time.monotonic()
        delta = 0.0
        while (time.monotonic() - t_ramp) < 2.5:
            alpha = min(1.0, (time.monotonic() - t_ramp) / 2.0)
            delta = 0.45 * alpha
            msg = Float64MultiArray()
            msg.data = _pitched_stance_cmd(delta)
            pub_pd.publish(msg)
            rclpy.spin_once(node, timeout_sec=0.02)

        # 3. Hold steady dt_max=0.45 for 4.0 s wall time so local_costmap updates cleanly at 5 Hz
        state['costmap'] = None
        q_hold = _pitched_stance_cmd(0.45)
        t_hold = time.monotonic()
        while (time.monotonic() - t_hold) < 4.0:
            msg = Float64MultiArray()
            msg.data = q_hold
            pub_pd.publish(msg)
            rclpy.spin_once(node, timeout_sec=0.05)

        assert state['base_z'] is not None and state['scan'] is not None, 'Missing odom or scan'
        pitch_rad = math.radians(max(0.5, state['pitch_deg']))
        h_lidar_world = state['base_z'] + lidar_z * math.cos(pitch_rad)
        r_floor_analytic = h_lidar_world / math.sin(pitch_rad)

        # +/-15 deg straight-ahead corridor toward wall_east (x=4.9 m), clear of diagonal obstacles
        def _scan_front_floor_stats(scan_msg: LaserScan) -> Tuple[int, Optional[float], Optional[float]]:
            rng = np.asarray(scan_msg.ranges, dtype=np.float64)
            ang = scan_msg.angle_min + scan_msg.angle_increment * np.arange(len(rng))
            front = (np.abs(ang) <= math.radians(15.0)) & np.isfinite(rng) & (rng >= scan_msg.range_min) & (rng < 4.5)
            vals = rng[front]
            if len(vals) == 0:
                return 0, None, None
            return int(np.sum(vals < 3.5)), float(np.min(vals)), float(np.median(vals))

        n_floor_scan, min_front_scan, med_front_scan = _scan_front_floor_stats(state['scan'])
        if mitigation_on and state['scan_raw'] is not None:
            n_floor_raw, min_front_raw, med_front_raw = _scan_front_floor_stats(state['scan_raw'])
        else:
            n_floor_raw, min_front_raw, med_front_raw = n_floor_scan, min_front_scan, med_front_scan

        cm = state['costmap']
        cm_lethal_front = 0
        min_lethal_x = None
        if cm is not None:
            data = np.asarray(cm.data, dtype=np.int32).reshape((cm.info.height, cm.info.width))
            res = cm.info.resolution
            ox, oy = cm.info.origin.position.x, cm.info.origin.position.y
            ys, xs = np.where(data >= 99)
            if len(xs) > 0:
                wx = ox + (xs + 0.5) * res
                wy = oy + (ys + 0.5) * res
                # Front corridor wx in [0.4, 3.5], |wy| < 0.7 (walls are at x=4.9, obstacles outside |y|<0.9 or x>1.0 diagonal)
                in_corridor = (wx > 0.40) & (wx < 3.50) & (np.abs(wy) < 0.70)
                cm_lethal_front = int(np.sum(in_corridor))
                if cm_lethal_front > 0:
                    min_lethal_x = float(np.min(wx[in_corridor]))

        return {
            'tag': tag,
            'lidar_z_param_m': lidar_z,
            'mitigation_on': mitigation_on,
            'bt_active': bt_active,
            'settled_delta_rad': delta,
            'measured_base_z_m': state['base_z'],
            'measured_pitch_deg': state['pitch_deg'],
            'measured_roll_deg': state['roll_deg'],
            'h_lidar_world_m': h_lidar_world,
            'r_floor_analytic_m': r_floor_analytic,
            'raw_scan_front15_beams_lt_3p5m': n_floor_raw,
            'raw_scan_front15_min_m': min_front_raw,
            'raw_scan_front15_median_m': med_front_raw,
            'post_scan_front15_beams_lt_3p5m': n_floor_scan,
            'post_scan_front15_min_m': min_front_scan,
            'tilt_filter_dropped_beams': state['dropped'] if mitigation_on else 0,
            'local_costmap_phantom_lethal_front_corridor': cm_lethal_front,
            'local_costmap_nearest_phantom_x_m': min_lethal_x,
        }
    finally:
        node.destroy_node()
        rclpy.shutdown()
        stop_isolated_launch(proc, rt)
        logf.close()


def _run_case(
    job_idx: int,
    lidar_z: float,
    mitigation_on: bool,
) -> Dict:
    last_res = None
    for attempt in range(2):
        res = _run_case_once(job_idx + attempt * 10, lidar_z, mitigation_on)
        last_res = res
        if res['bt_active']:
            return res
    raise RuntimeError(f'Case lidar_z={lidar_z} mit={mitigation_on} failed bt_active=True after 2 attempts: {last_res}')


def main():
    cases = [
        (0, 0.250, False),
        (1, 0.250, True),
        (2, 0.144, False),
        (3, 0.144, True),
    ]
    results = []
    for idx, lz, mit in cases:
        print(f'=== Running scan-floor-tilt check lidar_z={lz:.3f}m mitigation={mit} ===', flush=True)
        res = _run_case(idx, lz, mit)
        results.append(res)
        print(' ', json.dumps(res), flush=True)

    os.makedirs(os.path.dirname(DEFAULT_OUT_JSON), exist_ok=True)
    with open(DEFAULT_OUT_JSON, 'w', encoding='utf-8') as f:
        json.dump({'cases': results}, f, indent=2)
    print(f'\n[test_scan_floor_tilt] Saved {DEFAULT_OUT_JSON}')


if __name__ == '__main__':
    main()
