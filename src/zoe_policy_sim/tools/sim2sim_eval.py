#!/usr/bin/env python3
"""
sim2sim_eval.py — Gate S4 Closed-Loop Sim-to-Sim Evaluation in Gazebo.

Runs 10 headless episodes per condition (varying spawn_yaw across [-pi, pi)) plus a 30 s
zero-command stand check against frozen Isaac Lab Stage 2 benchmarks, and optionally records
a 15 s walking demo rosbag.
"""

import argparse
import contextlib
import json
import math
import os
import shutil
import signal
import subprocess
import time
from typing import Dict, List, Tuple
import numpy as np
import rclpy
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry
from rclpy.node import Node
from std_msgs.msg import String

DEFAULT_RESULTS_JSON = os.path.abspath(
    os.path.join(os.path.dirname(__file__), '..', 'test', 'sim2sim_eval_results.json')
)

# Frozen Isaac Stage 2 reference targets & Gate S4 pass criteria
BENCHMARKS = {
    'c1_zero': {'cmd': (0.0, 0.0, 0.0), 'dur': 5.0, 'window': 4.0},
    'c2_fwd': {'cmd': (0.15, 0.0, 0.0), 'dur': 10.0, 'window': 8.0, 'isaac': 0.152, 'thresh': 0.80 * 0.152},
    'c3_yaw': {'cmd': (0.0, 0.0, 0.40), 'dur': 5.0, 'window': 4.0, 'isaac': 0.377, 'thresh': 0.50 * 0.377},
    'c4_strafe': {'cmd': (0.0, 0.12, 0.0), 'dur': 5.0, 'window': 4.0, 'isaac': 0.114, 'thresh': 0.50 * 0.114},
    'c5_bwd': {'cmd': (-0.12, 0.0, 0.0), 'dur': 5.0, 'window': 4.0, 'isaac': -0.127, 'thresh': -0.50 * 0.127},
    'stand30': {'cmd': (0.0, 0.0, 0.0), 'dur': 30.0, 'window': 24.0},
}


def quat_xyzw_to_yaw_and_tilt_deg(qx: float, qy: float, qz: float, qw: float) -> Tuple[float, float]:
    norm = math.sqrt(qx * qx + qy * qy + qz * qz + qw * qw)
    if norm < 1e-6:
        return 0.0, 0.0
    x, y, z, w = qx / norm, qy / norm, qz / norm, qw / norm
    yaw = math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))
    bz = max(-1.0, min(1.0, 1.0 - 2.0 * (x * x + y * y)))
    tilt_deg = math.degrees(math.acos(bz))
    return yaw, tilt_deg


class EvalMonitorNode(Node):
    def __init__(self):
        super().__init__('sim2sim_eval_monitor')
        self.cmd_pub = self.create_publisher(Twist, '/cmd_vel', 10)
        self.create_subscription(Odometry, '/odom', self._on_odom, 50)
        self.create_subscription(String, '/zoe_policy/mode', self._on_mode, 20)

        self.mode = ''
        self.saw_fault = False
        self.odom_samples: List[Tuple[float, float, float, float, float, float]] = []
        self.cmd_vec = (0.0, 0.0, 0.0)
        self.create_timer(0.05, self._pub_cmd)

    def _now_sec(self) -> float:
        return self.get_clock().now().nanoseconds * 1e-9

    def _pub_cmd(self):
        msg = Twist()
        msg.linear.x = float(self.cmd_vec[0])
        msg.linear.y = float(self.cmd_vec[1])
        msg.angular.z = float(self.cmd_vec[2])
        self.cmd_pub.publish(msg)

    def _on_mode(self, msg: String):
        self.mode = msg.data.strip()
        if self.mode == 'FAULT':
            self.saw_fault = True

    def _on_odom(self, msg: Odometry):
        now = self._now_sec()
        if now <= 0.0:
            return
        p = msg.pose.pose.position
        q = msg.pose.pose.orientation
        yaw, tilt_deg = quat_xyzw_to_yaw_and_tilt_deg(q.x, q.y, q.z, q.w)
        self.odom_samples.append((now, float(p.x), float(p.y), float(p.z), yaw, tilt_deg))


def _stop_proc_group(proc: subprocess.Popen):
    try:
        pgid = os.getpgid(proc.pid)
        os.killpg(pgid, signal.SIGINT)
        proc.wait(timeout=6)
    except Exception:
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
            proc.wait(timeout=4)
        except Exception:
            pass
    # Ensure any re-parented Ignition Gazebo server / ROS helper exits before next run
    for pattern in ('policy_world_runtime.sdf', 'hexa_rl_runtime.urdf', 'zoe_policy_node'):
        subprocess.run(['pkill', '-9', '-f', pattern], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    time.sleep(0.5)


_LAUNCH_COUNTER = 0


@contextlib.contextmanager
def launch_gazebo_policy(spawn_yaw: float, stand_ramp_sec: float = 1.5, delay_steps: int = 0):
    global _LAUNCH_COUNTER
    _LAUNCH_COUNTER += 1
    os.environ['ROS_DOMAIN_ID'] = str(10 + (_LAUNCH_COUNTER % 80))

    launch_cmd = [
        'ros2', 'launch', 'zoe_policy_sim', 'gz_policy.launch.py',
        'gui:=false', 'headless:=true', 'run_policy:=true', 'control_mode:=effort',
        'sim:=true', f'delay:={delay_steps}', f'stand_ramp_sec:={stand_ramp_sec}',
        f'spawn_yaw:={spawn_yaw:.6f}',
    ]
    log_f = open('/tmp/zoe_sim2sim_launch.log', 'w', encoding='utf-8')
    proc = subprocess.Popen(
        launch_cmd,
        preexec_fn=os.setsid,
        stdout=log_f,
        stderr=subprocess.STDOUT,
    )
    try:
        rclpy.init()
        node = EvalMonitorNode()
        node.set_parameters([rclpy.parameter.Parameter('use_sim_time', rclpy.Parameter.Type.BOOL, True)])
        yield node
    finally:
        try:
            rclpy.shutdown()
        except Exception:
            pass
        _stop_proc_group(proc)
        log_f.close()


def wait_for_walk(node: EvalMonitorNode, wall_timeout_s: float = 35.0):
    t_wall0 = time.monotonic()
    while rclpy.ok() and node.mode != 'WALK':
        rclpy.spin_once(node, timeout_sec=0.02)
        if node.saw_fault:
            raise RuntimeError('Policy entered FAULT during STAND ramp')
        if (time.monotonic() - t_wall0) > wall_timeout_s:
            raise RuntimeError(f'Timed out waiting for WALK mode (last mode={node.mode!r})')


def spin_sim_seconds(node: EvalMonitorNode, dur_s: float, wall_timeout_s: float = 120.0):
    t_wall0 = time.monotonic()
    t0 = node._now_sec()
    while rclpy.ok() and (node._now_sec() - t0) < dur_s:
        rclpy.spin_once(node, timeout_sec=0.01)
        if (time.monotonic() - t_wall0) > wall_timeout_s:
            raise RuntimeError(f'Timed out waiting {dur_s}s sim time')


def analyze_window(samples: List[Tuple[float, float, float, float, float, float]], t_start: float, t_end: float, saw_fault: bool) -> Dict:
    all_arr = np.array(samples, dtype=np.float64)
    heights_all = all_arr[:, 3]
    tilts_all = all_arr[:, 5]
    fell = bool(saw_fault or np.min(heights_all) < 0.06 or np.max(tilts_all) > 50.0)

    win = all_arr[(all_arr[:, 0] >= t_start) & (all_arr[:, 0] <= t_end)]
    if len(win) < 5:
        win = all_arr[-min(len(all_arr), 10):]

    ts = win[:, 0]
    xs = win[:, 1]
    ys = win[:, 2]
    zs = win[:, 3]
    yaws = np.unwrap(win[:, 4])
    tilts = win[:, 5]

    dt_tot = max(1e-6, float(ts[-1] - ts[0]))
    dx = np.diff(xs)
    dy = np.diff(ys)
    yaw_mid = 0.5 * (yaws[:-1] + yaws[1:])
    body_dx = dx * np.cos(yaw_mid) + dy * np.sin(yaw_mid)
    body_dy = -dx * np.sin(yaw_mid) + dy * np.cos(yaw_mid)

    vx_body = float(np.sum(body_dx) / dt_tot)
    vy_body = float(np.sum(body_dy) / dt_tot)
    wz_body = float((yaws[-1] - yaws[0]) / dt_tot)
    world_drift = float(math.hypot(xs[-1] - xs[0], ys[-1] - ys[0]))

    return {
        'fell': fell,
        'vx_body': vx_body,
        'vy_body': vy_body,
        'wz_body': wz_body,
        'mean_height': float(np.mean(zs)),
        'min_height': float(np.min(heights_all)),
        'mean_tilt_deg': float(np.mean(tilts)),
        'max_tilt_deg': float(np.max(tilts_all)),
        'world_drift_m': world_drift,
        'samples': int(len(win)),
    }


def run_condition(cond: str, runs: int, delay_steps: int) -> Dict:
    spec = BENCHMARKS[cond]
    yaws = np.linspace(-math.pi, math.pi, runs, endpoint=False) if runs > 1 else np.array([0.0])
    per_run = []
    for idx, yaw0 in enumerate(yaws):
        last_exc = None
        for attempt in range(3):
            try:
                with launch_gazebo_policy(spawn_yaw=float(yaw0), stand_ramp_sec=1.5, delay_steps=delay_steps) as node:
                    node.cmd_vec = (0.0, 0.0, 0.0)
                    wait_for_walk(node)
                    node.odom_samples.clear()
                    t0 = node._now_sec()
                    node.cmd_vec = spec['cmd']
                    spin_sim_seconds(node, spec['dur'], wall_timeout_s=max(120.0, spec['dur'] * 8.0))
                    t_end = t0 + spec['dur']
                    t_win0 = t_end - spec['window']
                    res = analyze_window(node.odom_samples, t_win0, t_end, node.saw_fault)
                    break
            except RuntimeError as exc:
                last_exc = exc
                print(f'  [{cond} run {idx+1}/{runs} attempt {attempt+1} retrying after error: {exc}]', flush=True)
        else:
            raise RuntimeError(f'{cond} run {idx+1} failed after retry: {last_exc}')
        res['run'] = idx
        res['spawn_yaw_deg'] = float(math.degrees(yaw0))
        per_run.append(res)
        print(
            f'  [{cond} run {idx+1}/{runs} yaw0={res["spawn_yaw_deg"]:+6.1f}°] '
            f'vx={res["vx_body"]:+.3f} vy={res["vy_body"]:+.3f} wz={res["wz_body"]:+.3f} | '
            f'h={res["mean_height"]:.4f}m max_tilt={res["max_tilt_deg"]:.2f}° fell={res["fell"]}',
            flush=True,
        )

    falls = sum(1 for r in per_run if r['fell'])
    summary = {
        'condition': cond,
        'runs': runs,
        'falls': falls,
        'per_run': per_run,
        'mean_vx': float(np.mean([r['vx_body'] for r in per_run])),
        'mean_vy': float(np.mean([r['vy_body'] for r in per_run])),
        'mean_wz': float(np.mean([r['wz_body'] for r in per_run])),
        'mean_height': float(np.mean([r['mean_height'] for r in per_run])),
        'max_tilt_deg': float(np.max([r['max_tilt_deg'] for r in per_run])),
        'mean_drift_m': float(np.mean([r['world_drift_m'] for r in per_run])),
    }
    if cond == 'c1_zero':
        summary['passed'] = (falls == 0) and (abs(summary['mean_height'] - 0.142) <= 0.015) and (summary['max_tilt_deg'] < 15.0)
    elif cond == 'stand30':
        summary['passed'] = (falls == 0) and (abs(summary['mean_height'] - 0.142) <= 0.010) and (summary['max_tilt_deg'] < 5.0)
    elif cond == 'c2_fwd':
        n_ok = sum(1 for r in per_run if (not r['fell']) and (r['vx_body'] >= spec['thresh']))
        req_ok = runs if runs < 10 else 8
        summary['runs_passing'] = n_ok
        summary['passed'] = (falls == 0) and (n_ok >= req_ok)
    elif cond == 'c3_yaw':
        n_ok = sum(1 for r in per_run if (not r['fell']) and (r['wz_body'] >= spec['thresh']))
        summary['runs_passing'] = n_ok
        summary['passed'] = (falls == 0) and (n_ok >= max(1, int(0.8 * runs)))
    elif cond == 'c4_strafe':
        n_ok = sum(1 for r in per_run if (not r['fell']) and (r['vy_body'] >= spec['thresh']))
        summary['runs_passing'] = n_ok
        summary['passed'] = (falls == 0) and (n_ok >= max(1, int(0.8 * runs)))
    elif cond == 'c5_bwd':
        n_ok = sum(1 for r in per_run if (not r['fell']) and (r['vx_body'] <= spec['thresh']))
        summary['runs_passing'] = n_ok
        summary['passed'] = (falls == 0) and (n_ok >= max(1, int(0.8 * runs)))
    return summary


def record_demo_bag(bag_dir: str, delay_steps: int = 0) -> None:
    if os.path.exists(bag_dir):
        shutil.rmtree(bag_dir)
    topics = [
        '/clock', '/odom', '/imu', '/joint_states', '/cmd_vel',
        '/zoe_pd_controller/commands', '/zoe_policy/mode', '/zoe_policy/state',
    ]
    with launch_gazebo_policy(spawn_yaw=0.0, stand_ramp_sec=1.5, delay_steps=delay_steps) as node:
        node.cmd_vec = (0.0, 0.0, 0.0)
        wait_for_walk(node)
        bag_proc = subprocess.Popen(
            ['ros2', 'bag', 'record', '-o', bag_dir] + topics,
            preexec_fn=os.setsid,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        try:
            script = [
                ((0.0, 0.0, 0.0), 2.0),
                ((0.15, 0.0, 0.0), 6.0),
                ((0.0, 0.0, 0.40), 3.0),
                ((0.0, 0.12, 0.0), 3.0),
                ((0.0, 0.0, 0.0), 1.0),
            ]
            for cmd, dur in script:
                node.cmd_vec = cmd
                spin_sim_seconds(node, dur, wall_timeout_s=60.0)
        finally:
            _stop_proc_group(bag_proc)
    print(f'[record_demo_bag] Saved rosbag to {bag_dir}', flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--runs', type=int, default=10)
    parser.add_argument('--delay', type=int, default=0)
    parser.add_argument('--conditions', type=str, default='c1_zero,c2_fwd,c3_yaw,c4_strafe,c5_bwd,stand30')
    parser.add_argument('--out', type=str, default=DEFAULT_RESULTS_JSON)
    parser.add_argument('--record-bag', type=str, default='')
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args()

    if args.record_bag:
        record_demo_bag(args.record_bag, delay_steps=args.delay)
        if not args.conditions or args.conditions == 'none':
            return

    conds = [c.strip() for c in args.conditions.split(',') if c.strip() and c.strip() != 'none']
    summaries = {}
    if args.resume and os.path.isfile(args.out):
        with open(args.out, 'r', encoding='utf-8') as f:
            prev = json.load(f)
        summaries = dict(prev.get('summaries', {}))
        print(f'[resume] Loaded completed conditions from {args.out}: {list(summaries.keys())}', flush=True)

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    for c in conds:
        if c in summaries:
            print(f'\n=== Skipping already-completed {c} ===', flush=True)
            continue
        n_runs = 1 if c == 'stand30' else args.runs
        print(f'\n=== Running {c} ({n_runs} run(s)) ===', flush=True)
        s = run_condition(c, runs=n_runs, delay_steps=args.delay)
        summaries[c] = s
        all_passed_now = all(v.get('passed', False) for v in summaries.values())
        with open(args.out, 'w', encoding='utf-8') as f:
            json.dump({'all_passed': all_passed_now, 'summaries': summaries}, f, indent=2)

    all_passed = all(summaries[c]['passed'] for c in conds)
    with open(args.out, 'w', encoding='utf-8') as f:
        json.dump({'all_passed': all_passed, 'summaries': summaries}, f, indent=2)

    print('\n=== GATE S4 SIM-TO-SIM SUMMARY ===')
    for c, s in summaries.items():
        print(
            f'{c:10s} | runs={s["runs"]:2d} | falls={s["falls"]} | '
            f'vx={s["mean_vx"]:+.3f} vy={s["mean_vy"]:+.3f} wz={s["mean_wz"]:+.3f} | '
            f'h={s["mean_height"]:.4f}m max_tilt={s["max_tilt_deg"]:.2f}° | '
            f'{"PASS" if s["passed"] else "FAIL"}'
        )
    print(f'GATE S4: {"PASS" if all_passed else "FAIL"}')
    if not all_passed:
        raise SystemExit(1)


if __name__ == '__main__':
    main()

