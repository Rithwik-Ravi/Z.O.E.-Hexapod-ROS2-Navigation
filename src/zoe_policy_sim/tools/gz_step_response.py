#!/usr/bin/env python3
"""
gz_step_response.py — Measure Gazebo resting chatter and loaded standing step response (Gate S3).

Compares 2, 5, and 10 deg steps on NCCUP1_joint, NTHIGH1_joint, and NFOOT1_joint against
`golden_step_response.json` from Isaac Lab. Each measurement runs in its own isolated
headless Gazebo session so ground contact / slip history never leaks across steps.
"""

import argparse
import contextlib
import json
import math
import os
import signal
import subprocess
import time
import numpy as np
import rclpy
from nav_msgs.msg import Odometry
from rclpy.node import Node
from sensor_msgs.msg import JointState
from std_msgs.msg import Float64MultiArray

from zoe_policy_sim.contract import EXPECTED_JOINT_ORDER

DEFAULT_STAND = [0.0] * 12 + [-math.pi / 2.0] * 6


def compute_rise_time_10_90(t: np.ndarray, q: np.ndarray, q0: float, q_final: float) -> float:
    amp = q_final - q0
    if abs(amp) < 1e-6:
        return 0.0
    y10 = q0 + 0.1 * amp
    y90 = q0 + 0.9 * amp
    if amp > 0:
        i10 = int(np.argmax(q >= y10)) if np.any(q >= y10) else len(q) - 1
        i90 = int(np.argmax(q >= y90)) if np.any(q >= y90) else len(q) - 1
    else:
        i10 = int(np.argmax(q <= y10)) if np.any(q <= y10) else len(q) - 1
        i90 = int(np.argmax(q <= y90)) if np.any(q <= y90) else len(q) - 1
    return float(max(0.0, t[i90] - t[i10]))


class GzStepTester(Node):
    def __init__(self, cmd_topic: str = '/zoe_pd_controller/commands'):
        super().__init__('gz_step_tester')
        self.pub = self.create_publisher(Float64MultiArray, cmd_topic, 10)
        self.create_subscription(JointState, '/joint_states', self._on_js, 50)
        self.create_subscription(Odometry, '/odom', self._on_odom, 20)

        self.latest_q = None
        self.latest_dq = None
        self.latest_h = None
        self.js_history = []  # list of (sim_t, q_arr, dq_arr)
        self.cmd_vec = list(DEFAULT_STAND)
        self.create_timer(0.005, self._publish_cmd)

    def _now_sec(self) -> float:
        return self.get_clock().now().nanoseconds * 1e-9

    def _publish_cmd(self):
        msg = Float64MultiArray()
        msg.data = list(self.cmd_vec)
        self.pub.publish(msg)

    def _on_odom(self, msg: Odometry):
        self.latest_h = float(msg.pose.pose.position.z)

    def _on_js(self, msg: JointState):
        if len(msg.name) < 18:
            return
        pos_map = dict(zip(msg.name, msg.position))
        if not all(j in pos_map for j in EXPECTED_JOINT_ORDER):
            return
        vel_map = dict(zip(msg.name, msg.velocity)) if msg.velocity else {}
        q = np.array([pos_map[j] for j in EXPECTED_JOINT_ORDER], dtype=np.float64)
        dq = np.array([vel_map.get(j, 0.0) for j in EXPECTED_JOINT_ORDER], dtype=np.float64)
        self.latest_q = q
        self.latest_dq = dq
        self.js_history.append((self._now_sec(), q, dq))


def spin_for_sim_duration(node: GzStepTester, dur_sim_s: float, wall_timeout_s: float = 60.0):
    t_wall0 = time.monotonic()
    while rclpy.ok() and node.latest_q is None:
        rclpy.spin_once(node, timeout_sec=0.02)
        if (time.monotonic() - t_wall0) > wall_timeout_s:
            raise RuntimeError('Timed out waiting for /joint_states')

    t_sim0 = node._now_sec()
    while rclpy.ok() and (node._now_sec() - t_sim0) < dur_sim_s:
        rclpy.spin_once(node, timeout_sec=0.005)
        if (time.monotonic() - t_wall0) > wall_timeout_s:
            raise RuntimeError(f'Timed out waiting {dur_sim_s}s sim time')


@contextlib.contextmanager
def run_isolated_gz_session():
    """Launch a fresh headless Gazebo + controller_manager session and cleanly tear it down."""
    launch_cmd = [
        'ros2', 'launch', 'zoe_policy_sim', 'gz_policy.launch.py',
        'gui:=false', 'headless:=true', 'run_policy:=false', 'control_mode:=effort',
    ]
    proc = subprocess.Popen(
        launch_cmd,
        preexec_fn=os.setsid,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    try:
        rclpy.init()
        node = GzStepTester()
        node.set_parameters([rclpy.parameter.Parameter('use_sim_time', rclpy.Parameter.Type.BOOL, True)])
        yield node
    finally:
        try:
            rclpy.shutdown()
        except Exception:
            pass
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGINT)
            proc.wait(timeout=10)
        except Exception:
            try:
                os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
                proc.wait(timeout=5)
            except Exception:
                pass
        time.sleep(0.5)


def measure_rest_chatter(chatter_sec: float):
    with run_isolated_gz_session() as node:
        node.cmd_vec = list(DEFAULT_STAND)
        spin_for_sim_duration(node, 2.0, wall_timeout_s=45.0)

        node.js_history.clear()
        spin_for_sim_duration(node, chatter_sec, wall_timeout_s=60.0)
        dqs = np.array([item[2] for item in node.js_history])
        coxa_rms = float(np.sqrt(np.mean(dqs[:, 0:6] ** 2)))
        thigh_rms = float(np.sqrt(np.mean(dqs[:, 6:12] ** 2)))
        foot_rms = float(np.sqrt(np.mean(dqs[:, 12:18] ** 2)))
        max_abs_dq = float(np.max(np.abs(dqs)))
        h_rest = float(node.latest_h) if node.latest_h is not None else 0.0
    return h_rest, coxa_rms, thigh_rms, foot_rms, max_abs_dq


def measure_single_step(jname: str, amp_deg: float):
    j_idx = EXPECTED_JOINT_ORDER.index(jname)
    with run_isolated_gz_session() as node:
        node.cmd_vec = list(DEFAULT_STAND)
        spin_for_sim_duration(node, 1.5, wall_timeout_s=45.0)
        q_before = float(node.latest_q[j_idx])

        node.js_history.clear()
        t0_step = node._now_sec()
        step_cmd = list(DEFAULT_STAND)
        step_cmd[j_idx] = DEFAULT_STAND[j_idx] + math.radians(amp_deg)
        node.cmd_vec = step_cmd
        spin_for_sim_duration(node, 1.0, wall_timeout_s=45.0)

        hist = [(t - t0_step, q[j_idx]) for t, q, _ in node.js_history if t >= t0_step]
        t_arr = np.array([h[0] for h in hist])
        q_arr = np.array([h[1] for h in hist])
        q_ss = float(np.mean(q_arr[-max(5, len(q_arr) // 5):]))
        gz_sag = math.degrees(step_cmd[j_idx] - q_ss)
        gz_tr = compute_rise_time_10_90(t_arr, q_arr, q_before, q_ss)
    return q_before, gz_tr, gz_sag


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        '--golden',
        default=os.path.abspath(
            os.path.join(os.path.dirname(__file__), '..', 'test', 'golden_step_response.json')
        ),
    )
    parser.add_argument('--chatter-sec', type=float, default=5.0)
    args = parser.parse_args()

    with open(args.golden, 'r', encoding='utf-8') as f:
        golden = json.load(f)

    h_rest, coxa_rms, thigh_rms, foot_rms, max_abs_dq = measure_rest_chatter(args.chatter_sec)
    print(
        f'\n[CHATTER @ REST ({args.chatter_sec:.1f}s)] h={h_rest:.4f} m | '
        f'dq_rms coxa={coxa_rms:.5f}, thigh={thigh_rms:.5f}, foot={foot_rms:.5f} rad/s | '
        f'max|dq|={max_abs_dq:.5f} rad/s',
        flush=True,
    )

    all_ok = True
    print('\n=== GATE S3 STEP RESPONSE COMPARISON (PER-TEST ISOLATED RESET) ===')
    print(
        f'{"Joint":14s} | {"Step":>5s} | {"q0(deg)":>8s} | {"Isaac tr":>8s} | {"Gz tr":>8s} | '
        f'{"tr diff":>8s} | {"Isaac sag":>9s} | {"Gz sag":>9s} | {"sag err":>8s} | {"Status"}'
    )
    print('-' * 110)

    for ref in golden['results']:
        jname = ref['joint']
        amp_deg = float(ref['step_deg'])
        q_before, gz_tr, gz_sag = measure_single_step(jname, amp_deg)

        isaac_tr = float(ref['rise_time_10_90_s'])
        isaac_sag = float(ref['steady_state_sag_deg'])
        tr_rel_err = abs(gz_tr - isaac_tr) / max(isaac_tr, 0.02)
        sag_err = abs(gz_sag - isaac_sag)

        ok = (tr_rel_err <= 0.25) and (sag_err <= 1.0)
        if not ok:
            all_ok = False
        print(
            f'{jname:14s} | {amp_deg:4.1f}° | {math.degrees(q_before):+7.3f}° | {isaac_tr:7.4f}s | '
            f'{gz_tr:7.4f}s | {tr_rel_err*100:6.1f}%  | {isaac_sag:+8.3f}° | {gz_sag:+8.3f}° | '
            f'{sag_err:7.3f}° | {"PASS" if ok else "FAIL"}',
            flush=True,
        )

    chatter_ok = max(coxa_rms, thigh_rms, foot_rms) < 0.02
    print(f'\nChatter check (<0.02 rad/s RMS): {"PASS" if chatter_ok else "FAIL"}')
    print(f'GATE S3: {"PASS" if (all_ok and chatter_ok) else "FAIL"}')
    if not (all_ok and chatter_ok):
        raise SystemExit(1)


if __name__ == '__main__':
    main()
