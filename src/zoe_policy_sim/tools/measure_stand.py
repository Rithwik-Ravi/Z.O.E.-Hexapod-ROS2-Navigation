#!/usr/bin/env python3
"""
measure_stand.py — Measure 30 s headless Gazebo stand stability (Gate S2).

Launches `gz_policy.launch.py` headless, holds the default pose (coxa=0, thigh=0,
foot=-pi/2) for 30 s sim time, and logs base height, roll/pitch tilt, joint sag,
and resting joint velocity RMS.
"""

import argparse
import math
import os
import signal
import subprocess
import time
import numpy as np
import rclpy
from nav_msgs.msg import Odometry
from rclpy.node import Node
from sensor_msgs.msg import Imu, JointState
from std_msgs.msg import Float64MultiArray

from zoe_policy_sim.contract import EXPECTED_JOINT_ORDER


DEFAULT_STAND = [0.0] * 12 + [-math.pi / 2.0] * 6


def quat_to_tilt_deg(qx: float, qy: float, qz: float, qw: float) -> float:
    norm = math.sqrt(qx * qx + qy * qy + qz * qz + qw * qw)
    if norm < 1e-6:
        return 0.0
    x, y, z, w = qx / norm, qy / norm, qz / norm, qw / norm
    # Body +Z in world: [2(xz+wy), 2(yz-wx), 1-2(x^2+y^2)]
    bz = max(-1.0, min(1.0, 1.0 - 2.0 * (x * x + y * y)))
    return math.degrees(math.acos(bz))


class StandMonitor(Node):
    def __init__(self, cmd_topic: str, duration_sec: float):
        super().__init__('stand_monitor')
        self.duration_sec = duration_sec
        self.pub = self.create_publisher(Float64MultiArray, cmd_topic, 10)
        self.create_subscription(Odometry, '/odom', self._on_odom, 10)
        self.create_subscription(Imu, '/imu', self._on_imu, 10)
        self.create_subscription(JointState, '/joint_states', self._on_js, 10)
        self.create_timer(0.02, self._tick)

        self.start_sim_t = None
        self.last_sim_t = 0.0
        self.js_ready = False
        self.heights = []
        self.tilts_odom = []
        self.tilts_imu = []
        self.joint_sag = []
        self.joint_vel_rms = []
        self.joint_efforts = []
        self.done = False

    def _now_sec(self) -> float:
        return self.get_clock().now().nanoseconds * 1e-9

    def _tick(self):
        msg = Float64MultiArray()
        msg.data = list(DEFAULT_STAND)
        self.pub.publish(msg)

        now = self._now_sec()
        if now <= 0.0:
            return
        if self.start_sim_t is None and self.js_ready:
            self.start_sim_t = now
            self.get_logger().info(f'Controllers active; starting {self.duration_sec}s stand measurement')
        if self.start_sim_t is not None:
            self.last_sim_t = now - self.start_sim_t
            if self.last_sim_t >= self.duration_sec:
                self.done = True

    def _on_odom(self, msg: Odometry):
        if self.start_sim_t is None:
            return
        self.heights.append(float(msg.pose.pose.position.z))
        q = msg.pose.pose.orientation
        self.tilts_odom.append(quat_to_tilt_deg(q.x, q.y, q.z, q.w))

    def _on_imu(self, msg: Imu):
        if self.start_sim_t is None:
            return
        q = msg.orientation
        self.tilts_imu.append(quat_to_tilt_deg(q.x, q.y, q.z, q.w))

    def _on_js(self, msg: JointState):
        if len(msg.name) < 18:
            return
        pos_map = dict(zip(msg.name, msg.position))
        if not all(j in pos_map for j in EXPECTED_JOINT_ORDER):
            return
        self.js_ready = True
        if self.start_sim_t is None:
            return
        vel_map = dict(zip(msg.name, msg.velocity)) if msg.velocity else {}
        eff_map = dict(zip(msg.name, msg.effort)) if msg.effort else {}
        q = np.array([pos_map[j] for j in EXPECTED_JOINT_ORDER])
        dq = np.array([vel_map.get(j, 0.0) for j in EXPECTED_JOINT_ORDER])
        tau = np.array([eff_map.get(j, 0.0) for j in EXPECTED_JOINT_ORDER])
        sag_deg = np.degrees(q - np.array(DEFAULT_STAND))
        self.joint_sag.append(sag_deg)
        self.joint_vel_rms.append(float(np.sqrt(np.mean(dq ** 2))))
        self.joint_efforts.append(tau)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--control-mode', choices=['position', 'effort'], default='position')
    parser.add_argument('--duration', type=float, default=30.0)
    args = parser.parse_args()

    cmd_topic = (
        '/zoe_pd_controller/commands' if args.control_mode == 'effort'
        else '/zoe_position_controller/commands'
    )

    launch_cmd = [
        'ros2', 'launch', 'zoe_policy_sim', 'gz_policy.launch.py',
        'gui:=false', 'headless:=true', 'run_policy:=false',
        f'control_mode:={args.control_mode}',
    ]
    proc = subprocess.Popen(launch_cmd, preexec_fn=os.setsid)

    try:
        rclpy.init()
        node = StandMonitor(cmd_topic=cmd_topic, duration_sec=args.duration)
        node.set_parameters([rclpy.parameter.Parameter('use_sim_time', rclpy.Parameter.Type.BOOL, True)])

        t0_wall = time.monotonic()
        while rclpy.ok() and not node.done and (time.monotonic() - t0_wall) < (args.duration * 3.0 + 40.0):
            rclpy.spin_once(node, timeout_sec=0.05)

        if not node.done:
            raise RuntimeError(
                f'Stand measurement timed out after {time.monotonic() - t0_wall:.1f}s wall '
                f'(sim elapsed={node.last_sim_t:.2f}s)'
            )

        h = np.array(node.heights)
        tilt = np.array(node.tilts_odom)
        sag = np.array(node.joint_sag)
        v_rms = np.array(node.joint_vel_rms)
        eff = np.array(node.joint_efforts)

        # Use settled window (last 80% of 30s) for steady-state stats, full window for max tilt
        n_settle = max(1, int(0.2 * len(h)))
        h_settled = h[n_settle:]
        sag_settled = sag[n_settle:]
        v_settled = v_rms[n_settle:]
        eff_settled = eff[n_settle:]

        mean_h = float(np.mean(h_settled))
        min_h = float(np.min(h_settled))
        max_tilt = float(np.max(tilt))
        mean_tilt = float(np.mean(tilt[n_settle:]))
        max_abs_sag_deg = float(np.max(np.abs(np.mean(sag_settled, axis=0))))
        mean_vel_rms = float(np.mean(v_settled))
        max_vel_rms = float(np.max(v_settled))
        mean_abs_tau = np.mean(np.abs(eff_settled), axis=0)

        print(f'\n=== GATE S2 STAND REPORT ({args.control_mode}, {args.duration:.1f}s sim) ===')
        print(f'Samples: odom={len(h)}, js={len(sag)}, imu={len(node.tilts_imu)}')
        print(f'Settled height: mean={mean_h:.4f} m, min={min_h:.4f} m (Isaac target=0.1420 +- 0.0100 m)')
        print(f'Tilt: mean={mean_tilt:.3f} deg, max={max_tilt:.3f} deg (limit < 5.0 deg)')
        print(f'Max joint sag (settled mean): {max_abs_sag_deg:.3f} deg')
        print(f'Thigh sag deg (legs 6,1,5,4,3,2): {np.round(np.mean(sag_settled[:, 6:12], axis=0), 3)}')
        print(f'Foot  sag deg (legs 6,1,5,4,3,2): {np.round(np.mean(sag_settled[:, 12:18], axis=0), 3)}')
        print(f'Joint vel RMS (settled): mean={mean_vel_rms:.5f} rad/s, max={max_vel_rms:.5f} rad/s')
        print(f'Mean |effort| thigh/foot (Nm): {np.round(mean_abs_tau[6:18], 3)}')

        height_ok = abs(mean_h - 0.142) <= 0.010
        tilt_ok = max_tilt < 5.0
        print(f'GATE S2: {"PASS" if (height_ok and tilt_ok) else "FAIL"}')
        if not (height_ok and tilt_ok):
            raise SystemExit(1)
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
            except Exception:
                pass


if __name__ == '__main__':
    main()

