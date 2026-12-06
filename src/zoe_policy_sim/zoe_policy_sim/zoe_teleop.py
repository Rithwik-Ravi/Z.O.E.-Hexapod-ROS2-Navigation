#!/usr/bin/env python3
"""
zoe_teleop.py — Keyboard teleop for Z.O.E. 50 Hz RL policy in Gazebo.

Matches the user's `rover/teleop.py` key layout (`w/s/a/d/q/e` + arrow keys +
Space/X stop) while continuously publishing `/cmd_vel` at 20 Hz so the policy
node's 0.5 s command timeout stays refreshed while moving and stops safely on
`Space`, `x`, or exit.
"""

import select
import sys
import termios
import tty
from geometry_msgs.msg import Twist
import numpy as np
import rclpy
from rclpy.node import Node

from .command_handler import TRAIN_VX_RANGE, TRAIN_VY_RANGE, TRAIN_WZ_RANGE


BANNER = """
=====================================================
   Z.O.E. HEXAPOD RL POLICY TELEOP (20 Hz -> /cmd_vel)
=====================================================
   w / Up arrow    : Forward   (+vx)
   s / Down arrow  : Backward  (-vx)
   a / Left arrow  : Turn Left (+wz)
   d / Right arrow : Turn Right(-wz)
   q               : Strafe L  (+vy)
   e               : Strafe R  (-vy)

   + / -           : Scale speed by +/- 10%
   space / x       : Zero stop (0, 0, 0)
   Esc / k / Ctrl-C: Stop & Quit
-----------------------------------------------------
"""

# (vx_unit, vy_unit, wz_unit) matched to rover/teleop.py layout
MOVE_BINDINGS = {
    'w': (1.0, 0.0, 0.0),
    's': (-1.0, 0.0, 0.0),
    'a': (0.0, 0.0, 1.0),
    'd': (0.0, 0.0, -1.0),
    'q': (0.0, 1.0, 0.0),
    'e': (0.0, -1.0, 0.0),
    'UP': (1.0, 0.0, 0.0),
    'DOWN': (-1.0, 0.0, 0.0),
    'LEFT': (0.0, 0.0, 1.0),
    'RIGHT': (0.0, 0.0, -1.0),
}


def read_key_nonblocking(settings, timeout: float = 0.05) -> str:
    """Read a keypress or arrow escape sequence without blocking indefinitely."""
    tty.setraw(sys.stdin.fileno())
    try:
        rlist, _, _ = select.select([sys.stdin], [], [], timeout)
        if not rlist:
            return ''
        key = sys.stdin.read(1)
        if key == '\x1b':
            r2, _, _ = select.select([sys.stdin], [], [], 0.03)
            if not r2:
                return 'ESC'
            seq = sys.stdin.read(2)
            arrow_map = {'[A': 'UP', '[B': 'DOWN', '[C': 'RIGHT', '[D': 'LEFT'}
            return arrow_map.get(seq, 'ESC')
        return key.lower() if len(key) == 1 and key.isalpha() else key
    finally:
        termios.tcsetattr(sys.stdin, termios.TCSADRAIN, settings)


class ZoeTeleopNode(Node):
    def __init__(self):
        super().__init__('zoe_teleop')
        self.declare_parameter('fwd_speed', 0.15)
        self.declare_parameter('bwd_speed', 0.12)
        self.declare_parameter('strafe_speed', 0.12)
        self.declare_parameter('turn_speed', 0.40)
        self.declare_parameter('cmd_vel_topic', '/cmd_vel')

        self.fwd_speed = float(self.get_parameter('fwd_speed').value)
        self.bwd_speed = float(self.get_parameter('bwd_speed').value)
        self.strafe_speed = float(self.get_parameter('strafe_speed').value)
        self.turn_speed = float(self.get_parameter('turn_speed').value)
        self.scale = 1.0

        topic = str(self.get_parameter('cmd_vel_topic').value)
        self.pub = self.create_publisher(Twist, topic, 10)

    def clamp_twist(self, vx: float, vy: float, wz: float) -> tuple:
        return (
            float(np.clip(vx, TRAIN_VX_RANGE[0], TRAIN_VX_RANGE[1])),
            float(np.clip(vy, TRAIN_VY_RANGE[0], TRAIN_VY_RANGE[1])),
            float(np.clip(wz, TRAIN_WZ_RANGE[0], TRAIN_WZ_RANGE[1])),
        )

    def publish_twist(self, vx: float, vy: float, wz: float) -> None:
        vx_c, vy_c, wz_c = self.clamp_twist(vx, vy, wz)
        msg = Twist()
        msg.linear.x = vx_c
        msg.linear.y = vy_c
        msg.angular.z = wz_c
        self.pub.publish(msg)


def main(args=None):
    rclpy.init(args=args)
    node = ZoeTeleopNode()

    if not sys.stdin.isatty():
        node.get_logger().warn('zoe_teleop requires an interactive terminal (stdin is not a tty).')
        node.destroy_node()
        rclpy.shutdown()
        return

    orig_settings = termios.tcgetattr(sys.stdin)
    print(BANNER)
    print(
        f'Defaults: fwd=+{node.fwd_speed:.2f} bwd=-{node.bwd_speed:.2f} m/s | '
        f'strafe=+-{node.strafe_speed:.2f} m/s | turn=+-{node.turn_speed:.2f} rad/s\n'
    )

    vx = vy = wz = 0.0
    try:
        while rclpy.ok():
            key = read_key_nonblocking(orig_settings, timeout=0.05)

            if key in MOVE_BINDINGS:
                dx, dy, dz = MOVE_BINDINGS[key]
                lin_x = node.fwd_speed if dx >= 0 else node.bwd_speed
                vx, vy, wz = node.clamp_twist(
                    dx * lin_x * node.scale,
                    dy * node.strafe_speed * node.scale,
                    dz * node.turn_speed * node.scale,
                )
                print(f'\rCmd: vx={vx:+.3f} m/s, vy={vy:+.3f} m/s, wz={wz:+.3f} rad/s   ', end='', flush=True)
            elif key in ('+', '='):
                node.scale = min(2.0, node.scale * 1.1)
                print(f'\rSpeed scale: {node.scale:.2f}x                                ', end='', flush=True)
            elif key in ('-', '_'):
                node.scale = max(0.2, node.scale * 0.9)
                print(f'\rSpeed scale: {node.scale:.2f}x                                ', end='', flush=True)
            elif key in (' ', 'x'):
                vx = vy = wz = 0.0
                print('\rSTOPPED (0.000, 0.000, 0.000)                           ', end='', flush=True)
            elif key in ('\x03', 'ESC', 'k'):
                print('\nExiting zoe_teleop...')
                break

            node.publish_twist(vx, vy, wz)
            rclpy.spin_once(node, timeout_sec=0.0)
    finally:
        try:
            node.publish_twist(0.0, 0.0, 0.0)
        except Exception:
            pass
        termios.tcsetattr(sys.stdin, termios.TCSADRAIN, orig_settings)
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()

