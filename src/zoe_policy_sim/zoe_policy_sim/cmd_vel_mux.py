#!/usr/bin/env python3
"""
cmd_vel_mux.py — Priority Twist Multiplexer with 0.5 s Watchdog Timeout (`zoe_cmd_vel_mux`).

Arbitrates `/cmd_vel_teleop` (priority 100, timeout 0.5 s) over `/cmd_vel_nav_smoothed`
(priority 50, timeout 0.5 s) and publishes the winning velocity command to `/cmd_vel`
plus the active source (`teleop`, `nav2`, `none`) on `/cmd_vel_mux/active_source`.
"""

from typing import Optional, Tuple
from geometry_msgs.msg import Twist
import rclpy
from rclpy.node import Node
from std_msgs.msg import String


class TwistMuxCore:
    """Pure-Python priority mux state machine (unit-testable without ROS)."""

    def __init__(self, timeout_sec: float = 0.5):
        self.timeout_sec = float(timeout_sec)
        self._teleop_cmd: Tuple[float, float, float] = (0.0, 0.0, 0.0)
        self._teleop_t: Optional[float] = None
        self._nav_cmd: Tuple[float, float, float] = (0.0, 0.0, 0.0)
        self._nav_t: Optional[float] = None

    def set_teleop(self, vx: float, vy: float, wz: float, now_sec: float) -> None:
        self._teleop_cmd = (float(vx), float(vy), float(wz))
        self._teleop_t = float(now_sec)

    def set_nav(self, vx: float, vy: float, wz: float, now_sec: float) -> None:
        self._nav_cmd = (float(vx), float(vy), float(wz))
        self._nav_t = float(now_sec)

    def reset(self) -> None:
        self._teleop_cmd = (0.0, 0.0, 0.0)
        self._teleop_t = None
        self._nav_cmd = (0.0, 0.0, 0.0)
        self._nav_t = None

    def select(self, now_sec: float) -> Tuple[str, Tuple[float, float, float]]:
        now = float(now_sec)
        if self._teleop_t is not None and (now - self._teleop_t) <= self.timeout_sec:
            return 'teleop', self._teleop_cmd
        if self._nav_t is not None and (now - self._nav_t) <= self.timeout_sec:
            return 'nav2', self._nav_cmd
        return 'none', (0.0, 0.0, 0.0)


class CmdVelMuxNode(Node):
    def __init__(self):
        super().__init__('zoe_cmd_vel_mux')
        self.declare_parameter('teleop_topic', '/cmd_vel_teleop')
        self.declare_parameter('nav_topic', '/cmd_vel_nav_smoothed')
        self.declare_parameter('out_topic', '/cmd_vel')
        self.declare_parameter('timeout_sec', 0.5)
        self.declare_parameter('publish_hz', 20.0)

        teleop_topic = str(self.get_parameter('teleop_topic').value)
        nav_topic = str(self.get_parameter('nav_topic').value)
        out_topic = str(self.get_parameter('out_topic').value)
        timeout_sec = float(self.get_parameter('timeout_sec').value)
        publish_hz = max(1.0, float(self.get_parameter('publish_hz').value))

        self.core = TwistMuxCore(timeout_sec=timeout_sec)
        self.pub_cmd = self.create_publisher(Twist, out_topic, 10)
        self.pub_src = self.create_publisher(String, '/cmd_vel_mux/active_source', 10)

        self.create_subscription(Twist, teleop_topic, self._on_teleop, 10)
        self.create_subscription(Twist, nav_topic, self._on_nav, 10)
        self.create_timer(1.0 / publish_hz, self._on_timer)

        self._prev_source = ''
        self.get_logger().info(
            f'CmdVelMux ready: teleop={teleop_topic} (p=100) > nav={nav_topic} (p=50) -> {out_topic} '
            f'(timeout={timeout_sec}s, {publish_hz:.0f} Hz)'
        )

    def _now_sec(self) -> float:
        return self.get_clock().now().nanoseconds * 1e-9

    def _on_teleop(self, msg: Twist) -> None:
        self.core.set_teleop(msg.linear.x, msg.linear.y, msg.angular.z, self._now_sec())
        self._publish()

    def _on_nav(self, msg: Twist) -> None:
        self.core.set_nav(msg.linear.x, msg.linear.y, msg.angular.z, self._now_sec())
        self._publish()

    def _on_timer(self) -> None:
        self._publish()

    def _publish(self) -> None:
        now = self._now_sec()
        if now <= 0.0:
            return
        source, (vx, vy, wz) = self.core.select(now)
        if source != self._prev_source:
            self.get_logger().info(f'cmd_vel_mux active source -> {source}')
            self._prev_source = source
        out = Twist()
        out.linear.x = vx
        out.linear.y = vy
        out.angular.z = wz
        self.pub_cmd.publish(out)

        smsg = String()
        smsg.data = source
        self.pub_src.publish(smsg)


def main(args=None):
    rclpy.init(args=args)
    node = CmdVelMuxNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()

