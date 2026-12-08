#!/usr/bin/env python3
"""
scan_tilt_filter.py — World-Z Floor-Return Filter for 2D LiDAR on a Walking Hexapod.

When the hexapod pitches or rolls (e.g., ~9 deg pitch), a 2D planar LiDAR scan intercepts the
floor plane at `r = h_lidar / tan(tilt)`. Publishing those raw floor hits to `slam_toolbox`
creates phantom obstacle walls directly ahead/behind the robot.

This node subscribes `/scan_raw` and `/odom_gt_3d` (or `/imu` + nominal base height), computes
the world-Z height `z_end` of every scan endpoint, masks beams with `z_end < min_z_m`
(default 0.06 m) to `inf`, and republishes clean scans on `/scan` plus `/scan_tilt_filter/dropped_count`.
"""

import math
from typing import Iterable, Tuple
from nav_msgs.msg import Odometry
import numpy as np
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Imu, LaserScan
from std_msgs.msg import Int32


def quat_xyzw_to_mat(q: Tuple[float, float, float, float]) -> np.ndarray:
    x, y, z, w = [float(v) for v in q]
    n = math.sqrt(x * x + y * y + z * z + w * w)
    if n < 1e-12:
        return np.eye(3, dtype=np.float64)
    x, y, z, w = x / n, y / n, z / n, w / n
    return np.array([
        [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)],
        [2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)],
        [2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)],
    ], dtype=np.float64)


def rpy_to_mat(r: float, p: float, y: float) -> np.ndarray:
    cr, sr = math.cos(r), math.sin(r)
    cp, sp = math.cos(p), math.sin(p)
    cy, sy = math.cos(y), math.sin(y)
    rx = np.array([[1.0, 0.0, 0.0], [0.0, cr, -sr], [0.0, sr, cr]], dtype=np.float64)
    ry = np.array([[cp, 0.0, sp], [0.0, 1.0, 0.0], [-sp, 0.0, cp]], dtype=np.float64)
    rz = np.array([[cy, -sy, 0.0], [sy, cy, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    return rz @ ry @ rx


def filter_tilted_scan_ranges(
    ranges: Iterable[float],
    angle_min: float,
    angle_increment: float,
    range_min: float,
    range_max: float,
    z_lidar_world: float,
    R_wl: np.ndarray,
    min_z_m: float = 0.06,
) -> Tuple[np.ndarray, int]:
    """
    Mask scan returns whose world-frame endpoint height `z_end < min_z_m` to `+inf`.

    Returns `(filtered_ranges_f32, dropped_count)`.
    """
    arr = np.asarray(ranges, dtype=np.float32).copy()
    n = len(arr)
    if n == 0:
        return arr, 0

    angles = angle_min + angle_increment * np.arange(n, dtype=np.float64)
    valid = np.isfinite(arr) & (arr >= range_min) & (arr <= range_max)
    # Row 2 of R_wl gives world Z component of ray direction in lidar XY plane: R_wl[2,0]*cos + R_wl[2,1]*sin
    dir_z = R_wl[2, 0] * np.cos(angles) + R_wl[2, 1] * np.sin(angles)
    z_end = float(z_lidar_world) + arr.astype(np.float64) * dir_z
    drop_mask = valid & (z_end < float(min_z_m))
    dropped = int(np.sum(drop_mask))
    if dropped > 0:
        arr[drop_mask] = np.inf
    return arr, dropped


class ScanTiltFilterNode(Node):
    def __init__(self):
        super().__init__('zoe_scan_tilt_filter')
        self.declare_parameter('input_scan_topic', '/scan_raw')
        self.declare_parameter('output_scan_topic', '/scan')
        self.declare_parameter('odom_topic', '/odom_gt_3d')
        self.declare_parameter('imu_topic', '/imu')
        self.declare_parameter('min_z_m', 0.06)
        self.declare_parameter('nominal_base_height_m', 0.143)
        self.declare_parameter('lidar_x', 0.0)
        self.declare_parameter('lidar_y', 0.0)
        self.declare_parameter('lidar_z', 0.25)
        self.declare_parameter('lidar_roll', 0.0)
        self.declare_parameter('lidar_pitch', 0.0)
        self.declare_parameter('lidar_yaw', 0.0)

        in_scan = str(self.get_parameter('input_scan_topic').value)
        out_scan = str(self.get_parameter('output_scan_topic').value)
        odom_topic = str(self.get_parameter('odom_topic').value)
        imu_topic = str(self.get_parameter('imu_topic').value)
        self.min_z_m = float(self.get_parameter('min_z_m').value)
        self.nominal_base_h = float(self.get_parameter('nominal_base_height_m').value)
        self.lidar_xyz = np.array([
            float(self.get_parameter('lidar_x').value),
            float(self.get_parameter('lidar_y').value),
            float(self.get_parameter('lidar_z').value),
        ], dtype=np.float64)
        self.R_bl = rpy_to_mat(
            float(self.get_parameter('lidar_roll').value),
            float(self.get_parameter('lidar_pitch').value),
            float(self.get_parameter('lidar_yaw').value),
        )

        self._base_z = self.nominal_base_h
        self._R_wb = np.eye(3, dtype=np.float64)
        self._have_odom = False

        self.pub_scan = self.create_publisher(LaserScan, out_scan, 10)
        self.pub_dropped = self.create_publisher(Int32, '/scan_tilt_filter/dropped_count', 10)
        self.create_subscription(Odometry, odom_topic, self._on_odom, 20)
        self.create_subscription(Imu, imu_topic, self._on_imu, 20)
        self.create_subscription(LaserScan, in_scan, self._on_scan, 10)

        self.get_logger().info(
            f'ScanTiltFilter ready: {in_scan} -> {out_scan} (min_z_m={self.min_z_m:.3f}, '
            f'lidar_z={self.lidar_xyz[2]:.3f}m)'
        )

    def _on_odom(self, msg: Odometry) -> None:
        self._base_z = float(msg.pose.pose.position.z)
        q = msg.pose.pose.orientation
        self._R_wb = quat_xyzw_to_mat((q.x, q.y, q.z, q.w))
        self._have_odom = True

    def _on_imu(self, msg: Imu) -> None:
        if self._have_odom:
            return
        q = msg.orientation
        self._R_wb = quat_xyzw_to_mat((q.x, q.y, q.z, q.w))

    def _on_scan(self, msg: LaserScan) -> None:
        z_lidar = self._base_z + float((self._R_wb @ self.lidar_xyz)[2])
        R_wl = self._R_wb @ self.R_bl
        filtered, dropped = filter_tilted_scan_ranges(
            msg.ranges,
            msg.angle_min,
            msg.angle_increment,
            msg.range_min,
            msg.range_max,
            z_lidar_world=z_lidar,
            R_wl=R_wl,
            min_z_m=self.min_z_m,
        )

        out = LaserScan()
        out.header = msg.header
        out.angle_min = msg.angle_min
        out.angle_max = msg.angle_max
        out.angle_increment = msg.angle_increment
        out.time_increment = msg.time_increment
        out.scan_time = msg.scan_time
        out.range_min = msg.range_min
        out.range_max = msg.range_max
        out.ranges = [float(v) for v in filtered]
        out.intensities = list(msg.intensities)
        self.pub_scan.publish(out)

        dmsg = Int32()
        dmsg.data = dropped
        self.pub_dropped.publish(dmsg)


def main(args=None):
    rclpy.init(args=args)
    node = ScanTiltFilterNode()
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

