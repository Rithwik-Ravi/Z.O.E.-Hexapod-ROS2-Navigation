#!/usr/bin/env python3
"""
sim_odom_tf.py — SIM-ONLY Ground-Truth Odometry & TF Publisher (`zoe_sim_odom_tf`).

Reads Ignition Gazebo's 3D ground-truth `/odom_gt_3d` (`OdometryPublisher` on `base_link`)
and publishes:
  - `/odom` (`nav_msgs/Odometry`, `odom -> base_footprint` planar)
  - TF `odom -> base_footprint` (planar `x, y, z=0, yaw`)
  - TF `base_footprint -> base_link` (live 3D `z, roll, pitch`, or fixed level height
    when `publish_3d_attitude_tf:=false` for tilted-scan costmap comparisons)

Clearly labelled SIM-ONLY: not valid on real hardware where wheel/leg encoders are absent.
"""

import math
from typing import Tuple
from geometry_msgs.msg import TransformStamped
from nav_msgs.msg import Odometry
import rclpy
from rclpy.node import Node
from tf2_ros import TransformBroadcaster


def quat_xyzw_to_rpy(x: float, y: float, z: float, w: float) -> Tuple[float, float, float]:
    """Convert quaternion (x, y, z, w) to intrinsic ZYX (roll, pitch, yaw) radians."""
    sinr_cosp = 2.0 * (w * x + y * z)
    cosr_cosp = 1.0 - 2.0 * (x * x + y * y)
    roll = math.atan2(sinr_cosp, cosr_cosp)

    sinp = 2.0 * (w * y - z * x)
    sinp = max(-1.0, min(1.0, sinp))
    pitch = math.asin(sinp)

    siny_cosp = 2.0 * (w * z + x * y)
    cosy_cosp = 1.0 - 2.0 * (y * y + z * z)
    yaw = math.atan2(siny_cosp, cosy_cosp)
    return roll, pitch, yaw


def rpy_to_quat_xyzw(roll: float, pitch: float, yaw: float) -> Tuple[float, float, float, float]:
    """Convert ZYX Euler angles (roll, pitch, yaw) to quaternion (x, y, z, w)."""
    cr, sr = math.cos(0.5 * roll), math.sin(0.5 * roll)
    cp, sp = math.cos(0.5 * pitch), math.sin(0.5 * pitch)
    cy, sy = math.cos(0.5 * yaw), math.sin(0.5 * yaw)
    w = cr * cp * cy + sr * sp * sy
    x = sr * cp * cy - cr * sp * sy
    y = cr * sp * cy + sr * cp * sy
    z = cr * cp * sy - sr * sp * cy
    return x, y, z, w


def split_3d_pose_to_footprint_and_base(
    pos_xyz: Tuple[float, float, float],
    quat_xyzw: Tuple[float, float, float, float],
    publish_3d_attitude_tf: bool = True,
    flat_base_height_m: float = 0.143,
) -> Tuple[
    Tuple[float, float, float], Tuple[float, float, float, float],
    Tuple[float, float, float], Tuple[float, float, float, float],
]:
    """
    Decompose 3D world pose `(x, y, z, quat)` of `base_link` into:
      - `odom -> base_footprint`: `(x, y, 0.0)`, `quat(0, 0, yaw)`
      - `base_footprint -> base_link`: `(0, 0, z)`, `quat(roll, pitch, 0)` (if `publish_3d_attitude_tf`)
        else `(0, 0, flat_base_height_m)`, `identity quat`
    """
    px, py, pz = [float(v) for v in pos_xyz]
    roll, pitch, yaw = quat_xyzw_to_rpy(*quat_xyzw)
    q_foot = rpy_to_quat_xyzw(0.0, 0.0, yaw)
    if publish_3d_attitude_tf:
        base_xyz = (0.0, 0.0, pz)
        q_base = rpy_to_quat_xyzw(roll, pitch, 0.0)
    else:
        base_xyz = (0.0, 0.0, float(flat_base_height_m))
        q_base = (0.0, 0.0, 0.0, 1.0)
    return (px, py, 0.0), q_foot, base_xyz, q_base


class SimOdomTfNode(Node):
    def __init__(self):
        super().__init__('zoe_sim_odom_tf')
        self.declare_parameter('input_odom_topic', '/odom_gt_3d')
        self.declare_parameter('output_odom_topic', '/odom')
        self.declare_parameter('odom_frame', 'odom')
        self.declare_parameter('footprint_frame', 'base_footprint')
        self.declare_parameter('base_frame', 'base_link')
        self.declare_parameter('publish_3d_attitude_tf', True)
        self.declare_parameter('flat_base_height_m', 0.143)

        in_topic = str(self.get_parameter('input_odom_topic').value)
        out_topic = str(self.get_parameter('output_odom_topic').value)
        self.odom_frame = str(self.get_parameter('odom_frame').value)
        self.footprint_frame = str(self.get_parameter('footprint_frame').value)
        self.base_frame = str(self.get_parameter('base_frame').value)
        self.publish_3d_attitude_tf = bool(self.get_parameter('publish_3d_attitude_tf').value)
        self.flat_base_height_m = float(self.get_parameter('flat_base_height_m').value)

        self.odom_pub = self.create_publisher(Odometry, out_topic, 20)
        self.tf_broadcaster = TransformBroadcaster(self)
        self.create_subscription(Odometry, in_topic, self._on_odom, 50)

        self.get_logger().info(
            f'[SIM-ONLY GROUND TRUTH ODOMETRY] {in_topic} -> {out_topic} '
            f'({self.odom_frame}->{self.footprint_frame}->{self.base_frame}, '
            f'3d_attitude_tf={self.publish_3d_attitude_tf})'
        )

    def _on_odom(self, msg: Odometry) -> None:
        p = msg.pose.pose.position
        q = msg.pose.pose.orientation
        foot_xyz, q_foot, base_xyz, q_base = split_3d_pose_to_footprint_and_base(
            (p.x, p.y, p.z),
            (q.x, q.y, q.z, q.w),
            publish_3d_attitude_tf=self.publish_3d_attitude_tf,
            flat_base_height_m=self.flat_base_height_m,
        )

        tf1 = TransformStamped()
        tf1.header.stamp = msg.header.stamp
        tf1.header.frame_id = self.odom_frame
        tf1.child_frame_id = self.footprint_frame
        tf1.transform.translation.x = foot_xyz[0]
        tf1.transform.translation.y = foot_xyz[1]
        tf1.transform.translation.z = foot_xyz[2]
        tf1.transform.rotation.x = q_foot[0]
        tf1.transform.rotation.y = q_foot[1]
        tf1.transform.rotation.z = q_foot[2]
        tf1.transform.rotation.w = q_foot[3]

        tf2 = TransformStamped()
        tf2.header.stamp = msg.header.stamp
        tf2.header.frame_id = self.footprint_frame
        tf2.child_frame_id = self.base_frame
        tf2.transform.translation.x = base_xyz[0]
        tf2.transform.translation.y = base_xyz[1]
        tf2.transform.translation.z = base_xyz[2]
        tf2.transform.rotation.x = q_base[0]
        tf2.transform.rotation.y = q_base[1]
        tf2.transform.rotation.z = q_base[2]
        tf2.transform.rotation.w = q_base[3]

        self.tf_broadcaster.sendTransform([tf1, tf2])

        out = Odometry()
        out.header.stamp = msg.header.stamp
        out.header.frame_id = self.odom_frame
        out.child_frame_id = self.footprint_frame
        out.pose.pose.position.x = foot_xyz[0]
        out.pose.pose.position.y = foot_xyz[1]
        out.pose.pose.position.z = 0.0
        out.pose.pose.orientation.x = q_foot[0]
        out.pose.pose.orientation.y = q_foot[1]
        out.pose.pose.orientation.z = q_foot[2]
        out.pose.pose.orientation.w = q_foot[3]
        out.twist = msg.twist
        self.odom_pub.publish(out)


def main(args=None):
    rclpy.init(args=args)
    node = SimOdomTfNode()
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

