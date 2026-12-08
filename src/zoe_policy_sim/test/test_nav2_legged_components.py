"""Unit tests for M7 legged Nav2 components: xacro sensors, odom/TF split, mux, tilt filter, overlay YAML."""

import ast
import math
import os
import sys
import xml.etree.ElementTree as ET
import numpy as np
import xacro
import yaml

PKG_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
TOOLS_DIR = os.path.join(PKG_ROOT, 'tools')
if PKG_ROOT not in sys.path:
    sys.path.insert(0, PKG_ROOT)
if TOOLS_DIR not in sys.path:
    sys.path.insert(0, TOOLS_DIR)

from nav2_eval import (
    FOOTPRINT_RADIUS_M,
    _compute_jitter_stats,
    min_obstacle_clearance_m,
    sample_nav20_pairs,
    sample_obstacle10_pairs,
    wilson_95_ci,
)
from zoe_policy_sim.cmd_vel_mux import TwistMuxCore
from zoe_policy_sim.scan_tilt_filter import filter_tilted_scan_ranges, rpy_to_mat
from zoe_policy_sim.sim_odom_tf import quat_xyzw_to_rpy, rpy_to_quat_xyzw, split_3d_pose_to_footprint_and_base


def test_cmd_vel_mux_priority_and_half_sec_timeout():
    mux = TwistMuxCore(timeout_sec=0.5)
    src, cmd = mux.select(1.0)
    assert src == 'none' and cmd == (0.0, 0.0, 0.0)

    # Nav2 active
    mux.set_nav(0.20, 0.05, 0.10, now_sec=2.0)
    assert mux.select(2.2) == ('nav2', (0.20, 0.05, 0.10))

    # Teleop overrides nav2 even with zero stop command
    mux.set_teleop(0.0, 0.0, 0.0, now_sec=2.3)
    assert mux.select(2.4) == ('teleop', (0.0, 0.0, 0.0))

    # After >0.5s teleop silence, falls back to active nav2 while nav2 is fresh
    mux.set_nav(0.18, -0.04, 0.0, now_sec=2.6)
    assert mux.select(2.9) == ('nav2', (0.18, -0.04, 0.0))

    # After >0.5s all silence, outputs zero
    assert mux.select(3.2) == ('none', (0.0, 0.0, 0.0))


def test_sim_odom_tf_planar_and_3d_attitude_split():
    q = rpy_to_quat_xyzw(math.radians(3.0), math.radians(9.0), math.radians(45.0))
    foot_xyz, q_foot, base_xyz, q_base = split_3d_pose_to_footprint_and_base(
        (1.2, -0.5, 0.141), q, publish_3d_attitude_tf=True
    )
    assert foot_xyz == (1.2, -0.5, 0.0)
    r_f, p_f, y_f = quat_xyzw_to_rpy(*q_foot)
    assert abs(r_f) < 1e-6 and abs(p_f) < 1e-6 and abs(y_f - math.radians(45.0)) < 1e-5
    assert abs(base_xyz[2] - 0.141) < 1e-9
    r_b, p_b, y_b = quat_xyzw_to_rpy(*q_base)
    assert abs(r_b - math.radians(3.0)) < 1e-5
    assert abs(p_b - math.radians(9.0)) < 1e-5
    assert abs(y_b) < 1e-6

    # Flat TF mode removes roll/pitch and holds nominal z
    _, _, base_flat_xyz, q_flat = split_3d_pose_to_footprint_and_base(
        (1.2, -0.5, 0.141), q, publish_3d_attitude_tf=False, flat_base_height_m=0.143
    )
    assert base_flat_xyz == (0.0, 0.0, 0.143)
    assert q_flat == (0.0, 0.0, 0.0, 1.0)


def test_scan_tilt_filter_removes_9deg_floor_hits_and_keeps_walls():
    # Robot pitched +9 deg nose-down -> +X ray points downward by 9 deg
    pitch = math.radians(9.0)
    R_wl = rpy_to_mat(0.0, pitch, 0.0)

    for h_lidar in (0.143 + 0.250, 0.143 + 0.144):
        r_floor = h_lidar / math.tan(pitch)
        # Beam 0 (front, theta=0) hits floor at r_floor; Beam 1 (left, theta=pi/2) hits wall at 1.8m;
        # Beam 2 (back, theta=pi) hits wall at 2.0m (points upward).
        angles = np.array([0.0, math.pi / 2.0, math.pi])
        ranges = np.array([r_floor, 1.8, 2.0], dtype=np.float32)
        out, dropped = filter_tilted_scan_ranges(
            ranges,
            angle_min=0.0,
            angle_increment=math.pi / 2.0,
            range_min=0.15,
            range_max=12.0,
            z_lidar_world=h_lidar,
            R_wl=R_wl,
            min_z_m=0.06,
        )
        assert dropped == 1
        assert math.isinf(out[0])
        assert abs(out[1] - 1.8) < 1e-5 and abs(out[2] - 2.0) < 1e-5


def test_hexa_rl_nav_xacro_sensors_and_mass():
    xacro_path = os.path.join(PKG_ROOT, 'urdf', 'hexa_rl_nav.urdf.xacro')
    xml_default = xacro.process_file(xacro_path).toxml()
    root = ET.fromstring(xml_default)

    links = root.findall('link')
    joints = root.findall('joint')
    assert len(links) == 22
    assert len(joints) == 21
    mass = sum(float(l.find('inertial/mass').attrib['value']) for l in links if l.find('inertial/mass') is not None)
    assert abs(mass - 5.0) < 0.01

    lidar_orig = root.find("joint[@name='lidar_joint']/origin").attrib['xyz']
    cam_orig = root.find("joint[@name='camera_joint']/origin").attrib['xyz']
    assert lidar_orig == '0.0 0.0 0.25'
    assert cam_orig == '0.110 0.0 0.130'

    # Check RPLidar A1M8 & RealSense D435 specs
    lidar_s = root.find("gazebo[@reference='lidar']/sensor")
    assert float(lidar_s.find('update_rate').text) == 8.0
    assert int(lidar_s.find('lidar/scan/horizontal/samples').text) == 360
    assert abs(float(lidar_s.find('lidar/range/min').text) - 0.15) < 1e-6
    assert abs(float(lidar_s.find('lidar/range/max').text) - 12.0) < 1e-6

    cam_s = root.find("gazebo[@reference='camera_link']/sensor")
    assert float(cam_s.find('update_rate').text) == 15.0
    assert int(cam_s.find('camera/image/width').text) == 640
    assert int(cam_s.find('camera/image/height').text) == 480
    assert abs(float(cam_s.find('camera/horizontal_fov').text) - 1.2112585) < 1e-4

    # Check override args
    xml_custom = xacro.process_file(xacro_path, mappings={'lidar_z': '0.144', 'scan_topic': '/scan_raw'}).toxml()
    r2 = ET.fromstring(xml_custom)
    assert r2.find("joint[@name='lidar_joint']/origin").attrib['xyz'] == '0.0 0.0 0.144'
    assert r2.find("gazebo[@reference='lidar']/sensor/topic").text == '/scan_raw'


def test_nav2_legged_overlay_yaml_contract():
    cfg_path = os.path.join(PKG_ROOT, 'config', 'nav2_legged_overlay.yaml')
    with open(cfg_path, 'r', encoding='utf-8') as f:
        cfg = yaml.safe_load(f)

    fp = cfg['controller_server']['ros__parameters']['FollowPath']
    assert fp['max_vel_x'] <= 0.25
    assert fp['min_vel_x'] >= -0.12
    assert fp['max_vel_y'] <= 0.12 and fp['min_vel_y'] >= -0.12
    assert fp['max_vel_theta'] <= 0.40
    assert fp['vy_samples'] >= 5

    gc = cfg['controller_server']['ros__parameters']['general_goal_checker']
    assert abs(gc['xy_goal_tolerance'] - 0.15) < 1e-9
    assert abs(gc['yaw_goal_tolerance'] - 0.30) < 1e-9

    vs = cfg['velocity_smoother']['ros__parameters']
    assert vs['max_velocity'] == [0.25, 0.12, 0.4] or vs['max_velocity'] == [0.25, 0.12, 0.40]
    assert vs['min_velocity'] == [-0.12, -0.12, -0.4] or vs['min_velocity'] == [-0.12, -0.12, -0.40]

    poly = ast.literal_eval(cfg['local_costmap']['local_costmap']['ros__parameters']['footprint'])
    assert len(poly) == 6
    radii = [math.hypot(x, y) for x, y in poly]
    # All footprint vertices cover neutral standing foot span (0.2157 m) + swing margin
    assert all(0.27 <= r <= 0.28 for r in radii)


def test_nav2_eval_sampling_clearance_wilson_and_jitter():
    # Origin is clear; wall inner face is at x=4.9 m -> clearance at (0,0) ~ 1.41 m? Wait:
    # (1.5, 1.5) box 1x1 spans [1.0..2.0]^2 -> dist from (0,0) is sqrt(2) = 1.414 m!
    assert abs(min_obstacle_clearance_m(0.0, 0.0) - math.sqrt(2.0)) < 1e-4
    # Inside obstacle_box_1 center (1.5, 1.5) -> -0.5 m
    assert abs(min_obstacle_clearance_m(1.5, 1.5) + 0.5) < 1e-6
    # Inside cylinder (2.0, -2.0, r=0.4) -> -0.4 m
    assert abs(min_obstacle_clearance_m(2.0, -2.0) + 0.4) < 1e-6

    p20 = sample_nav20_pairs(20, seed=42)
    assert len(p20) == 20
    for p in p20:
        assert min_obstacle_clearance_m(p['start_x'], p['start_y']) >= 0.80
        assert min_obstacle_clearance_m(p['goal_x'], p['goal_y']) >= 0.80

    p10 = sample_obstacle10_pairs(10, seed=1337)
    assert len(p10) == 10
    for p in p10:
        assert p['straight_min_clearance_m'] < 0.15 < FOOTPRINT_RADIUS_M

    lo, hi = wilson_95_ci(18, 20)
    assert 0.69 < lo < 0.90 < hi < 0.98

    samples = [(i * 0.020, i * 0.060) for i in range(50)]
    js = _compute_jitter_stats(samples)
    assert abs(js['rtf'] - (1.0 / 3.0)) < 1e-6
    assert js['sim_period_err_p99_ms'] < 1e-6
    assert js['wall_period_err_vs_expected_p99_ms'] < 1e-6

