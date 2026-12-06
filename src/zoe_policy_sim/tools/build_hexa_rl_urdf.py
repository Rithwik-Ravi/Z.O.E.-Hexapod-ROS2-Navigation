#!/usr/bin/env python3
"""
build_hexa_rl_urdf.py — Generate legs-only `hexa_rl.urdf` from the Isaac Lab asset.

Sources (read-only):
  - `/home/rithwik/SpdrBot-main/hexapod/hexa.urdf` (5.00 kg geometry, frames, axes, inertias)
  - `/home/rithwik/SpdrBot-main/deploy/asset_report.json` (joint mapping & foot-tip vectors)
  - `policy/stage2_swtest/deploy.yaml` (ROS joint order & default positions)

Applies `R_x(pi) = diag(1, -1, -1)` to `base_link` so the URDF base frame is upright REP-103
(+X forward, +Y left, +Z up; level IMU projected gravity = (0, 0, -1)) while preserving all
18 child link frames, joint axes, masses, and inertias identically to Isaac's `hexa.usd`.
"""

import argparse
import json
import math
import os
import xml.etree.ElementTree as ET
import numpy as np
import yaml

DEFAULT_ISAAC_URDF = '/home/rithwik/SpdrBot-main/hexapod/hexa.urdf'
DEFAULT_ASSET_REPORT = '/home/rithwik/SpdrBot-main/deploy/asset_report.json'
DEFAULT_DEPLOY_YAML = os.path.abspath(
    os.path.join(os.path.dirname(__file__), '..', 'policy', 'stage2_swtest', 'deploy.yaml')
)
DEFAULT_OUT_URDF = os.path.abspath(
    os.path.join(os.path.dirname(__file__), '..', 'urdf', 'hexa_rl.urdf')
)

# Joint limits (decided in M2 after checking reference_rollout.npz measured angles):
# coxa: ±90 deg, thigh: ±90 deg (deploy.yaml), foot: -180..0 deg (deploy.yaml)
LIMITS_BY_TYPE = {
    'coxa': (-math.pi / 2.0, math.pi / 2.0),
    'thigh': (-math.pi / 2.0, math.pi / 2.0),
    'foot': (-math.pi, 0.0),
}


def rpy_to_mat(r: float, p: float, y: float) -> np.ndarray:
    cr, sr = math.cos(r), math.sin(r)
    cp, sp = math.cos(p), math.sin(p)
    cy, sy = math.cos(y), math.sin(y)
    rx = np.array([[1.0, 0.0, 0.0], [0.0, cr, -sr], [0.0, sr, cr]])
    ry = np.array([[cp, 0.0, sp], [0.0, 1.0, 0.0], [-sp, 0.0, cp]])
    rz = np.array([[cy, -sy, 0.0], [sy, cy, 0.0], [0.0, 0.0, 1.0]])
    return rz @ ry @ rx


def mat_to_rpy(R: np.ndarray) -> tuple:
    sy = -R[2, 0]
    sy = max(-1.0, min(1.0, sy))
    p = math.asin(sy)
    if abs(abs(sy) - 1.0) > 1e-9:
        r = math.atan2(R[2, 1], R[2, 2])
        y = math.atan2(R[1, 0], R[0, 0])
    else:
        r = math.atan2(-R[1, 2], R[1, 1])
        y = 0.0
    return (r, p, y)


def _fmt(vals) -> str:
    return ' '.join(f'{float(v):.12g}' for v in vals)


def _parse_vec(text: str) -> np.ndarray:
    return np.array([float(x) for x in text.strip().split()], dtype=np.float64)


def build_urdf(
    isaac_urdf_path: str = DEFAULT_ISAAC_URDF,
    asset_report_path: str = DEFAULT_ASSET_REPORT,
    deploy_yaml_path: str = DEFAULT_DEPLOY_YAML,
    out_urdf_path: str = DEFAULT_OUT_URDF,
    control_mode: str = 'position',
    controllers_yaml_path: str = '',
    urdf_damping: float = 0.0,
    urdf_friction: float = 0.0,
    foot_radius: float = 0.010,
    foot_mu: float = 1.0,
    use_gz_plugins: bool = False,
    urdf_effort_limit: float = 2.5,
) -> str:
    if control_mode not in ('position', 'effort'):
        raise ValueError(f'Invalid control_mode: {control_mode}')

    with open(asset_report_path, 'r', encoding='utf-8') as f:
        asset_report = json.load(f)
    with open(deploy_yaml_path, 'r', encoding='utf-8') as f:
        deploy_cfg = yaml.safe_load(f)

    # Build sim_name -> metadata lookup (normalize '-' vs '_' as URDF uses '-')
    joint_meta = {}
    for entry in deploy_cfg['joint_order']:
        sim_name = entry['sim']
        joint_meta[sim_name] = entry
        joint_meta[sim_name.replace('_', '-')] = entry
        joint_meta[sim_name.replace('Revolute_', 'Revolute-')] = entry

    foot_tip_local = asset_report['kinematics']['foot_tip_local_vectors_m']

    tree = ET.parse(isaac_urdf_path)
    root = tree.getroot()
    root.attrib['name'] = 'hexa_rl'

    R_x_pi = np.diag([1.0, -1.0, -1.0])

    # 1. Process links
    total_mass = 0.0
    for link in root.findall('link'):
        lname = link.attrib['name']

        # Remove existing collision elements (we rebuild belly box & foot spheres cleanly)
        for col in list(link.findall('collision')):
            link.remove(col)

        # Update visual mesh path to package://zoe_policy_sim/meshes/
        for vis in link.findall('visual'):
            mesh_el = vis.find('geometry/mesh')
            if mesh_el is not None:
                fname = os.path.basename(mesh_el.attrib['filename'])
                mesh_el.attrib['filename'] = f'package://zoe_policy_sim/meshes/{fname}'
                mesh_el.attrib['scale'] = '0.001 0.001 0.001'

        # Read mass & sanity-check inertia
        inertial = link.find('inertial')
        mass_val = float(inertial.find('mass').attrib['value'])
        total_mass += mass_val
        inertia_el = inertial.find('inertia')
        ixx = float(inertia_el.attrib['ixx'])
        iyy = float(inertia_el.attrib['iyy'])
        izz = float(inertia_el.attrib['izz'])
        ixy = float(inertia_el.attrib.get('ixy', '0'))
        iyz = float(inertia_el.attrib.get('iyz', '0'))
        ixz = float(inertia_el.attrib.get('ixz', '0'))

        if lname == 'base_link':
            # Bake R_x(pi) into base_link inertial, visual, and compact belly collision box
            orig = inertial.find('origin')
            xyz_old = _parse_vec(orig.attrib['xyz'])
            rpy_old = _parse_vec(orig.attrib.get('rpy', '0 0 0'))
            R_old = rpy_to_mat(*rpy_old)
            xyz_new = R_x_pi @ xyz_old
            rpy_new = mat_to_rpy(R_x_pi @ R_old)
            orig.attrib['xyz'] = _fmt(xyz_new)
            orig.attrib['rpy'] = _fmt(rpy_new)

            # Rotate inertia tensor by R_x(pi): negates ixy and ixz
            inertia_el.attrib['ixy'] = f'{-ixy:.12g}'
            inertia_el.attrib['ixz'] = f'{-ixz:.12g}'

            for vis in link.findall('visual'):
                v_orig = vis.find('origin')
                v_xyz = _parse_vec(v_orig.attrib.get('xyz', '0 0 0'))
                v_rpy = _parse_vec(v_orig.attrib.get('rpy', '0 0 0'))
                v_orig.attrib['xyz'] = _fmt(R_x_pi @ v_xyz)
                v_orig.attrib['rpy'] = _fmt(mat_to_rpy(R_x_pi @ rpy_to_mat(*v_rpy)))

            # Compact belly collision box centered near base CoM
            col_el = ET.SubElement(link, 'collision', {'name': 'base_link_belly_collision'})
            ET.SubElement(col_el, 'origin', {'xyz': '0 0 0', 'rpy': '0 0 0'})
            geom_el = ET.SubElement(col_el, 'geometry')
            ET.SubElement(geom_el, 'box', {'size': '0.16 0.16 0.03'})

        elif lname.startswith('NFOOT'):
            r_tip = np.array(foot_tip_local[lname], dtype=np.float64)
            tip_norm = float(np.linalg.norm(r_tip))
            if tip_norm <= foot_radius:
                raise ValueError(f'Foot tip norm {tip_norm} <= foot_radius {foot_radius}')
            # Place sphere so its outer surface touches the exact foot-tip point r_tip
            r_center = r_tip * (1.0 - foot_radius / tip_norm)
            col_el = ET.SubElement(link, 'collision', {'name': f'{lname}_tip_collision'})
            ET.SubElement(col_el, 'origin', {'xyz': _fmt(r_center), 'rpy': '0 0 0'})
            geom_el = ET.SubElement(col_el, 'geometry')
            ET.SubElement(geom_el, 'sphere', {'radius': f'{foot_radius:.6g}'})

        # Verify positive definiteness of inertia matrix
        I_mat = np.array([
            [float(inertia_el.attrib['ixx']), float(inertia_el.attrib.get('ixy', '0')), float(inertia_el.attrib.get('ixz', '0'))],
            [float(inertia_el.attrib.get('ixy', '0')), float(inertia_el.attrib['iyy']), float(inertia_el.attrib.get('iyz', '0'))],
            [float(inertia_el.attrib.get('ixz', '0')), float(inertia_el.attrib.get('iyz', '0')), float(inertia_el.attrib['izz'])],
        ])
        eigs = np.linalg.eigvalsh(I_mat)
        if np.any(eigs <= 0.0):
            raise ValueError(f'Non-positive-definite inertia on {lname}: {eigs}')

    if abs(total_mass - 5.0) > 0.05:
        raise ValueError(f'Expected total mass 5.00 +- 0.05 kg, got {total_mass:.4f} kg')

    # 2. Process all 18 revolute joints
    for joint in root.findall('joint'):
        old_name = joint.attrib['name']
        meta = joint_meta.get(old_name)
        if meta is None:
            raise KeyError(f'Joint {old_name} not found in deploy.yaml mapping')

        ros_name = meta['ros']
        jtype = meta['type']
        parent_link = joint.find('parent').attrib['link']

        joint.attrib['name'] = ros_name
        joint.attrib['type'] = 'revolute'

        # If parent is base_link, apply R_x(pi) to joint origin
        if parent_link == 'base_link':
            j_orig = joint.find('origin')
            xyz_old = _parse_vec(j_orig.attrib['xyz'])
            rpy_old = _parse_vec(j_orig.attrib['rpy'])
            j_orig.attrib['xyz'] = _fmt(R_x_pi @ xyz_old)
            j_orig.attrib['rpy'] = _fmt(mat_to_rpy(R_x_pi @ rpy_to_mat(*rpy_old)))

        # Set joint limits; in effort mode with URDF implicit damping (1.6), 12.0 Nm provides
        # headroom for implicit_kd * dq feed-forward while ZoePDController enforces 2.5 Nm net torque.
        lim = joint.find('limit')
        if lim is None:
            lim = ET.SubElement(joint, 'limit')
        lo, hi = LIMITS_BY_TYPE[jtype]
        lim.attrib['lower'] = f'{lo:.10g}'
        lim.attrib['upper'] = f'{hi:.10g}'
        lim.attrib['effort'] = f'{urdf_effort_limit:.6g}'
        lim.attrib['velocity'] = '4.71'

        dyn = joint.find('dynamics')
        if dyn is None:
            dyn = ET.SubElement(joint, 'dynamics')
        dyn.attrib['damping'] = f'{urdf_damping:.6g}'
        dyn.attrib['friction'] = f'{urdf_friction:.6g}'

    # 3. Add foot contact friction & bitmask tags (no self-collision between base & feet)
    gz_base = ET.SubElement(root, 'gazebo', {'reference': 'base_link'})
    col_base = ET.SubElement(gz_base, 'collision', {'name': 'base_link_belly_collision'})
    surf_base = ET.SubElement(col_base, 'surface')
    cont_base = ET.SubElement(surf_base, 'contact')
    ET.SubElement(cont_base, 'collide_bitmask').text = '0x01'

    for leg in range(1, 7):
        fname = f'NFOOT{leg}'
        gz_foot = ET.SubElement(root, 'gazebo', {'reference': fname})
        col_f = ET.SubElement(gz_foot, 'collision', {'name': f'{fname}_tip_collision'})
        surf_f = ET.SubElement(col_f, 'surface')
        fric_f = ET.SubElement(surf_f, 'friction')
        ode_f = ET.SubElement(fric_f, 'ode')
        ET.SubElement(ode_f, 'mu').text = f'{foot_mu:.6g}'
        ET.SubElement(ode_f, 'mu2').text = f'{foot_mu:.6g}'
        rest_f = ET.SubElement(surf_f, 'bounce')
        ET.SubElement(rest_f, 'restitution_coefficient').text = '0.0'
        cont_f = ET.SubElement(surf_f, 'contact')
        ET.SubElement(cont_f, 'collide_bitmask').text = '0x02'

    # 4. Add IMU sensor on base_link (100 Hz, /imu)
    gz_imu = ET.SubElement(root, 'gazebo', {'reference': 'base_link'})
    imu_sensor = ET.SubElement(gz_imu, 'sensor', {'name': 'imu_sensor', 'type': 'imu'})
    ET.SubElement(imu_sensor, 'always_on').text = 'true'
    ET.SubElement(imu_sensor, 'update_rate').text = '100'
    ET.SubElement(imu_sensor, 'topic').text = '/imu'
    ET.SubElement(imu_sensor, 'gz_frame_id').text = 'base_link'

    # 5. Add Gazebo OdometryPublisher plugin (ground-truth /odom @ 50 Hz) + ros2_control plugin
    gz_global = ET.SubElement(root, 'gazebo')
    odom_filename = 'gz-sim-odometry-publisher-system' if use_gz_plugins else 'ignition-gazebo-odometry-publisher-system'
    odom_name = 'gz::sim::systems::OdometryPublisher' if use_gz_plugins else 'ignition::gazebo::systems::OdometryPublisher'
    odom_plug = ET.SubElement(gz_global, 'plugin', {'filename': odom_filename, 'name': odom_name})
    ET.SubElement(odom_plug, 'odom_frame').text = 'odom'
    ET.SubElement(odom_plug, 'robot_base_frame').text = 'base_link'
    ET.SubElement(odom_plug, 'odom_topic').text = '/odom'
    ET.SubElement(odom_plug, 'tf_topic').text = '/tf'
    ET.SubElement(odom_plug, 'odom_publish_frequency').text = '50'
    ET.SubElement(odom_plug, 'dimensions').text = '3'

    ctrl_filename = 'libgz_ros2_control-system.so' if use_gz_plugins else 'libign_ros2_control-system.so'
    ctrl_name = 'gz_ros2_control::GazeboSimROS2ControlPlugin' if use_gz_plugins else 'ign_ros2_control::IgnitionROS2ControlPlugin'
    ctrl_plug = ET.SubElement(gz_global, 'plugin', {'filename': ctrl_filename, 'name': ctrl_name})
    if controllers_yaml_path:
        ET.SubElement(ctrl_plug, 'parameters').text = controllers_yaml_path
    else:
        ET.SubElement(ctrl_plug, 'parameters').text = 'CONTROLLERS_YAML_PLACEHOLDER'

    # 6. Add <ros2_control> block in exact deploy.yaml joint order
    rc = ET.SubElement(root, 'ros2_control', {'name': 'ZoeHexapodSystem', 'type': 'system'})
    hw = ET.SubElement(rc, 'hardware')
    hw_plugin = 'gz_ros2_control/GazeboSimSystem' if use_gz_plugins else 'ign_ros2_control/IgnitionSystem'
    ET.SubElement(hw, 'plugin').text = hw_plugin

    for entry, default_pos in zip(deploy_cfg['joint_order'], deploy_cfg['default_joint_pos_rad']):
        j_el = ET.SubElement(rc, 'joint', {'name': entry['ros']})
        ET.SubElement(j_el, 'command_interface', {'name': control_mode})
        pos_state = ET.SubElement(j_el, 'state_interface', {'name': 'position'})
        ET.SubElement(pos_state, 'param', {'name': 'initial_value'}).text = f'{float(default_pos):.12g}'
        ET.SubElement(j_el, 'state_interface', {'name': 'velocity'})
        ET.SubElement(j_el, 'state_interface', {'name': 'effort'})

    ET.indent(tree, space='  ')
    os.makedirs(os.path.dirname(out_urdf_path), exist_ok=True)
    tree.write(out_urdf_path, encoding='utf-8', xml_declaration=True)
    return out_urdf_path


def main():
    parser = argparse.ArgumentParser(description='Generate hexa_rl.urdf from Isaac asset')
    parser.add_argument('--out', default=DEFAULT_OUT_URDF)
    parser.add_argument('--control-mode', choices=['position', 'effort'], default='position')
    parser.add_argument('--controllers-yaml', default='')
    parser.add_argument('--urdf-damping', type=float, default=0.0)
    parser.add_argument('--urdf-friction', type=float, default=0.0)
    parser.add_argument('--foot-radius', type=float, default=0.010)
    parser.add_argument('--foot-mu', type=float, default=1.0)
    parser.add_argument('--urdf-effort-limit', type=float, default=2.5)
    parser.add_argument('--use-gz-plugins', action='store_true')
    args = parser.parse_args()

    out = build_urdf(
        out_urdf_path=args.out,
        control_mode=args.control_mode,
        controllers_yaml_path=args.controllers_yaml,
        urdf_damping=args.urdf_damping,
        urdf_friction=args.urdf_friction,
        foot_radius=args.foot_radius,
        foot_mu=args.foot_mu,
        use_gz_plugins=args.use_gz_plugins,
        urdf_effort_limit=args.urdf_effort_limit,
    )
    print(f'[build_hexa_rl_urdf] Wrote {out} (control_mode={args.control_mode})')


if __name__ == '__main__':
    main()

