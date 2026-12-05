"""Forward-kinematics, mass, inertia, and standing-height parity tests (Gate S1)."""

import json
import math
import os
import xml.etree.ElementTree as ET
import numpy as np

TEST_DIR = os.path.dirname(__file__)
GOLDEN_FK_PATH = os.path.join(TEST_DIR, 'golden_fk.json')
HEXA_RL_URDF = os.path.abspath(os.path.join(TEST_DIR, '..', 'urdf', 'hexa_rl.urdf'))


def _rpy_to_mat(r: float, p: float, y: float) -> np.ndarray:
    cr, sr = math.cos(r), math.sin(r)
    cp, sp = math.cos(p), math.sin(p)
    cy, sy = math.cos(y), math.sin(y)
    rx = np.array([[1.0, 0.0, 0.0], [0.0, cr, -sr], [0.0, sr, cr]])
    ry = np.array([[cp, 0.0, sp], [0.0, 1.0, 0.0], [-sp, 0.0, cp]])
    rz = np.array([[cy, -sy, 0.0], [sy, cy, 0.0], [0.0, 0.0, 1.0]])
    return rz @ ry @ rx


def _axis_angle_to_mat(axis: np.ndarray, angle: float) -> np.ndarray:
    axis = axis / np.linalg.norm(axis)
    x, y, z = axis
    c = math.cos(angle)
    s = math.sin(angle)
    C = 1.0 - c
    return np.array([
        [c + x * x * C, x * y * C - z * s, x * z * C + y * s],
        [y * x * C + z * s, c + y * y * C, y * z * C - x * s],
        [z * x * C - y * s, z * y * C + x * s, c + z * z * C],
    ])


def _quat_wxyz_to_mat(q) -> np.ndarray:
    w, x, y, z = q
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])


def _compute_urdf_fk(urdf_path: str, root_pos: np.ndarray, joint_angles: dict) -> dict:
    tree = ET.parse(urdf_path)
    root = tree.getroot()
    children_map = {}
    for j in root.findall('joint'):
        p = j.find('parent').attrib['link']
        c = j.find('child').attrib['link']
        xyz = np.array([float(v) for v in j.find('origin').attrib['xyz'].split()])
        rpy = np.array([float(v) for v in j.find('origin').attrib.get('rpy', '0 0 0').split()])
        axis = np.array([float(v) for v in j.find('axis').attrib['xyz'].split()])
        children_map.setdefault(p, []).append((j.attrib['name'], c, xyz, rpy, axis))

    poses = {'base_link': (root_pos.copy(), np.eye(3))}
    queue = ['base_link']
    while queue:
        parent = queue.pop(0)
        p_pos, p_rot = poses[parent]
        for jname, child, xyz, rpy, axis in children_map.get(parent, []):
            q = float(joint_angles.get(jname, 0.0))
            T_rel_rot = _rpy_to_mat(*rpy) @ _axis_angle_to_mat(axis, q)
            c_pos = p_pos + p_rot @ xyz
            c_rot = p_rot @ T_rel_rot
            poses[child] = (c_pos, c_rot)
            queue.append(child)
    return poses


def test_urdf_mass_inertia_and_topology():
    tree = ET.parse(HEXA_RL_URDF)
    root = tree.getroot()
    links = root.findall('link')
    joints = root.findall('joint')
    assert len(links) == 19
    assert len(joints) == 18

    total_mass = 0.0
    for l in links:
        m = float(l.find('inertial/mass').attrib['value'])
        total_mass += m
        iel = l.find('inertial/inertia')
        I = np.array([
            [float(iel.attrib['ixx']), float(iel.attrib['ixy']), float(iel.attrib['ixz'])],
            [float(iel.attrib['ixy']), float(iel.attrib['iyy']), float(iel.attrib['iyz'])],
            [float(iel.attrib['ixz']), float(iel.attrib['iyz']), float(iel.attrib['izz'])],
        ])
        assert np.all(np.linalg.eigvalsh(I) > 0.0)
        if l.attrib['name'].startswith(('NCCUP', 'NTHIGH')):
            assert len(l.findall('collision')) == 0
        elif l.attrib['name'].startswith('NFOOT'):
            assert len(l.findall('collision')) == 1
            assert l.find('collision/geometry/sphere') is not None
    assert abs(total_mass - 5.0) <= 0.05


def test_fk_parity_against_isaac_golden():
    with open(GOLDEN_FK_PATH, 'r', encoding='utf-8') as f:
        golden = json.load(f)

    foot_local = {
        k: np.array(v, dtype=np.float64)
        for k, v in golden['foot_tip_local_vectors_m'].items()
    }
    root_pos = np.array([0.0, 0.0, golden['kinematic_standing_height_m']], dtype=np.float64)

    max_link_pos_err = 0.0
    max_foot_tip_err = 0.0
    max_rot_err_deg = 0.0

    for sample in golden['samples']:
        poses = _compute_urdf_fk(HEXA_RL_URDF, root_pos, sample['joint_pos_rad'])

        # Base orientation must be upright REP-103 (R = I) while Isaac's base_link is R_x(pi)
        base_pos_urdf, base_rot_urdf = poses['base_link']
        assert np.allclose(base_rot_urdf, np.eye(3), atol=1e-9)
        assert np.allclose(base_pos_urdf, sample['links']['base_link']['pos_w'], atol=1e-6)

        # Every child link (NCCUP/NTHIGH/NFOOT 1..6) must match Isaac world pose identically
        for lname, lpose in poses.items():
            if lname == 'base_link':
                continue
            pos_u, rot_u = lpose
            pos_i = np.array(sample['links'][lname]['pos_w'], dtype=np.float64)
            rot_i = _quat_wxyz_to_mat(sample['links'][lname]['quat_wxyz'])
            pos_err = float(np.linalg.norm(pos_u - pos_i))
            cos_ang = max(-1.0, min(1.0, (np.trace(rot_u.T @ rot_i) - 1.0) / 2.0))
            rot_err_deg = math.degrees(math.acos(cos_ang))
            max_link_pos_err = max(max_link_pos_err, pos_err)
            max_rot_err_deg = max(max_rot_err_deg, rot_err_deg)

        # Foot-tip positions must match within <= 3 mm
        for fname, tip_i in sample['foot_tips_w'].items():
            f_pos, f_rot = poses[fname]
            tip_u = f_pos + f_rot @ foot_local[fname]
            tip_err = float(np.linalg.norm(tip_u - np.array(tip_i)))
            max_foot_tip_err = max(max_foot_tip_err, tip_err)

    # Check standing height at default pose: ground plane at z=0, foot tips at z~0 -> base height ~0.1476 (settled 0.142 m)
    default_poses = _compute_urdf_fk(HEXA_RL_URDF, root_pos, golden['samples'][0]['joint_pos_rad'])
    foot_z_vals = []
    for fname, vec in foot_local.items():
        f_pos, f_rot = default_poses[fname]
        foot_z_vals.append((f_pos + f_rot @ vec)[2])
    implied_kinematic_height = golden['kinematic_standing_height_m'] - float(np.mean(foot_z_vals))
    assert abs(implied_kinematic_height - golden['kinematic_standing_height_m']) <= 0.003

    print(
        f'\n[GATE S1] FK parity across {len(golden["samples"])} configs: '
        f'max_link_pos_err={max_link_pos_err*1000:.4f} mm, '
        f'max_foot_tip_err={max_foot_tip_err*1000:.4f} mm, '
        f'max_child_rot_err={max_rot_err_deg:.5f} deg, '
        f'kinematic_height={implied_kinematic_height:.4f} m'
    )
    assert max_foot_tip_err <= 0.003
    assert max_link_pos_err <= 0.003
    assert max_rot_err_deg <= 0.1

