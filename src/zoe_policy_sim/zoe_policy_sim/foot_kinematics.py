"""
foot_kinematics.py — Forward kinematics for the 6 hexapod foot tips in `base_link` frame
and computation of base height above the world-gravity foot-support plane (`h_foot_plane`).
"""

import math
import os
from typing import Dict, List, Optional, Tuple
import xml.etree.ElementTree as ET
import numpy as np

from .contract import EXPECTED_JOINT_ORDER

# Verified constant local tip vectors from SpdrBot-main/deploy/asset_report.json (in m)
FOOT_TIP_LOCAL_VECTORS_M: Dict[str, np.ndarray] = {
    'NFOOT1': np.array([0.06777, 0.0, -0.15162], dtype=np.float64),
    'NFOOT2': np.array([0.16520, 0.0, -0.01712], dtype=np.float64),
    'NFOOT3': np.array([0.09742, 0.0, 0.13450], dtype=np.float64),
    'NFOOT4': np.array([-0.06777, 0.0, 0.15162], dtype=np.float64),
    'NFOOT5': np.array([-0.16520, 0.0, 0.01712], dtype=np.float64),
    'NFOOT6': np.array([-0.09742, 0.0, -0.13450], dtype=np.float64),
}

DEFAULT_URDF_REL = os.path.abspath(
    os.path.join(os.path.dirname(__file__), '..', 'urdf', 'hexa_rl.urdf')
)

_CACHED_CHAINS: Dict[str, Dict[int, List[Tuple[str, np.ndarray, np.ndarray, np.ndarray, str]]]] = {}


def _default_urdf_path() -> str:
    if os.path.isfile(DEFAULT_URDF_REL):
        return DEFAULT_URDF_REL
    from ament_index_python.packages import get_package_share_directory
    return os.path.join(get_package_share_directory('zoe_policy_sim'), 'urdf', 'hexa_rl.urdf')


def _rpy_to_mat(r: float, p: float, y: float) -> np.ndarray:
    cr, sr = math.cos(r), math.sin(r)
    cp, sp = math.cos(p), math.sin(p)
    cy, sy = math.cos(y), math.sin(y)
    rx = np.array([[1.0, 0.0, 0.0], [0.0, cr, -sr], [0.0, sr, cr]], dtype=np.float64)
    ry = np.array([[cp, 0.0, sp], [0.0, 1.0, 0.0], [-sp, 0.0, cp]], dtype=np.float64)
    rz = np.array([[cy, -sy, 0.0], [sy, cy, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    return rz @ ry @ rx


def _axis_angle_to_mat(axis: np.ndarray, angle: float) -> np.ndarray:
    x, y, z = axis
    c = math.cos(angle)
    s = math.sin(angle)
    C = 1.0 - c
    return np.array([
        [c + x * x * C, x * y * C - z * s, x * z * C + y * s],
        [y * x * C + z * s, c + y * y * C, y * z * C - x * s],
        [z * x * C - y * s, z * y * C + x * s, c + z * z * C],
    ], dtype=np.float64)


def _quat_xyzw_to_mat(q) -> np.ndarray:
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


def _load_leg_chains(urdf_path: Optional[str] = None) -> Dict[int, List[Tuple[str, np.ndarray, np.ndarray, np.ndarray, str]]]:
    path = os.path.abspath(urdf_path or _default_urdf_path())
    if path in _CACHED_CHAINS:
        return _CACHED_CHAINS[path]

    tree = ET.parse(path)
    root = tree.getroot()
    by_parent: Dict[str, Tuple[str, np.ndarray, np.ndarray, np.ndarray, str]] = {}
    leg_roots: Dict[str, Tuple[str, np.ndarray, np.ndarray, np.ndarray, str]] = {}

    for j in root.findall('joint'):
        jname = j.attrib['name']
        if j.attrib.get('type') != 'revolute':
            continue
        p = j.find('parent').attrib['link']
        c = j.find('child').attrib['link']
        xyz = np.array([float(v) for v in j.find('origin').attrib['xyz'].split()], dtype=np.float64)
        rpy = np.array([float(v) for v in j.find('origin').attrib.get('rpy', '0 0 0').split()], dtype=np.float64)
        R_orig = _rpy_to_mat(*rpy)
        axis = np.array([float(v) for v in j.find('axis').attrib['xyz'].split()], dtype=np.float64)
        axis = axis / np.linalg.norm(axis)
        entry = (jname, xyz, R_orig, axis, c)
        if p == 'base_link':
            leg_roots[c] = entry
        else:
            by_parent[p] = entry

    chains: Dict[int, List[Tuple[str, np.ndarray, np.ndarray, np.ndarray, str]]] = {}
    for leg in range(1, 7):
        coxa_link = f'NCCUP{leg}'
        e1 = leg_roots[coxa_link]
        e2 = by_parent[e1[4]]
        e3 = by_parent[e2[4]]
        chains[leg] = [e1, e2, e3]

    _CACHED_CHAINS[path] = chains
    return chains


def compute_foot_tips_in_base(
    joint_pos_policy_order: np.ndarray,
    urdf_path: Optional[str] = None,
) -> Dict[str, np.ndarray]:
    """Return `{NFOOT1..6: p_tip_base (3,)}` in `base_link` frame for policy-ordered angles."""
    q_arr = np.asarray(joint_pos_policy_order, dtype=np.float64)
    if q_arr.shape != (18,):
        raise ValueError(f'Expected 18 joint angles, got shape {q_arr.shape}')

    q_map = {name: float(q_arr[i]) for i, name in enumerate(EXPECTED_JOINT_ORDER)}
    chains = _load_leg_chains(urdf_path)
    tips: Dict[str, np.ndarray] = {}

    for leg in range(1, 7):
        pos = np.zeros(3, dtype=np.float64)
        rot = np.eye(3, dtype=np.float64)
        foot_link = f'NFOOT{leg}'
        for jname, xyz, R_orig, axis, child_link in chains[leg]:
            q = q_map[jname]
            pos = pos + rot @ xyz
            rot = rot @ (R_orig @ _axis_angle_to_mat(axis, q))
            foot_link = child_link
        tips[foot_link] = pos + rot @ FOOT_TIP_LOCAL_VECTORS_M[foot_link]
    return tips


def compute_foot_plane_height(
    quat_xyzw,
    joint_pos_policy_order: np.ndarray,
    n_stance: int = 3,
    urdf_path: Optional[str] = None,
) -> float:
    """
    Compute base_link vertical height above the mean Z of the `n_stance` lowest foot tips
    in the world-gravity frame (`+Z` up): `mean(sort(-(R_wb @ p_foot_b)_z)[-n_stance:])`.

    This metric depends solely on body attitude and joint configuration, so it does not
    instantaneously drop when the base center crosses over a terrain riser before all legs climb.
    """
    R_wb = _quat_xyzw_to_mat(quat_xyzw)
    tips_b = compute_foot_tips_in_base(joint_pos_policy_order, urdf_path=urdf_path)
    # Height of base_link above foot i along world +Z is -(R_wb @ p_tip_b)_z
    heights = np.array([-(R_wb @ p_b)[2] for p_b in tips_b.values()], dtype=np.float64)
    k = max(1, min(int(n_stance), 6))
    return float(np.mean(np.sort(heights)[-k:]))

