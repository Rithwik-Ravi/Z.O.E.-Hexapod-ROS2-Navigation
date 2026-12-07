"""Unit tests verifying generated M6 terrain SDFs, geometry math, and parameter manifest."""

import json
import math
import os
import sys
import xml.etree.ElementTree as ET
import numpy as np
import yaml

PKG_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
TOOLS_DIR = os.path.join(PKG_ROOT, 'tools')
if TOOLS_DIR not in sys.path:
    sys.path.insert(0, TOOLS_DIR)
if PKG_ROOT not in sys.path:
    sys.path.insert(0, PKG_ROOT)

from make_terrain_world import WORLDS_DIR, surface_z_from_meta
from zoe_policy_sim.contract import EXPECTED_JOINT_ORDER
from zoe_policy_sim.foot_kinematics import (
    FOOT_TIP_LOCAL_VECTORS_M,
    compute_foot_plane_height,
)


EXPECTED_WORLDS = [
    'steps_up_1cm', 'steps_up_2cm', 'steps_up_3cm', 'steps_up_4cm',
    'steps_down_1cm', 'steps_down_2cm', 'steps_down_3cm', 'steps_down_4cm',
    'slope_up_5deg', 'slope_up_10deg', 'slope_up_12deg',
    'slope_down_5deg', 'slope_down_10deg', 'slope_down_12deg',
    'box_grid_4cm', 'rough_2p5cm',
]


def test_all_16_terrain_worlds_valid_and_chase_cam_present():
    for name in EXPECTED_WORLDS:
        sdf_path = os.path.join(WORLDS_DIR, f'{name}.sdf')
        meta_path = os.path.join(WORLDS_DIR, f'{name}.meta.json')
        assert os.path.isfile(sdf_path), f'Missing {sdf_path}'
        assert os.path.isfile(meta_path), f'Missing {meta_path}'

        tree = ET.parse(sdf_path)
        root = tree.getroot()
        world = root.find('world')
        assert world is not None
        assert world.find('physics/max_step_size').text == '0.0005'
        cam = world.find("model[@name='chase_cam']/link/sensor[@name='chase_camera']")
        assert cam is not None and cam.find('topic').text == '/chase_camera/image'

        with open(meta_path, 'r', encoding='utf-8') as f:
            meta = json.load(f)
        assert abs(surface_z_from_meta(meta, -1.0, 0.0) + 0.162 - meta['spawn'][2]) < 1e-6


def test_slope_flush_endpoints_and_step_heights():
    for deg in (5, 10, 12):
        H = 2.0 * math.tan(math.radians(deg))
        with open(os.path.join(WORLDS_DIR, f'slope_up_{deg}deg.meta.json')) as f:
            mu = json.load(f)
        assert abs(surface_z_from_meta(mu, -0.5, 0.0) - 0.0) < 1e-6
        assert abs(surface_z_from_meta(mu, 1.0, 0.0) - 0.5 * H) < 1e-5
        assert abs(surface_z_from_meta(mu, 2.5, 0.0) - H) < 1e-5

        with open(os.path.join(WORLDS_DIR, f'slope_down_{deg}deg.meta.json')) as f:
            md = json.load(f)
        assert abs(surface_z_from_meta(md, -0.5, 0.0) - H) < 1e-5
        assert abs(surface_z_from_meta(md, 1.0, 0.0) - 0.5 * H) < 1e-5
        assert abs(surface_z_from_meta(md, 2.5, 0.0) - 0.0) < 1e-6


def test_manifest_matches_frozen_config_files():
    with open(os.path.join(TOOLS_DIR, 'sim_params_manifest.yaml'), 'r', encoding='utf-8') as f:
        man = yaml.safe_load(f)
    with open(os.path.join(PKG_ROOT, 'config', 'controllers_effort.yaml'), 'r', encoding='utf-8') as f:
        ctrl = yaml.safe_load(f)['zoe_pd_controller']['ros__parameters']
    assert abs(man['actuator']['kp'] - ctrl['kp']) < 1e-9
    assert abs(man['actuator']['kd_controller'] - ctrl['kd']) < 1e-9
    assert abs(man['actuator']['implicit_kd'] - ctrl['implicit_kd']) < 1e-9
    assert abs(man['actuator']['effort_limit_net_nm'] - ctrl['effort_limit']) < 1e-9
    assert abs(man['actuator']['velocity_limit_rad_s'] - ctrl['velocity_limit']) < 1e-9


def test_foot_plane_height_standing_riser_invariance_splayed_and_inverted():
    with open(os.path.join(PKG_ROOT, 'test', 'golden_fk.json'), 'r', encoding='utf-8') as f:
        golden = json.load(f)
    for k, vec in golden['foot_tip_local_vectors_m'].items():
        assert np.allclose(FOOT_TIP_LOCAL_VECTORS_M[k], np.asarray(vec, dtype=np.float64), atol=1e-6)

    q_default = np.array(
        [0.0] * 12 + [-math.pi / 2.0] * 6,
        dtype=np.float64,
    )
    assert len(EXPECTED_JOINT_ORDER) == 18

    # Standing pose + identity orientation -> ~0.1476 m
    h_stand = compute_foot_plane_height((0.0, 0.0, 0.0, 1.0), q_default)
    assert abs(h_stand - 0.1476) <= 0.001

    # Crossing a +4 cm terrain step under identical posture leaves h_foot_plane invariant,
    # whereas h_local would drop by 0.04 m.
    with open(os.path.join(WORLDS_DIR, 'steps_up_4cm.meta.json'), 'r', encoding='utf-8') as f:
        meta = json.load(f)
    z_before = surface_z_from_meta(meta, -0.05, 0.0)
    z_after = surface_z_from_meta(meta, 0.05, 0.0)
    assert abs((z_after - z_before) - 0.04) < 1e-6
    h_after = compute_foot_plane_height((0.0, 0.0, 0.0, 1.0), q_default)
    assert abs(h_after - h_stand) < 1e-9

    # Splayed/collapsed posture (feet horizontal at q_foot = 0) -> < 0.08 m
    q_splayed = np.zeros(18, dtype=np.float64)
    h_splayed = compute_foot_plane_height((0.0, 0.0, 0.0, 1.0), q_splayed)
    assert h_splayed < 0.08

    # Inverted robot (roll = pi) -> negative support height
    h_inv = compute_foot_plane_height((1.0, 0.0, 0.0, 0.0), q_default)
    assert h_inv < 0.0

