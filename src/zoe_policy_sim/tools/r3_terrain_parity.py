#!/usr/bin/env python3
"""
r3_terrain_parity.py — R3 Report-Only Gazebo Terrain Parity Candidate Suite.

Tests single-change simulator/contact candidates against Isaac Lab (PhysX) on
`steps_up_2cm`, `steps_up_3cm`, and `steps_up_4cm` (10 runs each, h_foot_plane, headless):
  - Candidate A (`cand_a_cone_sphere_proxy`): Primitive convex-hull-like cone-sphere
    foot proxy (12 mm tip sphere + 14 mm mid sphere + 16 mm upper cylinder), mu=0.5.
  - Candidate B (`cand_b_foot_mu_1p0`): Foot friction mu=mu2=1.0 to match PhysX
    `friction_combine_mode="multiply"` (1.0 * 1.0 = 1.0) under DART `min(mu1, mu2)`.
  - Candidate C (`cand_c_contact_kp1e5_kd50`): Terrain SDF contact stiffness/damping
    kp=1e5, kd=50 (softer compliant contact closer to PhysX solver penetration),
    baseline 10 mm sphere & mu=0.5 unchanged.

NEVER modifies baseline repo files (`hexa_rl.urdf`, `worlds/terrains/*.sdf`).
All temporary URDF/SDF artifacts are written under `/tmp/zoe_r3_parity/`.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import os
import sys
import xml.etree.ElementTree as ET
import numpy as np

TOOLS_DIR = os.path.dirname(os.path.abspath(__file__))
PKG_ROOT = os.path.abspath(os.path.join(TOOLS_DIR, '..'))
if TOOLS_DIR not in sys.path:
    sys.path.insert(0, TOOLS_DIR)
if PKG_ROOT not in sys.path:
    sys.path.insert(0, PKG_ROOT)

from build_hexa_rl_urdf import mat_to_rpy
from m6_ablations import _fmt, _rot_z_to_vec
from make_terrain_world import WORLDS_DIR
from terrain_eval import _run_terrain_episode
from zoe_policy_sim.foot_kinematics import FOOT_TIP_LOCAL_VECTORS_M

BASELINE_URDF = os.path.join(PKG_ROOT, 'urdf', 'hexa_rl.urdf')
DEFAULT_OUT_JSON = os.path.join(PKG_ROOT, 'test', 'r3_gazebo_parity_results.json')
TMP_R3_DIR = '/tmp/zoe_r3_parity'
RUNGS = ['steps_up_2cm', 'steps_up_3cm', 'steps_up_4cm']


def build_cone_sphere_proxy_urdf(out_path: str) -> str:
    """Convex-hull-like cone-sphere proxy from primitives preserving exact foot-tip point."""
    tree = ET.parse(BASELINE_URDF)
    root = tree.getroot()
    for leg in range(1, 7):
        fname = f'NFOOT{leg}'
        r_tip = FOOT_TIP_LOCAL_VECTORS_M[fname]
        tip_norm = float(np.linalg.norm(r_tip))
        u = r_tip / tip_norm

        # Keep exact tip contact point with 12 mm tip sphere
        r_tip_sph = 0.012
        c_tip = r_tip * (1.0 - r_tip_sph / tip_norm)
        link = root.find(f"link[@name='{fname}']")
        col = link.find(f"collision[@name='{fname}_tip_collision']")
        col.find('origin').attrib['xyz'] = _fmt(c_tip)
        col.find('geometry/sphere').attrib['radius'] = f'{r_tip_sph:.6g}'

        # Add 14 mm mid-tibia sphere at 70% of tip vector
        c_mid = r_tip * 0.70
        col_mid = ET.SubElement(link, 'collision', {'name': f'{fname}_cone_mid_collision'})
        ET.SubElement(col_mid, 'origin', {'xyz': _fmt(c_mid), 'rpy': '0 0 0'})
        ET.SubElement(ET.SubElement(col_mid, 'geometry'), 'sphere', {'radius': '0.014'})

        # Add 16 mm upper-tibia cylinder spanning 20%..72% along r_tip
        p0 = r_tip * 0.20
        p1 = r_tip * 0.72
        cyl_mid = 0.5 * (p0 + p1)
        cyl_len = max(0.02, float(np.linalg.norm(p1 - p0)))
        rpy = mat_to_rpy(_rot_z_to_vec(u))
        col_cyl = ET.SubElement(link, 'collision', {'name': f'{fname}_cone_upper_collision'})
        ET.SubElement(col_cyl, 'origin', {'xyz': _fmt(cyl_mid), 'rpy': _fmt(rpy)})
        ET.SubElement(ET.SubElement(col_cyl, 'geometry'), 'cylinder', {
            'radius': '0.016',
            'length': f'{cyl_len:.6f}',
        })

        gz_foot = root.find(f"gazebo[@reference='{fname}']")
        for cname in (f'{fname}_cone_mid_collision', f'{fname}_cone_upper_collision'):
            col_g = ET.SubElement(gz_foot, 'collision', {'name': cname})
            surf = ET.SubElement(col_g, 'surface')
            ode = ET.SubElement(ET.SubElement(surf, 'friction'), 'ode')
            ET.SubElement(ode, 'mu').text = '0.5'
            ET.SubElement(ode, 'mu2').text = '0.5'
            ET.SubElement(ET.SubElement(surf, 'bounce'), 'restitution_coefficient').text = '0.0'
            ET.SubElement(ET.SubElement(surf, 'contact'), 'collide_bitmask').text = '0x02'

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    ET.indent(tree, space='  ')
    tree.write(out_path, encoding='utf-8', xml_declaration=True)
    return out_path


def build_foot_mu_urdf(out_path: str, mu: float = 1.0) -> str:
    """Copy baseline URDF and set NFOOT{1..6} mu=mu2 to `mu`."""
    tree = ET.parse(BASELINE_URDF)
    root = tree.getroot()
    for leg in range(1, 7):
        fname = f'NFOOT{leg}'
        gz_foot = root.find(f"gazebo[@reference='{fname}']")
        for mu_el in gz_foot.findall('.//mu'):
            mu_el.text = f'{mu:.6g}'
        for mu2_el in gz_foot.findall('.//mu2'):
            mu2_el.text = f'{mu:.6g}'
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    ET.indent(tree, space='  ')
    tree.write(out_path, encoding='utf-8', xml_declaration=True)
    return out_path


def build_soft_contact_sdf(world_name: str, out_path: str, kp: float = 100000.0, kd: float = 50.0) -> str:
    """Copy terrain SDF and override <contact><ode><kp>/<kd>."""
    src = os.path.join(WORLDS_DIR, f'{world_name}.sdf')
    with open(src, 'r', encoding='utf-8') as f:
        txt = f.read()
    txt = txt.replace('<kp>1000000.0</kp><kd>100.0</kd>', f'<kp>{kp:.1f}</kp><kd>{kd:.1f}</kd>')
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, 'w', encoding='utf-8') as f:
        f.write(txt)
    return out_path


def _run_candidate_rung(
    cand_name: str,
    world_name: str,
    runs: int,
    workers: int,
    job_offset: int,
    urdf_path: str = '',
    world_sdf: str = '',
) -> dict:
    meta_path = os.path.join(WORLDS_DIR, f'{world_name}.meta.json')
    with open(meta_path, 'r', encoding='utf-8') as f:
        meta = json.load(f)

    y_offsets = np.linspace(-0.06, 0.06, runs) if runs > 1 else np.array([0.0])
    yaw_offsets = np.linspace(-3.0, 3.0, runs) if runs > 1 else np.array([0.0])
    opts = {
        'height_metric': 'h_foot_plane',
        'no_video': True,
        'urdf_path': urdf_path,
        'world_sdf': world_sdf,
    }
    print(f'\n=== R3 [{cand_name}] on {world_name} ({runs} runs, {workers} workers) ===', flush=True)
    jobs = []
    for r in range(runs):
        y_off = float(y_offsets[r])
        yaw_deg = float(yaw_offsets[(r * 3) % runs])
        jobs.append((job_offset + r, world_name, r, y_off, yaw_deg, '', meta, opts))

    ep_results = []
    if workers <= 1:
        for j in jobs:
            res = _run_terrain_episode(j)
            ep_results.append(res)
            print(
                f'  [{cand_name} {world_name} r{res["run"]+1}/{runs}] '
                f'prog={res["progress_pct"]:.1f}% fell={res["fell"]} ok={res["success"]}',
                flush=True,
            )
    else:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            fut_map = {ex.submit(_run_terrain_episode, j): j[2] for j in jobs}
            for fut in as_completed(fut_map):
                res = fut.result()
                ep_results.append(res)
                print(
                    f'  [{cand_name} {world_name} r{res["run"]+1}/{runs}] '
                    f'prog={res["progress_pct"]:.1f}% fell={res["fell"]} ok={res["success"]}',
                    flush=True,
                )
    ep_results.sort(key=lambda r: r['run'])
    n_succ = sum(1 for r in ep_results if r['success'])
    n_surv = sum(1 for r in ep_results if not r['fell'])
    return {
        'candidate': cand_name,
        'world': world_name,
        'runs': runs,
        'successes': n_succ,
        'success_rate_pct': 100.0 * n_succ / runs,
        'survived': n_surv,
        'survival_rate_pct': 100.0 * n_surv / runs,
        'mean_progress_pct': float(np.mean([r['progress_pct'] for r in ep_results])),
        'mean_tilt_deg': float(np.mean([r['mean_tilt_deg'] for r in ep_results])),
        'mean_torque_sat_pct': float(np.mean([r['torque_sat_pct'] for r in ep_results])),
        'episodes': ep_results,
    }


def main():
    parser = argparse.ArgumentParser(description='R3 report-only terrain parity suite')
    parser.add_argument('--runs', type=int, default=10)
    parser.add_argument('--workers', type=int, default=2)
    parser.add_argument('--out', default=DEFAULT_OUT_JSON)
    args = parser.parse_args()

    os.makedirs(TMP_R3_DIR, exist_ok=True)
    cone_urdf = build_cone_sphere_proxy_urdf(os.path.join(TMP_R3_DIR, 'hexa_rl_cone_sphere.urdf'))
    mu1_urdf = build_foot_mu_urdf(os.path.join(TMP_R3_DIR, 'hexa_rl_mu1.urdf'), mu=1.0)
    soft_sdfs = {
        w: build_soft_contact_sdf(w, os.path.join(TMP_R3_DIR, f'{w}_soft.sdf'), kp=100000.0, kd=50.0)
        for w in RUNGS
    }

    candidates = {}
    job_off = 100
    for cname, u_path, s_map in (
        ('cand_a_cone_sphere_proxy', cone_urdf, {}),
        ('cand_b_foot_mu_1p0', mu1_urdf, {}),
        ('cand_c_contact_kp1e5_kd50', '', soft_sdfs),
    ):
        candidates[cname] = {}
        for w in RUNGS:
            candidates[cname][w] = _run_candidate_rung(
                cname, w, args.runs, args.workers, job_off,
                urdf_path=u_path, world_sdf=s_map.get(w, ''),
            )
            job_off += args.runs

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, 'w', encoding='utf-8') as f:
        json.dump({'candidates': candidates}, f, indent=2)
    print(f'\nSaved R3 results to {args.out}', flush=True)


if __name__ == '__main__':
    main()

