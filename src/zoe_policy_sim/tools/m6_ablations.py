#!/usr/bin/env python3
"""
m6_ablations.py — Separate, labelled non-baseline M6 ablations on `steps_up_2cm` (10 runs each).

NEVER modifies baseline repo files (`hexa_rl.urdf` or `controllers_effort.yaml`).
Writes temporary URDF/YAML files to `/tmp/zoe_m6_ablations/` and evaluates via `terrain_eval.py`:
  - Ablation A1 (`foot_sphere_20mm`): Replaces 6 `NFOOT{1..6}_tip_collision` 10 mm spheres with
    20 mm radius spheres shifted inward along `r_tip` so the outer surface preserves the exact foot-tip
    point (`mu=mu2=0.5`, `restitution=0.0`, `collide_bitmask=0x02`).
  - Ablation A2 (`foot_tibia_shank`): Keeps the 10 mm tip sphere AND adds a `radius=0.01 m` tibia
    shank cylinder spanning from proximal joint origin toward `r_center` with matching `<gazebo>` surface
    properties (`mu=mu2=0.5`, `restitution=0.0`, `collide_bitmask=0x02`) to test shin-edge snag/ride-up.
  - Ablation B (`torque_clamp_5nm`): Raises `ZoePDController.effort_limit` from `2.5 Nm` to `5.0 Nm`
    (with baseline `hexa_rl.urdf` unmodified).

Note on raw STL mesh collision: Testing full 5,810-triangle `NFOOT{1..6}.stl` collision meshes
in DARTsim at 2,000 Hz (`0.5 ms` step) ran at ~0.019x RTF (0.155 s sim time in 8 s wall time),
causing episodes to time out during the 1.5 s STAND ramp (~3 h for 10 runs).
"""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import math
import os
import sys
import xml.etree.ElementTree as ET
import numpy as np
import yaml

TOOLS_DIR = os.path.dirname(os.path.abspath(__file__))
PKG_ROOT = os.path.abspath(os.path.join(TOOLS_DIR, '..'))
if TOOLS_DIR not in sys.path:
    sys.path.insert(0, TOOLS_DIR)
if PKG_ROOT not in sys.path:
    sys.path.insert(0, PKG_ROOT)

from build_hexa_rl_urdf import mat_to_rpy
from make_terrain_world import WORLDS_DIR
from terrain_eval import _run_terrain_episode
from zoe_policy_sim.foot_kinematics import FOOT_TIP_LOCAL_VECTORS_M

BASELINE_URDF = os.path.join(PKG_ROOT, 'urdf', 'hexa_rl.urdf')
BASELINE_CTRL_YAML = os.path.join(PKG_ROOT, 'config', 'controllers_effort.yaml')
BASELINE_H_LOC_JSON = os.path.join(PKG_ROOT, 'test', 'terrain_eval_results.json')
BASELINE_H_FP_JSON = os.path.join(PKG_ROOT, 'test', 'terrain_eval_foot_plane_results.json')
DEFAULT_OUT_JSON = os.path.join(PKG_ROOT, 'test', 'm6_ablations_steps_up_2cm.json')
TMP_ABL_DIR = '/tmp/zoe_m6_ablations'


def _fmt(vals) -> str:
    return ' '.join(f'{float(v):.12g}' for v in vals)


def _rot_z_to_vec(u: np.ndarray) -> np.ndarray:
    """Return 3x3 rotation matrix mapping local +Z axis onto unit vector `u`."""
    u = np.asarray(u, dtype=np.float64)
    u = u / np.linalg.norm(u)
    z = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    c = float(np.dot(z, u))
    if c > 1.0 - 1e-12:
        return np.eye(3, dtype=np.float64)
    if c < -1.0 + 1e-12:
        return np.diag([1.0, -1.0, -1.0])
    v = np.cross(z, u)
    vx = np.array([
        [0.0, -v[2], v[1]],
        [v[2], 0.0, -v[0]],
        [-v[1], v[0], 0.0],
    ], dtype=np.float64)
    return np.eye(3, dtype=np.float64) + vx + (vx @ vx) / (1.0 + c)


def build_sphere_20mm_urdf(out_path: str, radius: float = 0.020) -> str:
    """Create temporary URDF with 20 mm radius foot spheres preserving exact foot-tip coordinates."""
    tree = ET.parse(BASELINE_URDF)
    root = tree.getroot()
    for leg in range(1, 7):
        fname = f'NFOOT{leg}'
        r_tip = FOOT_TIP_LOCAL_VECTORS_M[fname]
        r_center = r_tip * (1.0 - radius / float(np.linalg.norm(r_tip)))
        link = root.find(f"link[@name='{fname}']")
        col = link.find(f"collision[@name='{fname}_tip_collision']")
        col.find('origin').attrib['xyz'] = _fmt(r_center)
        col.find('geometry/sphere').attrib['radius'] = f'{radius:.6g}'
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    ET.indent(tree, space='  ')
    tree.write(out_path, encoding='utf-8', xml_declaration=True)
    return out_path


def build_tibia_shank_urdf(out_path: str, shank_radius: float = 0.010) -> str:
    """Create temporary URDF keeping 10 mm tip sphere AND adding tibia shank cylinder along `r_tip`."""
    tree = ET.parse(BASELINE_URDF)
    root = tree.getroot()
    for leg in range(1, 7):
        fname = f'NFOOT{leg}'
        r_tip = FOOT_TIP_LOCAL_VECTORS_M[fname]
        tip_norm = float(np.linalg.norm(r_tip))
        u = r_tip / tip_norm
        r_center = r_tip * (1.0 - 0.010 / tip_norm)
        cyl_len = max(0.02, tip_norm - 0.020)
        cyl_mid = 0.5 * r_center
        rpy = mat_to_rpy(_rot_z_to_vec(u))

        link = root.find(f"link[@name='{fname}']")
        col_s = ET.SubElement(link, 'collision', {'name': f'{fname}_shank_collision'})
        ET.SubElement(col_s, 'origin', {'xyz': _fmt(cyl_mid), 'rpy': _fmt(rpy)})
        geom_s = ET.SubElement(col_s, 'geometry')
        ET.SubElement(geom_s, 'cylinder', {'radius': f'{shank_radius:.6g}', 'length': f'{cyl_len:.6f}'})

        gz_foot = root.find(f"gazebo[@reference='{fname}']")
        col_g = ET.SubElement(gz_foot, 'collision', {'name': f'{fname}_shank_collision'})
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


def build_torque_5nm_yaml(out_path: str) -> str:
    """Create a temporary controller YAML with effort_limit=5.0 Nm (baseline URDF unchanged)."""
    with open(BASELINE_CTRL_YAML, 'r', encoding='utf-8') as f:
        cfg = yaml.safe_load(f)
    cfg['zoe_pd_controller']['ros__parameters']['effort_limit'] = 5.0
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, 'w', encoding='utf-8') as f:
        yaml.safe_dump(cfg, f, sort_keys=False)
    return out_path


def _run_ablation(
    label: str,
    runs: int,
    workers: int,
    job_offset: int,
    urdf_path: str = '',
    controllers_yaml: str = '',
    effort_limit_nm: float = 2.5,
) -> dict:
    meta_path = os.path.join(WORLDS_DIR, 'steps_up_2cm.meta.json')
    with open(meta_path, 'r', encoding='utf-8') as f:
        meta = json.load(f)

    y_offsets = np.linspace(-0.06, 0.06, runs) if runs > 1 else np.array([0.0])
    yaw_offsets = np.linspace(-3.0, 3.0, runs) if runs > 1 else np.array([0.0])
    opts = {
        'height_metric': 'h_foot_plane',
        'no_video': True,
        'urdf_path': urdf_path,
        'controllers_yaml': controllers_yaml,
        'effort_limit_nm': effort_limit_nm,
    }

    print(
        f'\n=== Running NON-BASELINE Ablation [{label}] on steps_up_2cm ({runs} runs, {workers} workers) ===',
        flush=True,
    )
    jobs = []
    for r in range(runs):
        y_off = float(y_offsets[r])
        yaw_deg = float(yaw_offsets[(r * 3) % runs])
        jobs.append((job_offset + r, 'steps_up_2cm', r, y_off, yaw_deg, '', meta, opts))

    per_run = []
    with ProcessPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(_run_terrain_episode, j) for j in jobs]
        for fut in as_completed(futs):
            res = fut.result()
            res['ablation'] = label
            per_run.append(res)
            print(
                f'  [{label} r{res["run"]+1}/{runs}] '
                f'disp={res["net_disp_m"]:+.2f}/{res["D_cmd_m"]:.2f}m ({res["progress_pct"]:5.1f}%) | '
                f'h_loc={res["min_h_local_m"]:.3f}m h_fp={res["min_h_foot_plane_m"]:.3f}m '
                f'tilt={res["mean_tilt_deg"]:4.1f}°/{res["max_tilt_deg"]:4.1f}° | '
                f'sat={res["torque_sat_pct"]:4.1f}% | ok_fp={res["success"]} fell={res["fell"]}',
                flush=True,
            )

    per_run.sort(key=lambda x: x['run'])
    n_ok_fp = sum(1 for r in per_run if r['success'])
    n_surv_fp = sum(1 for r in per_run if not r['fell'])
    n_surv_loc_posthoc = sum(
        1 for r in per_run if (not r['flag_tilt50']) and (not r['flag_fault']) and (not r['flag_h_local'])
    )
    n_ok_loc_posthoc = sum(
        1 for r in per_run
        if (not r['flag_tilt50']) and (not r['flag_fault']) and (not r['flag_h_local']) and (r['progress_pct'] >= 70.0)
    )
    return {
        'ablation': label,
        'world': 'steps_up_2cm',
        'runs': runs,
        'urdf_override': urdf_path or 'baseline',
        'controllers_yaml_override': controllers_yaml or 'baseline',
        'effort_limit_nm': effort_limit_nm,
        'h_foot_plane_success_pct': 100.0 * n_ok_fp / runs,
        'h_foot_plane_survival_pct': 100.0 * n_surv_fp / runs,
        'h_local_posthoc_success_pct': 100.0 * n_ok_loc_posthoc / runs,
        'h_local_posthoc_survival_pct': 100.0 * n_surv_loc_posthoc / runs,
        'mean_progress_pct': float(np.mean([r['progress_pct'] for r in per_run])),
        'mean_tilt_deg': float(np.mean([r['mean_tilt_deg'] for r in per_run])),
        'max_tilt_deg': float(np.max([r['max_tilt_deg'] for r in per_run])),
        'mean_torque_sat_pct': float(np.mean([r['torque_sat_pct'] for r in per_run])),
        'per_run': per_run,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--runs', type=int, default=10)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--out', type=str, default=DEFAULT_OUT_JSON)
    args = parser.parse_args()

    os.makedirs(TMP_ABL_DIR, exist_ok=True)
    sph20_urdf = build_sphere_20mm_urdf(os.path.join(TMP_ABL_DIR, 'hexa_rl_sphere_20mm.urdf'))
    shank_urdf = build_tibia_shank_urdf(os.path.join(TMP_ABL_DIR, 'hexa_rl_tibia_shank.urdf'))
    torque_yaml = build_torque_5nm_yaml(os.path.join(TMP_ABL_DIR, 'controllers_effort_5nm.yaml'))

    baseline_ref = {}
    if os.path.isfile(BASELINE_H_LOC_JSON):
        with open(BASELINE_H_LOC_JSON, 'r', encoding='utf-8') as f:
            s_loc = json.load(f)['summaries'].get('steps_up_2cm', {})
        baseline_ref['h_local'] = {
            k: s_loc[k] for k in ('success_pct', 'survival_pct', 'mean_progress_pct', 'mean_tilt_deg', 'mean_torque_sat_pct')
            if k in s_loc
        }
    if os.path.isfile(BASELINE_H_FP_JSON):
        with open(BASELINE_H_FP_JSON, 'r', encoding='utf-8') as f:
            s_fp = json.load(f)['summaries'].get('steps_up_2cm', {})
        baseline_ref['h_foot_plane'] = {
            k: s_fp[k] for k in ('success_pct', 'survival_pct', 'mean_progress_pct', 'mean_tilt_deg', 'mean_torque_sat_pct')
            if k in s_fp
        }

    res_sph20 = _run_ablation(
        label='foot_sphere_20mm',
        runs=args.runs,
        workers=args.workers,
        job_offset=200,
        urdf_path=sph20_urdf,
        effort_limit_nm=2.5,
    )
    res_shank = _run_ablation(
        label='foot_tibia_shank',
        runs=args.runs,
        workers=args.workers,
        job_offset=230,
        urdf_path=shank_urdf,
        effort_limit_nm=2.5,
    )
    res_torque = _run_ablation(
        label='torque_clamp_5nm',
        runs=args.runs,
        workers=args.workers,
        job_offset=260,
        controllers_yaml=torque_yaml,
        effort_limit_nm=5.0,
    )

    out = {
        'note': (
            'NON-BASELINE ABLATIONS on steps_up_2cm only; baseline repo parameters remain unmodified. '
            'Full 5,810-tri NFOOT STL mesh collision ran at 0.019x RTF (0.155 s in 8 s wall) in DART and timed out in STAND.'
        ),
        'raw_stl_mesh_ablation': {
            'status': 'INFEASIBLE_TIMEOUT_IN_STAND',
            'measured_rtf': 0.019,
            'detail': '6 x NFOOT{1..6}.stl (~5,810 tris each) at 2,000 Hz DART step advanced 0.155 s in 8 s wall time.',
        },
        'baseline_steps_up_2cm': baseline_ref,
        'ablations': {
            'foot_sphere_20mm': res_sph20,
            'foot_tibia_shank': res_shank,
            'torque_clamp_5nm': res_torque,
        },
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, 'w', encoding='utf-8') as f:
        json.dump(out, f, indent=2)
    print(f'\n[m6_ablations] Saved {args.out}')


if __name__ == '__main__':
    main()
