#!/usr/bin/env python3
"""
friction_sensitivity.py — Report-only friction sensitivity evaluation (mu = 0.4, 0.8, 1.2).

Evaluates forward (0.15 m/s), pure yaw (0.40 rad/s), strafe (0.12 m/s), and backward (-0.12 m/s)
with 5 runs each per friction coefficient, without modifying the repo's default URDF or worlds.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import math
import os
import shutil
import signal
import subprocess
import sys
import time
from typing import Dict, List, Tuple
import numpy as np
import rclpy

TOOLS_DIR = os.path.dirname(os.path.abspath(__file__))
if TOOLS_DIR not in sys.path:
    sys.path.insert(0, TOOLS_DIR)

from build_hexa_rl_urdf import build_urdf
from sim2sim_eval import BENCHMARKS, EvalMonitorNode, analyze_window, spin_sim_seconds, wait_for_walk

DEFAULT_FLAT_SDF = os.path.abspath(os.path.join(TOOLS_DIR, '..', 'worlds', 'flat_policy.sdf'))
DEFAULT_OUT_JSON = os.path.abspath(
    os.path.join(TOOLS_DIR, '..', 'test', 'friction_sensitivity_results.json')
)
TMP_ROOT = '/tmp/zoe_fric_eval'
CONDITIONS = ['c2_fwd', 'c3_yaw', 'c4_strafe', 'c5_bwd']
ISAAC_REFS = {
    'c2_fwd': ('vx_body', +0.150, +0.152),
    'c3_yaw': ('wz_body', +0.400, +0.377),
    'c4_strafe': ('vy_body', +0.120, +0.114),
    'c5_bwd': ('vx_body', -0.120, -0.127),
}


def _collect_descendants(root_pid: int) -> List[int]:
    """Collect descendant PIDs via ps before terminating a process group."""
    try:
        out = subprocess.check_output(['ps', '-eo', 'pid=,ppid='], text=True)
    except Exception:
        return []
    children_map: Dict[int, List[int]] = {}
    for line in out.splitlines():
        parts = line.strip().split()
        if len(parts) == 2:
            p, pp = int(parts[0]), int(parts[1])
            children_map.setdefault(pp, []).append(p)
    desc = []
    stack = [root_pid]
    while stack:
        cur = stack.pop()
        for ch in children_map.get(cur, []):
            desc.append(ch)
            stack.append(ch)
    return desc


def stop_isolated_launch(proc: subprocess.Popen, runtime_dir: str) -> None:
    desc = _collect_descendants(proc.pid)
    try:
        pgid = os.getpgid(proc.pid)
        os.killpg(pgid, signal.SIGINT)
        proc.wait(timeout=5)
    except Exception:
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
            proc.wait(timeout=3)
        except Exception:
            pass
    for pid in desc + [proc.pid]:
        try:
            os.kill(pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        except Exception:
            pass
    shutil.rmtree(runtime_dir, ignore_errors=True)


def prepare_assets_for_mu(mu: float) -> Tuple[str, str]:
    """Generate temporary URDF and flat SDF with matching ground+foot friction `mu`."""
    os.makedirs(TMP_ROOT, exist_ok=True)
    tag = f'{mu:.2f}'.replace('.', 'p')
    urdf_path = os.path.join(TMP_ROOT, f'hexa_mu_{tag}.urdf')
    sdf_path = os.path.join(TMP_ROOT, f'flat_mu_{tag}.sdf')

    build_urdf(
        out_urdf_path=urdf_path,
        control_mode='effort',
        urdf_damping=1.6,
        foot_mu=mu,
        urdf_effort_limit=12.0,
    )
    with open(DEFAULT_FLAT_SDF, 'r', encoding='utf-8') as f:
        sdf_text = f.read()
    sdf_text = sdf_text.replace('<mu>1.0</mu>', f'<mu>{mu:.4g}</mu>')
    sdf_text = sdf_text.replace('<mu2>1.0</mu2>', f'<mu2>{mu:.4g}</mu2>')
    with open(sdf_path, 'w', encoding='utf-8') as f:
        f.write(sdf_text)
    return urdf_path, sdf_path


def _run_single_job(job: Tuple[int, float, str, int, float, str, str]) -> Dict:
    job_idx, mu, cond, run_idx, yaw0, urdf_path, sdf_path = job
    spec = BENCHMARKS[cond]
    tag = f'mu{mu:.2f}_{cond}_r{run_idx}_j{job_idx}'.replace('.', 'p')
    runtime_dir = f'/tmp/zoe_fric_rt_{tag}'
    domain_id = str(25 + (job_idx % 75))
    os.environ['ROS_DOMAIN_ID'] = domain_id
    os.environ['IGN_PARTITION'] = f'zoe_fric_{tag}'

    last_exc = None
    for attempt in range(3):
        launch_cmd = [
            'ros2', 'launch', 'zoe_policy_sim', 'gz_policy.launch.py',
            'gui:=false', 'headless:=true', 'run_policy:=true', 'control_mode:=effort',
            'sim:=true', 'delay:=0', 'stand_ramp_sec:=1.5',
            f'spawn_yaw:={yaw0:.6f}', f'world:={sdf_path}', f'urdf_path:={urdf_path}',
            f'runtime_dir:={runtime_dir}',
        ]
        log_path = os.path.join(TMP_ROOT, f'launch_{tag}.log')
        log_f = open(log_path, 'w', encoding='utf-8')
        proc = subprocess.Popen(launch_cmd, preexec_fn=os.setsid, stdout=log_f, stderr=subprocess.STDOUT)
        try:
            rclpy.init()
            node = EvalMonitorNode()
            node.set_parameters([rclpy.parameter.Parameter('use_sim_time', rclpy.Parameter.Type.BOOL, True)])
            node.cmd_vec = (0.0, 0.0, 0.0)
            wait_for_walk(node, wall_timeout_s=45.0)
            node.odom_samples.clear()
            t0 = node._now_sec()
            node.cmd_vec = spec['cmd']
            spin_sim_seconds(node, spec['dur'], wall_timeout_s=max(120.0, spec['dur'] * 8.0))
            t_end = t0 + spec['dur']
            res = analyze_window(node.odom_samples, t_end - spec['window'], t_end, node.saw_fault)
            res.update({'mu': mu, 'condition': cond, 'run': run_idx, 'spawn_yaw_deg': float(math.degrees(yaw0))})
            return res
        except Exception as exc:
            last_exc = exc
        finally:
            try:
                rclpy.shutdown()
            except Exception:
                pass
            stop_isolated_launch(proc, runtime_dir)
            log_f.close()
            time.sleep(0.3)
    raise RuntimeError(f'Job {tag} failed after 3 attempts: {last_exc}')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--mus', type=str, default='0.4,0.8,1.2')
    parser.add_argument('--runs', type=int, default=5)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--out', type=str, default=DEFAULT_OUT_JSON)
    args = parser.parse_args()

    mus = [float(x.strip()) for x in args.mus.split(',') if x.strip()]
    yaws = np.linspace(-math.pi, math.pi, args.runs, endpoint=False) if args.runs > 1 else np.array([0.0])

    jobs = []
    job_idx = 0
    for mu in mus:
        urdf_path, sdf_path = prepare_assets_for_mu(mu)
        for cond in CONDITIONS:
            for r_idx, yaw0 in enumerate(yaws):
                jobs.append((job_idx, mu, cond, r_idx, float(yaw0), urdf_path, sdf_path))
                job_idx += 1

    print(f'[friction_sensitivity] Running {len(jobs)} episodes with {args.workers} worker(s)...', flush=True)
    raw_results: List[Dict] = []
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        fut_map = {ex.submit(_run_single_job, j): j for j in jobs}
        for fut in as_completed(fut_map):
            res = fut.result()
            raw_results.append(res)
            print(
                f'  [mu={res["mu"]:.1f} {res["condition"]:9s} r{res["run"]+1}/{args.runs}] '
                f'vx={res["vx_body"]:+.3f} vy={res["vy_body"]:+.3f} wz={res["wz_body"]:+.3f} '
                f'h={res["mean_height"]:.4f}m tilt={res["max_tilt_deg"]:.2f}° fell={res["fell"]} '
                f'({len(raw_results)}/{len(jobs)})',
                flush=True,
            )

    # Aggregate table
    summaries = {}
    for mu in mus:
        mu_key = f'{mu:.1f}'
        summaries[mu_key] = {}
        for cond in CONDITIONS:
            rows = sorted([r for r in raw_results if abs(r['mu'] - mu) < 1e-6 and r['condition'] == cond], key=lambda x: x['run'])
            metric_key, cmd_val, isaac_val = ISAAC_REFS[cond]
            vals = [r[metric_key] for r in rows]
            falls = sum(1 for r in rows if r['fell'])
            mean_val = float(np.mean(vals))
            track_pct = 100.0 * mean_val / isaac_val
            summaries[mu_key][cond] = {
                'runs': len(rows),
                'falls': falls,
                'mean_metric': mean_val,
                'std_metric': float(np.std(vals)),
                'track_vs_isaac_pct': track_pct,
                'mean_height_m': float(np.mean([r['mean_height'] for r in rows])),
                'max_tilt_deg': float(np.max([r['max_tilt_deg'] for r in rows])),
                'per_run': rows,
            }

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, 'w', encoding='utf-8') as f:
        json.dump({'mus': mus, 'runs_per_condition': args.runs, 'summaries': summaries}, f, indent=2)

    print('\n=== FRICTION SENSITIVITY SUMMARY (REPORT-ONLY) ===')
    print(f'{"mu":>4s} | {"Cond":9s} | {"Runs":>4s} | {"Falls":>5s} | {"Mean":>8s} | {"vs Isaac":>8s} | {"h (m)":>7s} | {"MaxTilt":>7s}')
    print('-' * 72)
    for mu in mus:
        for cond in CONDITIONS:
            s = summaries[f'{mu:.1f}'][cond]
            print(
                f'{mu:4.1f} | {cond:9s} | {s["runs"]:4d} | {s["falls"]:5d} | {s["mean_metric"]:+8.4f} | '
                f'{s["track_vs_isaac_pct"]:7.1f}% | {s["mean_height_m"]:7.4f} | {s["max_tilt_deg"]:6.2f}°'
            )


if __name__ == '__main__':
    main()

