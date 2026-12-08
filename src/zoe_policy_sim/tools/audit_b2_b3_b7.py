#!/usr/bin/env python3
"""
audit_b2_b3_b7.py — Readiness Audit Benchmarks B2 (Repro), B3 (Sensitivity), and B7 (HW Sensors).

Runs completely isolated headless Ignition Gazebo episodes using unique ROS_DOMAIN_ID,
IGN_PARTITION, runtime_dir, and FastDDS UDPv4-only config. Zero baseline files modified.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import math
import os
import signal
import subprocess
import sys
import time
from typing import Dict, List, Optional, Tuple
import xml.etree.ElementTree as ET
import numpy as np
import rclpy
from rclpy.node import Node
from nav_msgs.msg import Odometry
from sensor_msgs.msg import Imu, JointState
from std_msgs.msg import Float64MultiArray

TOOLS_DIR = os.path.dirname(os.path.abspath(__file__))
PKG_ROOT = os.path.abspath(os.path.join(TOOLS_DIR, '..'))
if TOOLS_DIR not in sys.path:
    sys.path.insert(0, TOOLS_DIR)

from build_hexa_rl_urdf import build_urdf
from friction_sensitivity import ISAAC_REFS, stop_isolated_launch
from sim2sim_eval import BENCHMARKS, EvalMonitorNode, analyze_window, spin_sim_seconds, wait_for_walk
from zoe_policy_sim.contract import EXPECTED_JOINT_ORDER

DEFAULT_URDF = os.path.join(PKG_ROOT, 'urdf', 'hexa_rl.urdf')
DEFAULT_FLAT_SDF = os.path.join(PKG_ROOT, 'worlds', 'flat_policy.sdf')
FASTDDS_UDP_XML = os.path.join(PKG_ROOT, 'config', 'fastdds_udp_only.xml')
DEFAULT_STAND = [0.0] * 12 + [-math.pi / 2.0] * 6
TMP_ROOT = '/tmp/zoe_audit_b237'

B3_CONDITIONS = ['c2_fwd', 'c3_yaw', 'c4_strafe', 'c5_bwd']
ALL_S4_CONDITIONS = ['c1_zero', 'c2_fwd', 'c3_yaw', 'c4_strafe', 'c5_bwd', 'stand30']


def _run_s2_stand_episode(idx: int, spawn_yaw: float, duration: float = 30.0) -> Dict:
    tag = f'b2_s2_r{idx}'
    runtime_dir = os.path.join(TMP_ROOT, f'rt_{tag}')
    log_path = os.path.join(TMP_ROOT, f'{tag}.log')
    os.makedirs(TMP_ROOT, exist_ok=True)
    os.environ['ROS_DOMAIN_ID'] = str(40 + idx)
    os.environ['IGN_PARTITION'] = f'zoe_{tag}'
    os.environ['FASTRTPS_DEFAULT_PROFILES_FILE'] = FASTDDS_UDP_XML

    def q_tilt(qx, qy, qz, qw):
        n = math.sqrt(qx * qx + qy * qy + qz * qz + qw * qw)
        if n < 1e-6:
            return 0.0
        x, y = qx / n, qy / n
        return math.degrees(math.acos(max(-1.0, min(1.0, 1.0 - 2.0 * (x * x + y * y)))))

    for attempt in range(3):
        log_f = open(log_path, 'w', encoding='utf-8')
        proc = subprocess.Popen(
            [
                'ros2', 'launch', 'zoe_policy_sim', 'gz_policy.launch.py',
                'gui:=false', 'headless:=true', 'run_policy:=false', 'control_mode:=effort',
                f'spawn_yaw:{spawn_yaw:.6f}'.replace(':', ':='),
                f'runtime_dir:={runtime_dir}',
            ],
            preexec_fn=os.setsid, stdout=log_f, stderr=subprocess.STDOUT,
        )
        try:
            rclpy.init()
            node = Node(f'b2_stand_mon_{idx}')
            node.set_parameters([rclpy.parameter.Parameter('use_sim_time', rclpy.Parameter.Type.BOOL, True)])
            pub = node.create_publisher(Float64MultiArray, '/zoe_pd_controller/commands', 10)
            st = {
                'start': None, 'elapsed': 0.0, 'js_ready': False,
                'h': [], 'tilt': [], 'sag': [], 'vrms': [], 'eff': [],
            }

            def on_odom(m: Odometry):
                if st['start'] is None:
                    return
                st['h'].append(float(m.pose.pose.position.z))
                q = m.pose.pose.orientation
                st['tilt'].append(q_tilt(q.x, q.y, q.z, q.w))

            def on_js(m: JointState):
                if len(m.name) < 18:
                    return
                pmap = dict(zip(m.name, m.position))
                if not all(j in pmap for j in EXPECTED_JOINT_ORDER):
                    return
                st['js_ready'] = True
                if st['start'] is None:
                    return
                vmap = dict(zip(m.name, m.velocity)) if m.velocity else {}
                emap = dict(zip(m.name, m.effort)) if m.effort else {}
                q = np.array([pmap[j] for j in EXPECTED_JOINT_ORDER])
                dq = np.array([vmap.get(j, 0.0) for j in EXPECTED_JOINT_ORDER])
                tau = np.array([emap.get(j, 0.0) for j in EXPECTED_JOINT_ORDER])
                st['sag'].append(np.degrees(q - np.array(DEFAULT_STAND)))
                st['vrms'].append(float(np.sqrt(np.mean(dq ** 2))))
                st['eff'].append(tau)

            def on_tick():
                msg = Float64MultiArray()
                msg.data = list(DEFAULT_STAND)
                pub.publish(msg)
                now = node.get_clock().now().nanoseconds * 1e-9
                if now <= 0.0:
                    return
                if st['start'] is None and st['js_ready']:
                    st['start'] = now
                if st['start'] is not None:
                    st['elapsed'] = now - st['start']

            node.create_subscription(Odometry, '/odom', on_odom, 20)
            node.create_subscription(JointState, '/joint_states', on_js, 20)
            node.create_timer(0.02, on_tick)

            t0 = time.monotonic()
            while rclpy.ok() and st['elapsed'] < duration:
                rclpy.spin_once(node, timeout_sec=0.02)
                if (time.monotonic() - t0) > 150.0:
                    raise RuntimeError(f'S2 stand timeout elapsed={st["elapsed"]:.2f}s')

            h = np.array(st['h'])
            sag = np.array(st['sag'])
            n0 = max(1, int(0.2 * len(h)))
            n_js0 = max(1, int(0.2 * len(sag)))
            mean_h = float(np.mean(h[n0:]))
            min_h = float(np.min(h[n0:]))
            max_tilt = float(np.max(st['tilt']))
            mean_sag = np.mean(sag[n_js0:], axis=0)
            vrms_settled = float(np.mean(st['vrms'][n_js0:]))
            return {
                'run': idx,
                'spawn_yaw_deg': float(math.degrees(spawn_yaw)),
                'mean_height_m': mean_h,
                'min_height_m': min_h,
                'max_tilt_deg': max_tilt,
                'max_abs_sag_deg': float(np.max(np.abs(mean_sag))),
                'mean_thigh_sag_deg': float(np.mean(mean_sag[6:12])),
                'mean_foot_sag_deg': float(np.mean(mean_sag[12:18])),
                'vel_rms_rad_s': vrms_settled,
                'passed': bool(abs(mean_h - 0.142) <= 0.010 and max_tilt < 5.0),
            }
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
    raise RuntimeError(f'S2 run {idx} failed: {last_exc}')


def _run_policy_job(job: Dict) -> Dict:
    job_idx = int(job['job_idx'])
    cond = str(job['cond'])
    spec = BENCHMARKS[cond]
    tag = str(job['tag'])
    runtime_dir = os.path.join(TMP_ROOT, f'rt_{tag}')
    log_path = os.path.join(TMP_ROOT, f'{tag}.log')
    os.makedirs(TMP_ROOT, exist_ok=True)
    os.environ['ROS_DOMAIN_ID'] = str(20 + (job_idx % 75))
    os.environ['IGN_PARTITION'] = f'zoe_{tag}'
    os.environ['FASTRTPS_DEFAULT_PROFILES_FILE'] = FASTDDS_UDP_XML

    last_exc = None
    for attempt in range(3):
        launch_cmd = [
            'ros2', 'launch', 'zoe_policy_sim', 'gz_policy.launch.py',
            'gui:=false', 'headless:=true', 'run_policy:=true', 'control_mode:=effort',
            'sim:=true', 'stand_ramp_sec:=1.5',
            f'delay:={int(job.get("delay", 0))}',
            f'spawn_yaw:={float(job["spawn_yaw"]):.6f}',
            f'rng_seed:={int(job.get("seed", 0))}',
            f'obs_noise_scale:={float(job.get("obs_noise_scale", 0.0)):.6g}',
            f'hw_sensor_mode:={"true" if job.get("hw_sensor_mode", False) else "false"}',
            f'urdf_path:={job.get("urdf_path", DEFAULT_URDF)}',
            f'world:={job.get("world", DEFAULT_FLAT_SDF)}',
            f'runtime_dir:={runtime_dir}',
        ]
        if job.get('hw_sensor_cfg_json'):
            launch_cmd.append(f'hw_sensor_cfg_json:={job["hw_sensor_cfg_json"]}')

        log_f = open(log_path, 'w', encoding='utf-8')
        proc = subprocess.Popen(launch_cmd, preexec_fn=os.setsid, stdout=log_f, stderr=subprocess.STDOUT)
        try:
            rclpy.init()
            node = EvalMonitorNode()
            node.set_parameters([rclpy.parameter.Parameter('use_sim_time', rclpy.Parameter.Type.BOOL, True)])
            node.cmd_vec = (0.0, 0.0, 0.0)
            wait_for_walk(node, wall_timeout_s=50.0)
            node.odom_samples.clear()
            t0 = node._now_sec()
            node.cmd_vec = spec['cmd']
            spin_sim_seconds(node, spec['dur'], wall_timeout_s=max(120.0, spec['dur'] * 8.0))
            t_end = t0 + spec['dur']
            res = analyze_window(node.odom_samples, t_end - spec['window'], t_end, node.saw_fault)
            res['saw_fault'] = bool(node.saw_fault)
            res['last_mode'] = node.mode
            res.update({
                'condition': cond,
                'run': int(job['run_idx']),
                'spawn_yaw_deg': float(math.degrees(job['spawn_yaw'])),
                'seed': int(job.get('seed', 0)),
                'factor': job.get('factor', ''),
                'level': job.get('level', ''),
            })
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
            time.sleep(0.25)
    raise RuntimeError(f'Job {tag} failed after 3 attempts: {last_exc}')


def build_scaled_mass_urdf(total_mass_kg: float) -> str:
    os.makedirs(TMP_ROOT, exist_ok=True)
    scale = float(total_mass_kg) / 5.000000
    tree = ET.parse(DEFAULT_URDF)
    root = tree.getroot()
    m_sum = 0.0
    for link in root.findall('link'):
        iner = link.find('inertial')
        if iner is None:
            continue
        m_el = iner.find('mass')
        new_m = float(m_el.attrib['value']) * scale
        m_el.attrib['value'] = f'{new_m:.12g}'
        m_sum += new_m
        i_el = iner.find('inertia')
        for attr in ('ixx', 'iyy', 'izz', 'ixy', 'iyz', 'ixz'):
            if attr in i_el.attrib:
                i_el.attrib[attr] = f'{float(i_el.attrib[attr]) * scale:.12g}'
    if abs(m_sum - total_mass_kg) > 0.01:
        raise ValueError(f'Mass scale check failed: {m_sum:.4f} vs {total_mass_kg}')
    out_path = os.path.join(TMP_ROOT, f'hexa_mass_{str(total_mass_kg).replace(".", "p")}.urdf')
    tree.write(out_path, encoding='utf-8', xml_declaration=True)
    return out_path


def aggregate_s4(rows: List[Dict], cond: str) -> Dict:
    spec = BENCHMARKS[cond]
    falls = sum(1 for r in rows if r['fell'])
    s = {
        'condition': cond,
        'runs': len(rows),
        'falls': falls,
        'mean_vx': float(np.mean([r['vx_body'] for r in rows])),
        'std_vx': float(np.std([r['vx_body'] for r in rows])),
        'mean_vy': float(np.mean([r['vy_body'] for r in rows])),
        'std_vy': float(np.std([r['vy_body'] for r in rows])),
        'mean_wz': float(np.mean([r['wz_body'] for r in rows])),
        'std_wz': float(np.std([r['wz_body'] for r in rows])),
        'mean_height': float(np.mean([r['mean_height'] for r in rows])),
        'max_tilt_deg': float(np.max([r['max_tilt_deg'] for r in rows])),
        'mean_drift_m': float(np.mean([r['world_drift_m'] for r in rows])),
        'per_run': sorted(rows, key=lambda x: x['run']),
    }
    if cond == 'c1_zero':
        s['passed'] = (falls == 0) and (abs(s['mean_height'] - 0.142) <= 0.015) and (s['max_tilt_deg'] < 15.0)
    elif cond == 'stand30':
        s['passed'] = (falls == 0) and (abs(s['mean_height'] - 0.142) <= 0.010) and (s['max_tilt_deg'] < 5.0)
    elif cond == 'c2_fwd':
        n_ok = sum(1 for r in rows if (not r['fell']) and (r['vx_body'] >= spec['thresh']))
        s['runs_passing'] = n_ok
        s['passed'] = (falls == 0) and (n_ok >= max(1, int(math.ceil(0.8 * len(rows)))))
    elif cond == 'c3_yaw':
        n_ok = sum(1 for r in rows if (not r['fell']) and (r['wz_body'] >= spec['thresh']))
        s['runs_passing'] = n_ok
        s['passed'] = (falls == 0) and (n_ok >= max(1, int(math.ceil(0.8 * len(rows)))))
    elif cond == 'c4_strafe':
        n_ok = sum(1 for r in rows if (not r['fell']) and (r['vy_body'] >= spec['thresh']))
        s['runs_passing'] = n_ok
        s['passed'] = (falls == 0) and (n_ok >= max(1, int(math.ceil(0.8 * len(rows)))))
    elif cond == 'c5_bwd':
        n_ok = sum(1 for r in rows if (not r['fell']) and (r['vx_body'] <= spec['thresh']))
        s['runs_passing'] = n_ok
        s['passed'] = (falls == 0) and (n_ok >= max(1, int(math.ceil(0.8 * len(rows)))))
    return s


def run_b2(workers: int, out_json: str) -> None:
    print('=== B2 REPRODUCTION: S2 (5 new random yaws) + S4 (5 runs/cond, new seeds & yaws) ===', flush=True)
    rng_s2 = np.random.default_rng(20261208)
    s2_yaws = [float(y) for y in rng_s2.uniform(-math.pi, math.pi, size=5)]
    s2_runs = []
    with ProcessPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(_run_s2_stand_episode, i, s2_yaws[i], 30.0) for i in range(5)]
        for fut in as_completed(futs):
            r = fut.result()
            s2_runs.append(r)
            print(f'  [B2 S2 r{r["run"]+1}/5 yaw={r["spawn_yaw_deg"]:+6.1f}°] h={r["mean_height_m"]:.4f}m tilt={r["max_tilt_deg"]:.3f}° vrms={r["vel_rms_rad_s"]:.5f} pass={r["passed"]}', flush=True)
    s2_runs.sort(key=lambda x: x['run'])

    rng_s4 = np.random.default_rng(20261209)
    jobs = []
    j = 0
    for c in ALL_S4_CONDITIONS:
        n = 1 if c == 'stand30' else 5
        for r_idx in range(n):
            yaw = float(rng_s4.uniform(-math.pi, math.pi))
            seed = 202600 + j
            jobs.append({
                'job_idx': j, 'cond': c, 'run_idx': r_idx,
                'spawn_yaw': yaw, 'seed': seed, 'tag': f'b2_{c}_r{r_idx}',
            })
            j += 1

    raw = []
    with ProcessPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(_run_policy_job, jb) for jb in jobs]
        for fut in as_completed(futs):
            r = fut.result()
            raw.append(r)
            print(
                f'  [B2 S4 {r["condition"]:9s} r{r["run"]+1}] yaw={r["spawn_yaw_deg"]:+6.1f}° '
                f'vx={r["vx_body"]:+.3f} vy={r["vy_body"]:+.3f} wz={r["wz_body"]:+.3f} '
                f'h={r["mean_height"]:.4f}m tilt={r["max_tilt_deg"]:.2f}° fell={r["fell"]} ({len(raw)}/{len(jobs)})',
                flush=True,
            )

    committed = json.load(open(os.path.join(PKG_ROOT, 'test', 'sim2sim_eval_results.json'), encoding='utf-8'))['summaries']
    s4_summary = {}
    for c in ALL_S4_CONDITIONS:
        rows = [r for r in raw if r['condition'] == c]
        s = aggregate_s4(rows, c)
        ref = committed[c]
        if c == 'c2_fwd' or c == 'c5_bwd':
            pct_diff = 100.0 * (s['mean_vx'] - ref['mean_vx']) / abs(ref['mean_vx'])
        elif c == 'c3_yaw':
            pct_diff = 100.0 * (s['mean_wz'] - ref['mean_wz']) / abs(ref['mean_wz'])
        elif c == 'c4_strafe':
            pct_diff = 100.0 * (s['mean_vy'] - ref['mean_vy']) / abs(ref['mean_vy'])
        else:
            pct_diff = 100.0 * (s['mean_height'] - ref['mean_height']) / abs(ref['mean_height'])
        s['diff_vs_committed_pct'] = pct_diff
        s['exceeds_15pct'] = bool(abs(pct_diff) > 15.0)
        s4_summary[c] = s

    out = {
        's2': {
            'runs': s2_runs,
            'mean_height_m': float(np.mean([r['mean_height_m'] for r in s2_runs])),
            'max_tilt_deg': float(np.max([r['max_tilt_deg'] for r in s2_runs])),
            'mean_vel_rms': float(np.mean([r['vel_rms_rad_s'] for r in s2_runs])),
            'passed': all(r['passed'] for r in s2_runs),
            'committed_ref': {'mean_height_m': 0.1426, 'max_tilt_deg': 0.028},
        },
        's4': {
            'all_passed': all(v['passed'] for v in s4_summary.values()),
            'summaries': s4_summary,
        },
    }
    with open(out_json, 'w', encoding='utf-8') as f:
        json.dump(out, f, indent=2)
    print(f'[B2] Saved {out_json}', flush=True)


def run_b3(workers: int, out_json: str, resume: bool = False) -> None:
    os.makedirs(TMP_ROOT, exist_ok=True)
    yaws = [float(y) for y in np.linspace(-math.pi, math.pi, 5, endpoint=False)]

    # Build mass & foot-radius URDFs once
    mass_urdfs = {m: build_scaled_mass_urdf(m) for m in (4.0, 5.0, 6.0)}
    rad_urdfs = {}
    for mm in (5, 10, 20):
        up = os.path.join(TMP_ROOT, f'hexa_rad_{mm}mm.urdf')
        build_urdf(
            out_urdf_path=up, control_mode='effort', urdf_damping=1.6,
            foot_radius=mm / 1000.0, foot_mu=0.5, urdf_effort_limit=12.0,
        )
        rad_urdfs[mm] = up

    # Factor levels: (factor_name, level_key, job_overrides_fn)
    batches = []
    for d in (0, 1, 2, 3):
        batches.append(('delay', f'd={d}', lambda i, c, d=d: {'delay': d, 'seed': 3000 + d * 100 + i}))
    for m in (4.0, 5.0, 6.0):
        batches.append(('mass', f'{m:.1f}kg', lambda i, c, u=mass_urdfs[m]: {'urdf_path': u, 'seed': 4000 + i}))
    for mm in (5, 10, 20):
        batches.append(('foot_radius', f'{mm}mm', lambda i, c, u=rad_urdfs[mm]: {'urdf_path': u, 'seed': 5000 + i}))
    for ns_label, ns_val in (('1x', 1.0), ('2x', 2.0)):
        batches.append(('obs_noise', ns_label, lambda i, c, v=ns_val: {'obs_noise_scale': v, 'seed': 6000 + int(v * 100) + i}))

    results: Dict = {'factors': {}, 'isaac_source': '/home/rithwik/SpdrBot-main/paper/data/sensitivity_results.json'}
    if resume and os.path.isfile(out_json):
        results = json.load(open(out_json, 'r', encoding='utf-8'))

    # Always attach committed friction sensitivity table (mu=0.4, 0.8, 1.2) + pre-headroom note
    fric_path = os.path.join(PKG_ROOT, 'test', 'friction_sensitivity_results.json')
    if os.path.isfile(fric_path):
        results['factors']['friction'] = json.load(open(fric_path, 'r', encoding='utf-8'))['summaries']
        results['pre_headroom_foot_mu_0p5_note'] = (
            'Before adding 12.0 Nm URDF effort headroom in M5 (commit 4921647), DART pre-clipped joint torque at 2.5 Nm '
            '(capping speed at 2.5/1.6 = 1.5625 rad/s), causing foot_mu=0.5 c2_fwd 5/10 pass (4/10 falls) and foot_mu=0.8 9/10 falls.'
        )

    job_counter = 0
    for factor, level, override_fn in batches:
        if factor in results['factors'] and level in results['factors'][factor]:
            print(f'[B3] Skipping completed {factor}:{level}', flush=True)
            continue
        print(f'\n=== B3 Sweep [{factor} = {level}] (20 runs) ===', flush=True)
        jobs = []
        for c in B3_CONDITIONS:
            for r_idx, yaw in enumerate(yaws):
                job_counter += 1
                jb = {
                    'job_idx': job_counter, 'cond': c, 'run_idx': r_idx, 'spawn_yaw': yaw,
                    'factor': factor, 'level': level,
                    'tag': f'b3_{factor}_{level}_{c}_r{r_idx}'.replace('=', '').replace('.', 'p'),
                }
                jb.update(override_fn(job_counter, c))
                jobs.append(jb)

        rows = []
        with ProcessPoolExecutor(max_workers=workers) as ex:
            futs = [ex.submit(_run_policy_job, jb) for jb in jobs]
            for fut in as_completed(futs):
                r = fut.result()
                rows.append(r)
                print(
                    f'  [{factor}={level} {r["condition"]:9s} r{r["run"]+1}/5] '
                    f'vx={r["vx_body"]:+.3f} vy={r["vy_body"]:+.3f} wz={r["wz_body"]:+.3f} '
                    f'tilt={r["max_tilt_deg"]:.2f}° fell={r["fell"]} ({len(rows)}/20)',
                    flush=True,
                )

        lvl_sum = {}
        for c in B3_CONDITIONS:
            sub = [r for r in rows if r['condition'] == c]
            metric_key, _cmd, isaac_val = ISAAC_REFS[c]
            vals = [r[metric_key] for r in sub]
            falls = sum(1 for r in sub if r['fell'])
            mean_v = float(np.mean(vals))
            lvl_sum[c] = {
                'runs': len(sub),
                'falls': falls,
                'mean_metric': mean_v,
                'std_metric': float(np.std(vals)),
                'track_vs_isaac_pct': 100.0 * mean_v / isaac_val,
                'mean_height_m': float(np.mean([r['mean_height'] for r in sub])),
                'max_tilt_deg': float(np.max([r['max_tilt_deg'] for r in sub])),
                'per_run': sorted(sub, key=lambda x: x['run']),
            }
        results['factors'].setdefault(factor, {})[level] = lvl_sum
        with open(out_json, 'w', encoding='utf-8') as f:
            json.dump(results, f, indent=2)
    print(f'[B3] Saved complete sensitivity suite -> {out_json}', flush=True)


def run_b7(workers: int, out_json: str) -> None:
    print('=== B7 HARDWARE-LIKE SENSORS: Full suite + cumulative breakpoint ===', flush=True)
    yaws = [float(y) for y in np.linspace(-math.pi, math.pi, 5, endpoint=False)]

    # Phase 1: Full hardware-like impairment across S2/stand and S4
    jobs = []
    j = 0
    for c in ALL_S4_CONDITIONS:
        n = 1 if c == 'stand30' else 5
        for r_idx in range(n):
            j += 1
            jobs.append({
                'job_idx': j, 'cond': c, 'run_idx': r_idx,
                'spawn_yaw': 0.0 if c == 'stand30' else yaws[r_idx],
                'seed': 7100 + j,
                'hw_sensor_mode': True,
                'factor': 'hw_full',
                'level': 'all',
                'tag': f'b7_full_{c}_r{r_idx}',
            })

    full_rows = []
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for fut in as_completed([ex.submit(_run_policy_job, jb) for jb in jobs]):
            r = fut.result()
            full_rows.append(r)
            print(
                f'  [B7 full {r["condition"]:9s} r{r["run"]+1}] '
                f'vx={r["vx_body"]:+.3f} vy={r["vy_body"]:+.3f} wz={r["wz_body"]:+.3f} '
                f'h={r["mean_height"]:.4f}m tilt={r["max_tilt_deg"]:.2f}° fell={r["fell"]} fault={r["saw_fault"]} ({len(full_rows)}/{len(jobs)})',
                flush=True,
            )

    full_summaries = {c: aggregate_s4([r for r in full_rows if r['condition'] == c], c) for c in ALL_S4_CONDITIONS}

    # Phase 2: Cumulative impairment ablation on B3 conditions (5 runs each) to isolate first breaking factor
    stages = [
        ('s1_quant_diffvel', {'latency_min_ms': 0.0, 'latency_max_ms': 0.0, 'imu_gyro_noise_std': 0.0, 'imu_grav_noise_std': 0.0, 'gyro_bias_max_rad_s': 0.0, 'tilt_error_deg': 0.0, 'packet_drop_prob': 0.0}),
        ('s2_plus_latency_10_40ms', {'imu_gyro_noise_std': 0.0, 'imu_grav_noise_std': 0.0, 'gyro_bias_max_rad_s': 0.0, 'tilt_error_deg': 0.0, 'packet_drop_prob': 0.0}),
        ('s3_plus_imu_noise_bias_tilt3deg', {'packet_drop_prob': 0.0}),
        ('s4_latency_only_10_40ms', {'quant_bits': 0, 'diff_vel_enabled': False, 'imu_gyro_noise_std': 0.0, 'imu_grav_noise_std': 0.0, 'gyro_bias_max_rad_s': 0.0, 'tilt_error_deg': 0.0, 'packet_drop_prob': 0.0}),
        ('s5_imu_tilt3deg_bias_only', {'quant_bits': 0, 'diff_vel_enabled': False, 'latency_min_ms': 0.0, 'latency_max_ms': 0.0, 'packet_drop_prob': 0.0}),
    ]
    ablations = {}
    for stage_name, cfg_ov in stages:
        st_jobs = []
        for c in B3_CONDITIONS:
            for r_idx, yaw in enumerate(yaws):
                j += 1
                st_jobs.append({
                    'job_idx': j, 'cond': c, 'run_idx': r_idx, 'spawn_yaw': yaw,
                    'seed': 7500 + j, 'hw_sensor_mode': True,
                    'hw_sensor_cfg_json': json.dumps(cfg_ov),
                    'factor': 'b7_ablation', 'level': stage_name,
                    'tag': f'b7_{stage_name}_{c}_r{r_idx}',
                })
        st_rows = []
        with ProcessPoolExecutor(max_workers=workers) as ex:
            for fut in as_completed([ex.submit(_run_policy_job, jb) for jb in st_jobs]):
                r = fut.result()
                st_rows.append(r)
        ablations[stage_name] = {c: aggregate_s4([r for r in st_rows if r['condition'] == c], c) for c in B3_CONDITIONS}
        print(f'  [B7 {stage_name}] falls per cond: ' + ', '.join(f'{c}={ablations[stage_name][c]["falls"]}/5' for c in B3_CONDITIONS), flush=True)

    out = {
        'full_hw_sensors': {
            'all_passed': all(v['passed'] for v in full_summaries.values()),
            'summaries': full_summaries,
        },
        'cumulative_breakpoint': ablations,
    }
    with open(out_json, 'w', encoding='utf-8') as f:
        json.dump(out, f, indent=2)
    print(f'[B7] Saved {out_json}', flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--mode', choices=['b2', 'b3', 'b7'], required=True)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--out', type=str, default='')
    args = parser.parse_args()

    if args.mode == 'b2':
        out = args.out or os.path.join(PKG_ROOT, 'test', 'b2_repro_results.json')
        run_b2(workers=args.workers, out_json=out)
    elif args.mode == 'b3':
        out = args.out or os.path.join(PKG_ROOT, 'test', 'b3_sensitivity_results.json')
        run_b3(workers=args.workers, out_json=out, resume=args.resume)
    elif args.mode == 'b7':
        out = args.out or os.path.join(PKG_ROOT, 'test', 'b7_hw_sensors_results.json')
        run_b7(workers=args.workers, out_json=out)


if __name__ == '__main__':
    main()

