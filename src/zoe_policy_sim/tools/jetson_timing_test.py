#!/usr/bin/env python3
"""
jetson_timing_test.py — Real-Time 50 Hz Policy Loop Jitter Benchmark for Jetson Orin/Xavier.

DO NOT RUN THIS BENCHMARK ON THE SIMULATION WORKSTATION EXCEPT WHEN BENCHMARKING TARGET
ONBOARD COMPUTE. Measures real wall-clock 50 Hz loop scheduling jitter (`clock_nanosleep`
or monotonic sleep), end-to-end inference + obs + action latency, and deadline misses while
optional CPU stress workers emulate concurrent SLAM / Nav2 / camera workloads.
"""

import argparse
import ctypes
import json
import multiprocessing as mp
import os
import platform
import statistics
import subprocess
import sys
import time
from typing import Dict, List

if '--allow-multithread-blas' not in sys.argv:
    for _env_k in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
        os.environ.setdefault(_env_k, '1')

import numpy as np

from zoe_policy_sim.action_pipeline import ActionPipeline
from zoe_policy_sim.command_handler import CommandHandler
from zoe_policy_sim.contract import load_and_validate_contract
from zoe_policy_sim.obs_builder import build_observation, ros_to_policy_body_frame
from zoe_policy_sim.runners import NumpyMLPRunner, OnnxPolicyRunner


def _try_enable_realtime(priority: int, lock_memory: bool) -> Dict:
    status = {'sched_fifo': False, 'mlockall': False, 'priority': priority, 'errors': []}
    try:
        param = os.sched_param(priority)
        os.sched_setscheduler(0, os.SCHED_FIFO, param)
        status['sched_fifo'] = True
    except Exception as exc:
        status['errors'].append(f'SCHED_FIFO failed: {exc}')

    if lock_memory:
        try:
            libc = ctypes.CDLL('libc.so.6', use_errno=True)
            MCL_CURRENT, MCL_FUTURE = 1, 2
            if libc.mlockall(MCL_CURRENT | MCL_FUTURE) != 0:
                err = ctypes.get_errno()
                status['errors'].append(f'mlockall failed errno={err}')
            else:
                status['mlockall'] = True
        except Exception as exc:
            status['errors'].append(f'mlockall unavailable: {exc}')
    return status


def _collect_system_metadata() -> Dict:
    """Collect host/Jetson hardware, OS, affinity, and BLAS-thread settings."""
    meta: Dict = {
        'platform': platform.platform(),
        'machine': platform.machine(),
        'python_version': platform.python_version(),
        'cpu_count': os.cpu_count(),
        'sched_affinity': sorted(os.sched_getaffinity(0)) if hasattr(os, 'sched_getaffinity') else [],
        'omp_env': {
            'OPENBLAS_NUM_THREADS': os.environ.get('OPENBLAS_NUM_THREADS', ''),
            'OMP_NUM_THREADS': os.environ.get('OMP_NUM_THREADS', ''),
            'MKL_NUM_THREADS': os.environ.get('MKL_NUM_THREADS', ''),
        },
        'ros_distro': os.environ.get('ROS_DISTRO', ''),
    }
    tegra_rel = '/etc/nv_tegra_release'
    if os.path.exists(tegra_rel):
        try:
            with open(tegra_rel, 'r', encoding='utf-8') as f:
                meta['nv_tegra_release'] = f.read().strip()
        except Exception:
            pass
    try:
        out = subprocess.check_output(['nvpmodel', '-q'], stderr=subprocess.STDOUT, text=True, timeout=2.0)
        meta['nvpmodel'] = ' | '.join(line.strip() for line in out.splitlines() if line.strip())
    except Exception:
        pass
    return meta


def _cpu_stress_worker(stop_evt: mp.Event) -> None:
    """Busy matrix-op worker simulating Nav2 costmap / SLAM / image decode load."""
    a = np.random.default_rng(1).standard_normal((128, 128), dtype=np.float32)
    while not stop_evt.is_set():
        a = np.tanh(a @ a.T)


def run_benchmark(args: argparse.Namespace) -> Dict:
    policy_dir = os.path.abspath(args.policy_dir)
    contract = load_and_validate_contract(policy_dir, sim=True, verify_sha256=True)

    if args.use_onnx:
        runner = OnnxPolicyRunner(
            contract.onnx_path,
            expected_obs_dim=contract.obs_dim,
            expected_act_dim=contract.act_dim,
            action_clip=contract.action_clip,
        )
    else:
        runner = NumpyMLPRunner(
            contract.numpy_path,
            expected_obs_dim=contract.obs_dim,
            expected_act_dim=contract.act_dim,
            action_clip=contract.action_clip,
        )

    default_q = np.asarray(contract.default_joint_pos_rad, dtype=np.float32)
    pipeline = ActionPipeline(default_pos=default_q, action_scale=contract.action_scale, delay_steps=0)
    cmd_handler = CommandHandler(timeout_sec=0.5, dt=0.02)
    cmd_handler.set_command(0.15, 0.0, 0.0, now_sec=0.0)

    rt_status = _try_enable_realtime(args.rt_priority, args.mlock) if args.sched_fifo else {
        'sched_fifo': False, 'mlockall': False, 'errors': []
    }

    stop_evt = mp.Event()
    stress_procs: List[mp.Process] = []
    for _ in range(max(0, args.cpu_load_workers)):
        p = mp.Process(target=_cpu_stress_worker, args=(stop_evt,), daemon=True)
        p.start()
        stress_procs.append(p)

    # Warm-up 50 cycles
    q_meas = default_q.copy()
    dq_meas = np.zeros(18, dtype=np.float32)
    ang = np.zeros(3, dtype=np.float32)
    grav = np.array([0.0, 0.0, -1.0], dtype=np.float32)
    for k in range(50):
        c = cmd_handler.step(k * 0.02)
        ap, gp, cp = ros_to_policy_body_frame(ang, grav, c, flip_x_pi=True)
        obs = build_observation(ap, gp, cp, q_meas, dq_meas, pipeline.last_raw_action, contract)
        act = runner(obs)
        _ = pipeline.step(act)

    period_ns = int(round(1e9 / float(args.hz)))
    total_steps = int(round(args.duration * args.hz))

    wake_ts = np.zeros(total_steps, dtype=np.int64)
    compute_ns = np.zeros(total_steps, dtype=np.int64)

    try:
        next_deadline = time.monotonic_ns() + period_ns
        for i in range(total_steps):
            now_ns = time.monotonic_ns()
            rem_ns = next_deadline - now_ns
            if rem_ns > 0:
                time.sleep(rem_ns * 1e-9)
            t_start = time.monotonic_ns()
            wake_ts[i] = t_start

            c = cmd_handler.step(i * (1.0 / args.hz))
            ap, gp, cp = ros_to_policy_body_frame(ang, grav, c, flip_x_pi=True)
            obs = build_observation(ap, gp, cp, q_meas, dq_meas, pipeline.last_raw_action, contract)
            act = runner(obs)
            _ = pipeline.step(act)

            compute_ns[i] = time.monotonic_ns() - t_start
            next_deadline += period_ns
            # Catch up if a major overrun occurred (> 1 full period)
            if next_deadline < time.monotonic_ns():
                next_deadline = time.monotonic_ns() + period_ns
    finally:
        stop_evt.set()
        for p in stress_procs:
            p.join(timeout=2.0)

    dts_ms = np.diff(wake_ts).astype(np.float64) * 1e-6
    target_ms = 1000.0 / float(args.hz)
    period_err_ms = np.abs(dts_ms - target_ms)
    compute_ms = compute_ns.astype(np.float64) * 1e-6

    report = {
        'system': _collect_system_metadata(),
        'hz': float(args.hz),
        'duration_s': float(args.duration),
        'steps': total_steps,
        'runner': 'onnx' if args.use_onnx else 'numpy',
        'cpu_load_workers': int(args.cpu_load_workers),
        'rt_status': rt_status,
        'period_ms': {
            'target': target_ms,
            'mean': float(np.mean(dts_ms)),
            'p50': float(np.percentile(dts_ms, 50)),
            'p95': float(np.percentile(dts_ms, 95)),
            'p99': float(np.percentile(dts_ms, 99)),
            'max': float(np.max(dts_ms)),
            'min': float(np.min(dts_ms)),
        },
        'abs_period_err_ms': {
            'p50': float(np.percentile(period_err_ms, 50)),
            'p95': float(np.percentile(period_err_ms, 95)),
            'p99': float(np.percentile(period_err_ms, 99)),
            'p99_9': float(np.percentile(period_err_ms, 99.9)),
            'max': float(np.max(period_err_ms)),
        },
        'compute_latency_ms': {
            'mean': float(np.mean(compute_ms)),
            'p99': float(np.percentile(compute_ms, 99)),
            'max': float(np.max(compute_ms)),
        },
        'misses_gt_22ms': int(np.sum(dts_ms > 22.0)),
        'misses_gt_25ms': int(np.sum(dts_ms > 25.0)),
        'misses_gt_40ms': int(np.sum(dts_ms > 40.0)),
        'pass_p99_lt_2ms': bool(float(np.percentile(period_err_ms, 99)) < 2.0),
    }

    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        with open(args.out, 'w', encoding='utf-8') as f:
            json.dump(report, f, indent=2)
    return report


def main():
    default_policy = os.path.abspath(
        os.path.join(os.path.dirname(__file__), '..', 'policy', 'stage2_swtest')
    )
    parser = argparse.ArgumentParser(description='Jetson 50 Hz RL policy timing jitter benchmark')
    parser.add_argument('--policy-dir', default=default_policy)
    parser.add_argument('--hz', type=float, default=50.0)
    parser.add_argument('--duration', type=float, default=60.0)
    parser.add_argument('--cpu-load-workers', type=int, default=4)
    parser.add_argument('--sched-fifo', action='store_true')
    parser.add_argument('--rt-priority', type=int, default=80)
    parser.add_argument('--mlock', action='store_true')
    parser.add_argument('--use-onnx', action='store_true')
    parser.add_argument('--allow-multithread-blas', action='store_true',
                        help='Do not force single-thread BLAS env vars (for comparison only)')
    parser.add_argument('--compact', action='store_true',
                        help='Print compact single-line JSON for easy copy-paste')
    parser.add_argument('--out', default='/tmp/jetson_timing_report.json')
    args = parser.parse_args()

    rep = run_benchmark(args)
    if args.compact:
        print(json.dumps(rep, separators=(',', ':')))
    else:
        print(json.dumps(rep, indent=2))


if __name__ == '__main__':
    main()

