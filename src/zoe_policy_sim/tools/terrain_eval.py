#!/usr/bin/env python3
"""
terrain_eval.py — M6 Gazebo Terrain Benchmark Evaluation (16 worlds x 10 runs + MP4 videos).

Commands vx = 0.15 m/s toward the terrain feature from 1.0 m before it (x0 = -1.0 m)
up to a 40 s sim-time limit. Reports per-rung success (>= 70% commanded net displacement
and no fall), survival (no tilt > 50 deg, base h_local < 0.08 m, or policy FAULT),
progress %, mean tilt, torque saturation (>= 2.45 Nm), and chase-camera MP4 paths.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import math
import os
import subprocess
import sys
import time
from typing import Dict, List, Optional, Tuple
import numpy as np
import rclpy
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry
from rclpy.node import Node
from sensor_msgs.msg import Image, JointState
from std_msgs.msg import Float64MultiArray, String

TOOLS_DIR = os.path.dirname(os.path.abspath(__file__))
if TOOLS_DIR not in sys.path:
    sys.path.insert(0, TOOLS_DIR)

from friction_sensitivity import stop_isolated_launch
from make_terrain_world import WORLDS_DIR, surface_z_from_meta
from record_video import VideoFrameRecorder
from sim2sim_eval import quat_xyzw_to_yaw_and_tilt_deg
from zoe_policy_sim.contract import EXPECTED_JOINT_ORDER
from zoe_policy_sim.foot_kinematics import compute_foot_plane_height

DEFAULT_OUT_JSON = os.path.abspath(
    os.path.join(TOOLS_DIR, '..', 'test', 'terrain_eval_results.json')
)
DEFAULT_VIDEO_DIR = '/tmp/zoe_m6_videos'
TMP_LOG_DIR = '/tmp/zoe_terrain_eval_logs'

WORLD_ORDER = [
    'steps_up_1cm', 'steps_up_2cm', 'steps_up_3cm', 'steps_up_4cm',
    'steps_down_1cm', 'steps_down_2cm', 'steps_down_3cm', 'steps_down_4cm',
    'slope_up_5deg', 'slope_up_10deg', 'slope_up_12deg',
    'slope_down_5deg', 'slope_down_10deg', 'slope_down_12deg',
    'box_grid_4cm', 'rough_2p5cm',
]

# Isaac Stage 2 benchmark comparisons from SpdrBot-main/docs/CHUNK_LOG.md
ISAAC_BENCHMARKS = {
    'steps_up_1cm': ('100.0%', '101.9%'),
    'steps_up_2cm': ('100.0%', '98.2%'),
    'steps_up_3cm': ('100.0%', '93.2%'),
    'steps_up_4cm': ('100.0%', '96.0% (L0-3 avg 94.8%)'),
    'steps_down_1cm': ('100.0%', '101.4%'),
    'steps_down_2cm': ('100.0%', '102.5%'),
    'steps_down_3cm': ('100.0%', '101.5%'),
    'steps_down_4cm': ('100.0%', '100.2% (L0-3 avg 102.1%)'),
    'slope_up_5deg': ('100.0%', '93.5–103.7% (L0-4 avg 98.1%)'),
    'slope_up_10deg': ('100.0%', '97.1% (L0-4 avg 98.1%)'),
    'slope_up_12deg': ('100.0%', '97.1–103.2% (L0-4 avg 98.1%)'),
    'slope_down_5deg': ('100.0%', '103.6% (L0-4 avg 104.3%)'),
    'slope_down_10deg': ('100.0%', '105.9% (L0-4 avg 104.3%)'),
    'slope_down_12deg': ('100.0%', '105.4–105.9% (L0-4 avg 104.3%)'),
    'box_grid_4cm': ('100.0%', '91.5% (L0-4 avg 96.2%)'),
    'rough_2p5cm': ('100.0%', '99.9% (L0-4 avg 100.9%)'),
}


class TerrainMonitorNode(Node):
    def __init__(
        self,
        meta: Dict,
        video_path: Optional[str],
        run_label: str,
        height_metric: str = 'h_local',
        effort_limit_nm: float = 2.5,
    ):
        super().__init__('terrain_eval_monitor')
        self.meta = meta
        self.run_label = run_label
        self.height_metric = height_metric
        self.effort_limit_nm = float(effort_limit_nm)
        self.recorder = VideoFrameRecorder(out_path=video_path, fps=12.0) if video_path else None

        self.cmd_pub = self.create_publisher(Twist, '/cmd_vel', 10)
        self.create_subscription(Odometry, '/odom', self._on_odom, 50)
        self.create_subscription(String, '/zoe_policy/mode', self._on_mode, 20)
        self.create_subscription(JointState, '/joint_states', self._on_js, 50)
        self.create_subscription(Float64MultiArray, '/zoe_pd_controller/commands', self._on_pd_cmd, 50)
        if self.recorder is not None:
            self.create_subscription(Image, '/chase_camera/image', self._on_image, 10)

        self.mode = ''
        self.saw_fault = False
        self.recording_active = False
        self.cmd_vec = (0.0, 0.0, 0.0)
        self.eval_t0: Optional[float] = None

        self.latest_x = meta['spawn'][0]
        self.latest_h_local = 0.143
        self.latest_h_foot_plane = 0.143
        self.latest_tilt = 0.0
        self.odom_samples: List[Tuple[float, float, float, float, float, float, float]] = []

        self.latest_q: Optional[np.ndarray] = None
        self.latest_dq: Optional[np.ndarray] = None
        self.sat_count = 0
        self.sat_total = 0

        self.create_timer(0.05, self._pub_cmd)

    def _now_sec(self) -> float:
        return self.get_clock().now().nanoseconds * 1e-9

    def _pub_cmd(self):
        msg = Twist()
        msg.linear.x = float(self.cmd_vec[0])
        msg.linear.y = float(self.cmd_vec[1])
        msg.angular.z = float(self.cmd_vec[2])
        self.cmd_pub.publish(msg)

    def _on_mode(self, msg: String):
        self.mode = msg.data.strip()
        if self.mode == 'FAULT':
            self.saw_fault = True

    def _on_odom(self, msg: Odometry):
        now = self._now_sec()
        if now <= 0.0:
            return
        p = msg.pose.pose.position
        q = msg.pose.pose.orientation
        yaw, tilt_deg = quat_xyzw_to_yaw_and_tilt_deg(q.x, q.y, q.z, q.w)
        z_surf = surface_z_from_meta(self.meta, float(p.x), float(p.y))
        h_local = float(p.z) - z_surf
        if self.latest_q is not None:
            h_fp = compute_foot_plane_height((q.x, q.y, q.z, q.w), self.latest_q)
        else:
            h_fp = h_local
        self.latest_x = float(p.x)
        self.latest_h_local = h_local
        self.latest_h_foot_plane = h_fp
        self.latest_tilt = tilt_deg
        if self.recording_active:
            self.odom_samples.append((now, float(p.x), float(p.y), h_local, yaw, tilt_deg, h_fp))

    def _on_js(self, msg: JointState):
        if len(msg.name) < 18:
            return
        pm = dict(zip(msg.name, msg.position))
        if not all(j in pm for j in EXPECTED_JOINT_ORDER):
            return
        vm = dict(zip(msg.name, msg.velocity)) if msg.velocity else {}
        self.latest_q = np.array([pm[j] for j in EXPECTED_JOINT_ORDER], dtype=np.float64)
        self.latest_dq = np.array([vm.get(j, 0.0) for j in EXPECTED_JOINT_ORDER], dtype=np.float64)

    def _on_pd_cmd(self, msg: Float64MultiArray):
        if not self.recording_active or self.latest_q is None or len(msg.data) != 18:
            return
        q_des = np.asarray(msg.data, dtype=np.float64)
        tau_raw = 16.0 * (q_des - self.latest_q) - 1.6 * self.latest_dq
        tau_net = np.clip(tau_raw, -self.effort_limit_nm, self.effort_limit_nm)
        self.sat_count += int(np.sum(np.abs(tau_net) >= (0.98 * self.effort_limit_nm)))
        self.sat_total += 18

    def _on_image(self, msg: Image):
        if not self.recording_active or self.recorder is None:
            return
        t_rel = (self._now_sec() - self.eval_t0) if self.eval_t0 is not None else 0.0
        h_active = self.latest_h_foot_plane if self.height_metric == 'h_foot_plane' else self.latest_h_local
        hud = f'{self.run_label} | t={t_rel:.1f}s x={self.latest_x:+.2f}m h={h_active:.3f}m tilt={self.latest_tilt:.1f}deg'
        self.recorder.push_image_msg(msg, hud_text=hud)


def _run_terrain_episode(job: Tuple[int, str, int, float, float, str, Dict, Dict]) -> Dict:
    job_idx, world_name, run_idx, y_off, yaw_deg, video_dir, meta, opts = job
    sdf_path = str(opts.get('world_sdf', '')) or os.path.join(WORLDS_DIR, f'{world_name}.sdf')
    x0, y0_base, z0 = meta['spawn']
    y0 = y0_base + y_off
    yaw_rad = math.radians(yaw_deg)
    L_feat = float(meta['feature_length_m'])
    D_cmd = 1.0 + L_feat + 0.50

    height_metric = opts.get('height_metric', 'h_local')
    no_video = bool(opts.get('no_video', False))
    urdf_path = str(opts.get('urdf_path', ''))
    controllers_yaml = str(opts.get('controllers_yaml', ''))
    effort_limit_nm = float(opts.get('effort_limit_nm', 2.5))

    video_path = None if no_video else os.path.join(video_dir, f'{world_name}_run{run_idx}.mp4')
    tag = f'{world_name}_r{run_idx}_j{job_idx}'
    runtime_dir = f'/tmp/zoe_terr_rt_{tag}'
    os.environ['ROS_DOMAIN_ID'] = str(30 + (job_idx % 85))
    os.environ['IGN_PARTITION'] = f'zoe_terr_{tag}'
    os.makedirs(TMP_LOG_DIR, exist_ok=True)
    log_path = os.path.join(TMP_LOG_DIR, f'{tag}.log')

    last_exc = None
    for attempt in range(3):
        launch_cmd = [
            'ros2', 'launch', 'zoe_policy_sim', 'gz_policy.launch.py',
            'gui:=false', 'headless:=true',
            f'headless_rendering:={"false" if no_video else "true"}',
            f'bridge_chase_camera:={"false" if no_video else "true"}',
            'run_policy:=true', 'control_mode:=effort', 'sim:=true', 'delay:=0', 'stand_ramp_sec:=1.5',
            f'world:={sdf_path}', f'spawn_x:={x0:.4f}', f'spawn_y:={y0:.4f}',
            f'spawn_z:={z0:.4f}', f'spawn_yaw:={yaw_rad:.6f}', f'runtime_dir:={runtime_dir}',
        ]
        if urdf_path:
            launch_cmd.append(f'urdf_path:={urdf_path}')
        if controllers_yaml:
            launch_cmd.append(f'controllers_yaml:={controllers_yaml}')

        log_f = open(log_path, 'w', encoding='utf-8')
        proc = subprocess.Popen(launch_cmd, preexec_fn=os.setsid, stdout=log_f, stderr=subprocess.STDOUT)
        node: Optional[TerrainMonitorNode] = None
        try:
            rclpy.init()
            node = TerrainMonitorNode(
                meta=meta,
                video_path=video_path,
                run_label=f'{world_name} r{run_idx+1}',
                height_metric=height_metric,
                effort_limit_nm=effort_limit_nm,
            )
            node.set_parameters([rclpy.parameter.Parameter('use_sim_time', rclpy.Parameter.Type.BOOL, True)])
            node.cmd_vec = (0.0, 0.0, 0.0)

            t_wall0 = time.monotonic()
            while rclpy.ok() and node.mode != 'WALK':
                rclpy.spin_once(node, timeout_sec=0.02)
                if node.saw_fault:
                    raise RuntimeError('Entered FAULT during STAND ramp')
                if (time.monotonic() - t_wall0) > 60.0:
                    raise RuntimeError(f'Timed out waiting for WALK (last mode={node.mode!r})')

            node.odom_samples.clear()
            node.sat_count = 0
            node.sat_total = 0
            t0 = node._now_sec()
            node.eval_t0 = t0
            node.recording_active = True
            node.cmd_vec = (0.15, 0.0, 0.0)

            fell = False
            while rclpy.ok():
                rclpy.spin_once(node, timeout_sec=0.01)
                t_el = node._now_sec() - t0
                h_check = node.latest_h_foot_plane if height_metric == 'h_foot_plane' else node.latest_h_local
                if node.saw_fault or node.latest_tilt > 50.0 or (len(node.odom_samples) > 5 and h_check < 0.08):
                    fell = True
                    if not no_video:
                        t_fall_end = node._now_sec() + 0.5
                        while rclpy.ok() and node._now_sec() < t_fall_end and (time.monotonic() - t_wall0) < 300.0:
                            rclpy.spin_once(node, timeout_sec=0.01)
                    break
                if (node.latest_x - x0) >= D_cmd or t_el >= 40.0:
                    break
                if (time.monotonic() - t_wall0) > 320.0:
                    raise RuntimeError('Episode exceeded 320s wall timeout')

            frames = node.recorder.close() if node.recorder is not None else 0
            arr = np.array(node.odom_samples, dtype=np.float64)
            x_end = float(arr[-1, 1]) if len(arr) else x0
            net_disp = x_end - x0
            progress_pct = 100.0 * net_disp / D_cmd
            mean_tilt = float(np.mean(arr[:, 5])) if len(arr) else 0.0
            max_tilt = float(np.max(arr[:, 5])) if len(arr) else 0.0
            min_h_local = float(np.min(arr[:, 3])) if len(arr) else 0.0
            min_h_foot_plane = float(np.min(arr[:, 6])) if len(arr) else 0.0
            sat_pct = (100.0 * node.sat_count / max(1, node.sat_total))
            sim_dur = float(arr[-1, 0] - t0) if len(arr) else 0.0
            success = (not fell) and (progress_pct >= 70.0)

            return {
                'world': world_name,
                'run': run_idx,
                'height_metric': height_metric,
                'spawn_y_m': y0,
                'spawn_yaw_deg': yaw_deg,
                'D_cmd_m': D_cmd,
                'net_disp_m': net_disp,
                'progress_pct': progress_pct,
                'fell': fell,
                'success': success,
                'mean_tilt_deg': mean_tilt,
                'max_tilt_deg': max_tilt,
                'min_h_local_m': min_h_local,
                'min_h_foot_plane_m': min_h_foot_plane,
                'flag_h_local': bool(min_h_local < 0.08),
                'flag_h_foot_plane': bool(min_h_foot_plane < 0.08),
                'flag_tilt50': bool(max_tilt > 50.0),
                'flag_fault': bool(node.saw_fault),
                'torque_sat_pct': sat_pct,
                'sim_dur_s': sim_dur,
                'video_frames': frames,
                'video_path': video_path or '',
            }
        except Exception as exc:
            last_exc = exc
        finally:
            if node is not None and node.recorder is not None:
                node.recorder.close()
            try:
                rclpy.shutdown()
            except Exception:
                pass
            stop_isolated_launch(proc, runtime_dir)
            log_f.close()
            time.sleep(0.3)

    raise RuntimeError(f'Episode {tag} failed after 3 attempts: {last_exc}')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--runs', type=int, default=10)
    parser.add_argument('--worlds', type=str, default='all')
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--video-dir', type=str, default=DEFAULT_VIDEO_DIR)
    parser.add_argument('--out', type=str, default=DEFAULT_OUT_JSON)
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--height-metric', choices=['h_local', 'h_foot_plane'], default='h_local')
    parser.add_argument('--no-video', action='store_true')
    parser.add_argument('--urdf-path', type=str, default='')
    parser.add_argument('--controllers-yaml', type=str, default='')
    args = parser.parse_args()

    effort_limit_nm = 2.5
    if args.controllers_yaml and os.path.isfile(args.controllers_yaml):
        import yaml
        with open(args.controllers_yaml, 'r', encoding='utf-8') as f:
            c_cfg = yaml.safe_load(f)
        effort_limit_nm = float(c_cfg['zoe_pd_controller']['ros__parameters'].get('effort_limit', 2.5))

    opts = {
        'height_metric': args.height_metric,
        'no_video': args.no_video,
        'urdf_path': args.urdf_path,
        'controllers_yaml': args.controllers_yaml,
        'effort_limit_nm': effort_limit_nm,
    }

    worlds = WORLD_ORDER if args.worlds == 'all' else [w.strip() for w in args.worlds.split(',') if w.strip()]
    if not args.no_video:
        os.makedirs(args.video_dir, exist_ok=True)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)

    summaries: Dict[str, Dict] = {}
    if args.resume and os.path.isfile(args.out):
        with open(args.out, 'r', encoding='utf-8') as f:
            summaries = dict(json.load(f).get('summaries', {}))
        print(f'[resume] Loaded {len(summaries)} completed worlds: {list(summaries.keys())}', flush=True)

    y_offsets = np.linspace(-0.06, 0.06, args.runs) if args.runs > 1 else np.array([0.0])
    yaw_offsets = np.linspace(-3.0, 3.0, args.runs) if args.runs > 1 else np.array([0.0])

    job_counter = 0
    for wname in worlds:
        if wname in summaries:
            print(f'=== Skipping already-completed {wname} ===', flush=True)
            continue
        meta_path = os.path.join(WORLDS_DIR, f'{wname}.meta.json')
        with open(meta_path, 'r', encoding='utf-8') as f:
            meta = json.load(f)

        print(f'\n=== Evaluating {wname} ({args.runs} run(s), {args.workers} worker(s), metric={args.height_metric}) ===', flush=True)
        jobs = []
        for r in range(args.runs):
            y_off = float(y_offsets[r])
            yaw_deg = float(yaw_offsets[(r * 3) % args.runs])
            jobs.append((job_counter, wname, r, y_off, yaw_deg, args.video_dir, meta, opts))
            job_counter += 1

        per_run = []
        with ProcessPoolExecutor(max_workers=args.workers) as ex:
            futs = [ex.submit(_run_terrain_episode, j) for j in jobs]
            for fut in as_completed(futs):
                res = fut.result()
                per_run.append(res)
                print(
                    f'  [{wname} r{res["run"]+1}/{args.runs}] '
                    f'disp={res["net_disp_m"]:+.2f}/{res["D_cmd_m"]:.2f}m ({res["progress_pct"]:5.1f}%) | '
                    f'h_loc={res["min_h_local_m"]:.3f}m h_fp={res["min_h_foot_plane_m"]:.3f}m '
                    f'tilt={res["mean_tilt_deg"]:4.1f}°/{res["max_tilt_deg"]:4.1f}° | '
                    f'sat={res["torque_sat_pct"]:4.1f}% vid={res["video_frames"]}f | '
                    f'ok={res["success"]} fell={res["fell"]}',
                    flush=True,
                )

        per_run.sort(key=lambda x: x['run'])
        n_ok = sum(1 for r in per_run if r['success'])
        n_surv = sum(1 for r in per_run if not r['fell'])
        summaries[wname] = {
            'world': wname,
            'runs': args.runs,
            'height_metric': args.height_metric,
            'success_pct': 100.0 * n_ok / args.runs,
            'survival_pct': 100.0 * n_surv / args.runs,
            'mean_progress_pct': float(np.mean([r['progress_pct'] for r in per_run])),
            'mean_tilt_deg': float(np.mean([r['mean_tilt_deg'] for r in per_run])),
            'max_tilt_deg': float(np.max([r['max_tilt_deg'] for r in per_run])),
            'mean_torque_sat_pct': float(np.mean([r['torque_sat_pct'] for r in per_run])),
            'sample_video_path': per_run[0]['video_path'],
            'isaac_surv': ISAAC_BENCHMARKS.get(wname, ('N/A', 'N/A'))[0],
            'isaac_prog': ISAAC_BENCHMARKS.get(wname, ('N/A', 'N/A'))[1],
            'per_run': per_run,
        }
        with open(args.out, 'w', encoding='utf-8') as f:
            json.dump({'height_metric': args.height_metric, 'summaries': summaries}, f, indent=2)

    print(f'\n=== M6 TERRAIN EVALUATION TABLE ({args.height_metric}, REPORT-ONLY) ===')
    print(
        f'{"World":18s} | {"Succ%":>6s} | {"Surv%":>6s} | {"Prog%":>6s} | {"Tilt":>6s} | '
        f'{"Sat%":>6s} | {"Isaac Surv/Prog"}'
    )
    print('-' * 92)
    for wname in worlds:
        s = summaries[wname]
        print(
            f'{wname:18s} | {s["success_pct"]:5.1f}% | {s["survival_pct"]:5.1f}% | '
            f'{s["mean_progress_pct"]:5.1f}% | {s["mean_tilt_deg"]:5.2f}° | '
            f'{s["mean_torque_sat_pct"]:5.1f}% | {s["isaac_surv"]} / {s["isaac_prog"]}'
        )


if __name__ == '__main__':
    main()
