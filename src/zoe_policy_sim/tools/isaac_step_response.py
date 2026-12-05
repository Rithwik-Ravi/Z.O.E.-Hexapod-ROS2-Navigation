#!/usr/bin/env python3
"""
isaac_step_response.py — Dump loaded standing step responses from Isaac Lab.

Must be run with `/home/rithwik/miniconda3/envs/env_isaaclab/bin/python`.
Settles the robot standing on flat ground (default pose, kp=16, kd=1.6, effort=2.5 Nm),
then applies 2, 5, and 10 deg steps on NCCUP1_joint, NTHIGH1_joint, and NFOOT1_joint
(one at a time, resetting between tests) and records q(t) at 200 Hz (dt=0.005 s).
"""

import argparse
import json
import math
import os
import sys

SPDRBOT_ROOT = '/home/rithwik/SpdrBot-main'
sys.path.insert(0, os.path.join(SPDRBOT_ROOT, 'source', 'spdrbot3'))

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description='Dump Isaac Lab loaded step responses')
parser.add_argument(
    '--out',
    type=str,
    default=os.path.abspath(
        os.path.join(os.path.dirname(__file__), '..', 'test', 'golden_step_response.json')
    ),
)
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args(['--headless'])
app_launcher = AppLauncher(args_cli)
sim_app = app_launcher.app

import numpy as np
import torch
import isaaclab.sim as sim_utils
from isaaclab.assets import AssetBaseCfg
from isaaclab.scene import InteractiveScene, InteractiveSceneCfg
from isaaclab.terrains import TerrainImporterCfg
from isaaclab.utils import configclass
import spdrbot3.tasks  # noqa: F401
from spdrbot3.assets.zoe_hexapod import ZOE_HEXAPOD_CFG
from spdrbot3.tasks.manager_based.zoe_deploy.params import ZOE_PARAMS


@configclass
class StepSceneCfg(InteractiveSceneCfg):
    terrain = TerrainImporterCfg(
        prim_path='/World/ground',
        terrain_type='plane',
        collision_group=-1,
        physics_material=sim_utils.RigidBodyMaterialCfg(
            friction_combine_mode='multiply',
            restitution_combine_mode='multiply',
            static_friction=1.0,
            dynamic_friction=1.0,
        ),
        debug_vis=False,
    )
    light = AssetBaseCfg(
        prim_path='/World/skyLight',
        spawn=sim_utils.DomeLightCfg(intensity=3000.0, color=(0.75, 0.75, 0.75)),
    )
    robot = ZOE_HEXAPOD_CFG.replace(prim_path='{ENV_REGEX_NS}/Robot')


def compute_rise_time_10_90(t: np.ndarray, q: np.ndarray, q0: float, q_final: float) -> float:
    amp = q_final - q0
    if abs(amp) < 1e-6:
        return 0.0
    if amp > 0:
        y10 = q0 + 0.1 * amp
        y90 = q0 + 0.9 * amp
        i10 = np.argmax(q >= y10) if np.any(q >= y10) else len(q) - 1
        i90 = np.argmax(q >= y90) if np.any(q >= y90) else len(q) - 1
    else:
        y10 = q0 + 0.1 * amp
        y90 = q0 + 0.9 * amp
        i10 = np.argmax(q <= y10) if np.any(q <= y10) else len(q) - 1
        i90 = np.argmax(q <= y90) if np.any(q <= y90) else len(q) - 1
    return float(max(0.0, t[i90] - t[i10]))


def main():
    dt = 0.005  # 200 Hz physics step (matches training sim.dt = 0.005)
    physx_cfg = sim_utils.PhysxCfg(enable_external_forces_every_iteration=True)
    sim_cfg = sim_utils.SimulationCfg(dt=dt, device='cuda:0', physx=physx_cfg)
    sim = sim_utils.SimulationContext(sim_cfg)
    scene = InteractiveScene(StepSceneCfg(num_envs=1, env_spacing=2.0))
    sim.reset()

    robot = scene['robot']
    sim_joint_names = list(robot.joint_names)
    by_sim = ZOE_PARAMS.joint_info_by_sim_name
    ros_to_idx = {by_sim[n]['ros_name']: idx for idx, n in enumerate(sim_joint_names)}

    default_q = torch.zeros((1, len(sim_joint_names)), device=sim.device)
    for idx, sname in enumerate(sim_joint_names):
        default_q[0, idx] = float(by_sim[sname]['default_pos_rad'])

    root_pose = torch.tensor([[0.0, 0.0, 0.162, 0.0, 1.0, 0.0, 0.0]], device=sim.device)
    zero_vel = torch.zeros((1, 6), device=sim.device)

    test_joints = [
        ('NCCUP1_joint', +1.0),
        ('NTHIGH1_joint', -1.0),  # negative lifts leg slightly or +1; use +deg consistently
        ('NFOOT1_joint', +1.0),
    ]
    step_degs = [2.0, 5.0, 10.0]

    # Wait: use positive +deg on all 3 joints for clean sign-consistent comparison
    results = []
    for jname, _ in test_joints:
        j_idx = ros_to_idx[jname]
        for amp_deg in step_degs:
            # Reset robot to default standing pose and settle 1.5 s (300 steps)
            robot.write_root_pose_to_sim(root_pose)
            robot.write_root_velocity_to_sim(zero_vel)
            robot.write_joint_state_to_sim(default_q, torch.zeros_like(default_q))
            robot.set_joint_position_target(default_q)
            scene.write_data_to_sim()

            for _ in range(300):
                robot.set_joint_position_target(default_q)
                scene.write_data_to_sim()
                sim.step(render=False)
                scene.update(dt)

            q_before = float(robot.data.joint_pos[0, j_idx].item())
            h_before = float(robot.data.root_pos_w[0, 2].item())
            q_cmd = default_q.clone()
            q_cmd[0, j_idx] = default_q[0, j_idx] + math.radians(amp_deg)

            t_list = []
            q_list = []
            n_step = 200  # 1.0 s step window
            for k in range(n_step):
                robot.set_joint_position_target(q_cmd)
                scene.write_data_to_sim()
                sim.step(render=False)
                scene.update(dt)
                t_list.append((k + 1) * dt)
                q_list.append(float(robot.data.joint_pos[0, j_idx].item()))

            t_arr = np.array(t_list)
            q_arr = np.array(q_list)
            q_ss = float(np.mean(q_arr[-40:]))
            sag_deg = math.degrees(float(q_cmd[0, j_idx].item()) - q_ss)
            tr = compute_rise_time_10_90(t_arr, q_arr, q_before, q_ss)

            results.append({
                'joint': jname,
                'step_deg': amp_deg,
                'stand_height_before_m': h_before,
                'q_target_rad': float(q_cmd[0, j_idx].item()),
                'q_before_rad': q_before,
                'q_steady_rad': q_ss,
                'steady_state_sag_deg': sag_deg,
                'rise_time_10_90_s': tr,
                't_s': t_list,
                'q_rad': q_list,
            })
            print(
                f'[ISAAC STEP] {jname:14s} +{amp_deg:4.1f} deg | '
                f'h={h_before:.4f} m | tr_10_90={tr:.4f} s | sag={sag_deg:+.3f} deg'
            )

    os.makedirs(os.path.dirname(args_cli.out), exist_ok=True)
    with open(args_cli.out, 'w', encoding='utf-8') as f:
        json.dump({'dt': dt, 'results': results}, f, indent=2)
    print(f'[ISAAC STEP] Wrote {args_cli.out}')


if __name__ == '__main__':
    main()
    sys.stdout.flush()
    os._exit(0)

