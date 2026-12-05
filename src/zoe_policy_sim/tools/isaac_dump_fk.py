#!/usr/bin/env python3
"""
isaac_dump_fk.py — Dump golden forward kinematics from Isaac Lab (`hexa.usd`).

Must be executed with `/home/rithwik/miniconda3/envs/env_isaaclab/bin/python`.
Writes `golden_fk.json` containing all 19 link world poses and 6 foot-tip world
positions for the default pose and 20 seeded random joint configurations.
"""

import argparse
import json
import math
import os
import sys

# Ensure SpdrBot-main is importable
SPDRBOT_ROOT = '/home/rithwik/SpdrBot-main'
sys.path.insert(0, os.path.join(SPDRBOT_ROOT, 'source', 'spdrbot3'))

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description='Dump golden FK from Z.O.E. Isaac Lab USD')
parser.add_argument(
    '--out',
    type=str,
    default=os.path.abspath(
        os.path.join(os.path.dirname(__file__), '..', 'test', 'golden_fk.json')
    ),
)
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args(['--headless'])
app_launcher = AppLauncher(args_cli)
sim_app = app_launcher.app

import numpy as np
import torch
import isaaclab.sim as sim_utils
from isaaclab.assets import Articulation
from isaaclab.scene import InteractiveScene, InteractiveSceneCfg
from isaaclab.utils import configclass
import spdrbot3.tasks  # noqa: F401
from spdrbot3.assets.zoe_hexapod import ZOE_HEXAPOD_CFG
from spdrbot3.tasks.manager_based.zoe_deploy.params import ZOE_PARAMS


@configclass
class FkSceneCfg(InteractiveSceneCfg):
    robot = ZOE_HEXAPOD_CFG.replace(prim_path='{ENV_REGEX_NS}/Robot')


def rot_quat_wxyz(q_wxyz: np.ndarray, v: np.ndarray) -> np.ndarray:
    w = q_wxyz[0]
    u = q_wxyz[1:4]
    a = np.cross(u, v)
    return v + 2.0 * w * a + 2.0 * np.cross(u, a)


def main():
    sim_cfg = sim_utils.SimulationCfg(dt=0.005, device='cuda:0')
    sim = sim_utils.SimulationContext(sim_cfg)
    scene_cfg = FkSceneCfg(num_envs=1, env_spacing=2.0)
    scene = InteractiveScene(scene_cfg)
    sim.reset()

    robot: Articulation = scene['robot']
    sim_joint_names = list(robot.joint_names)
    body_names = list(robot.body_names)

    # Map sim joints -> ROS names and joint types from deploy/asset_report.json
    by_sim = ZOE_PARAMS.joint_info_by_sim_name
    ros_joint_names = [by_sim[n]['ros_name'] for n in sim_joint_names]

    # Standing kinematic height from asset_report.json
    root_pos = torch.tensor([[0.0, 0.0, ZOE_PARAMS.KINEMATIC_STANDING_HEIGHT]], device=sim.device)
    # Upright root quaternion in Isaac: (w, x, y, z) = (0, 1, 0, 0) -> 180 deg roll about X
    root_quat = torch.tensor([[0.0, 1.0, 0.0, 0.0]], device=sim.device)
    root_pose = torch.cat([root_pos, root_quat], dim=-1)
    zero_vel = torch.zeros((1, 6), device=sim.device)

    default_q = torch.zeros((1, len(sim_joint_names)), device=sim.device)
    for idx, sname in enumerate(sim_joint_names):
        default_q[0, idx] = float(by_sim[sname]['default_pos_rad'])

    rng = np.random.default_rng(42)
    configs = [('default', default_q[0].cpu().numpy())]
    for k in range(20):
        q_rand = np.zeros(len(sim_joint_names), dtype=np.float32)
        for idx, sname in enumerate(sim_joint_names):
            jtype = by_sim[sname]['type']
            if jtype == 'coxa':
                q_rand[idx] = rng.uniform(-math.pi / 4.0, math.pi / 4.0)
            elif jtype == 'thigh':
                q_rand[idx] = rng.uniform(-math.pi / 4.0, math.pi / 4.0)
            else:
                q_rand[idx] = rng.uniform(-3.0 * math.pi / 4.0, -math.pi / 4.0)
        configs.append((f'rand_{k:02d}', q_rand))

    foot_names = [f'NFOOT{i}' for i in range(1, 7)]
    foot_body_indices = [body_names.index(n) for n in foot_names]
    foot_tip_local = {
        n: np.array(ZOE_PARAMS.foot_tip_local_vectors[n], dtype=np.float64)
        for n in foot_names
    }

    samples = []
    for label, q_np in configs:
        q_t = torch.tensor(q_np, dtype=torch.float32, device=sim.device).unsqueeze(0)
        dq_t = torch.zeros_like(q_t)
        robot.write_root_pose_to_sim(root_pose)
        robot.write_root_velocity_to_sim(zero_vel)
        robot.write_joint_state_to_sim(q_t, dq_t)
        scene.write_data_to_sim()
        sim.forward()
        robot.update(0.0)

        b_pos = robot.data.body_pos_w[0].cpu().numpy()
        b_quat = robot.data.body_quat_w[0].cpu().numpy()  # (w, x, y, z)

        links_out = {}
        for b_idx, bname in enumerate(body_names):
            links_out[bname] = {
                'pos_w': [float(x) for x in b_pos[b_idx]],
                'quat_wxyz': [float(x) for x in b_quat[b_idx]],
            }

        foot_tips_out = {}
        for fname, b_idx in zip(foot_names, foot_body_indices):
            tip_w = b_pos[b_idx] + rot_quat_wxyz(b_quat[b_idx], foot_tip_local[fname])
            foot_tips_out[fname] = [float(x) for x in tip_w]

        samples.append({
            'name': label,
            'joint_pos_rad': {rname: float(q_np[i]) for i, rname in enumerate(ros_joint_names)},
            'links': links_out,
            'foot_tips_w': foot_tips_out,
        })

    out_data = {
        'usd_path': ZOE_HEXAPOD_CFG.spawn.usd_path,
        'kinematic_standing_height_m': float(ZOE_PARAMS.KINEMATIC_STANDING_HEIGHT),
        'settled_standing_height_m': float(ZOE_PARAMS.STANDING_BASE_HEIGHT),
        'ros_joint_names': ros_joint_names,
        'body_names': body_names,
        'foot_tip_local_vectors_m': ZOE_PARAMS.foot_tip_local_vectors,
        'samples': samples,
    }
    os.makedirs(os.path.dirname(args_cli.out), exist_ok=True)
    with open(args_cli.out, 'w', encoding='utf-8') as f:
        json.dump(out_data, f, indent=2)
    print(f'[ISAAC_DUMP_FK] Wrote {len(samples)} FK configs to {args_cli.out}')
    print('[ISAAC_DUMP_FK] Default foot_tips_w:', samples[0]['foot_tips_w'])


if __name__ == '__main__':
    main()
    sys.stdout.flush()
    os._exit(0)

