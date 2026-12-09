#!/usr/bin/env python3
"""
isaac_step_climb_dump.py — Read-only Isaac Lab (PhysX) 2 cm step-climb dump for R3 terrain parity.

Must be run with `/home/rithwik/miniconda3/envs/env_isaaclab/bin/python`.
Spawns ZOE_HEXAPOD_CFG on a flat approach + 5-step ascending staircase (0.28 m tread, 0.02 m rise)
matching `steps_up_2cm.sdf`, runs the frozen `stage2_swtest` policy at vx=0.15 m/s for 20 s,
and dumps PhysX contact/collision parameters, joint torques, and NFOOT contact forces.
"""

import argparse
import json
import math
import os
import sys

SPDRBOT_ROOT = '/home/rithwik/SpdrBot-main'
sys.path.insert(0, os.path.join(SPDRBOT_ROOT, 'source', 'spdrbot3'))

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description='Dump Isaac Lab 2 cm step-climb torques & contact forces')
parser.add_argument(
    '--out',
    type=str,
    default=os.path.abspath(
        os.path.join(os.path.dirname(__file__), '..', 'test', 'r3_isaac_step_climb.json')
    ),
)
parser.add_argument(
    '--policy-dir',
    type=str,
    default=os.path.abspath(
        os.path.join(os.path.dirname(__file__), '..', 'policy', 'stage2_swtest')
    ),
)
parser.add_argument('--step-height', type=float, default=0.02)
parser.add_argument('--tread-width', type=float, default=0.28)
parser.add_argument('--duration', type=float, default=20.0)
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args(['--headless'])
app_launcher = AppLauncher(args_cli)
sim_app = app_launcher.app

import numpy as np
import torch
import yaml
from pxr import PhysxSchema, UsdPhysics
import isaaclab.sim as sim_utils
from isaaclab.assets import AssetBaseCfg
from isaaclab.scene import InteractiveScene, InteractiveSceneCfg
from isaaclab.sensors import ContactSensorCfg
from isaaclab.terrains import TerrainImporterCfg
from isaaclab.utils import configclass
import spdrbot3.tasks  # noqa: F401
from spdrbot3.assets.zoe_hexapod import ZOE_HEXAPOD_CFG
from spdrbot3.tasks.manager_based.zoe_deploy.params import ZOE_PARAMS


def _elu(x: np.ndarray) -> np.ndarray:
    return np.where(x > 0.0, x, np.expm1(x))


def _load_policy(policy_dir: str):
    with open(os.path.join(policy_dir, 'deploy.yaml'), 'r', encoding='utf-8') as f:
        cfg = yaml.safe_load(f)
    npz = np.load(os.path.join(policy_dir, 'policy_mlp.npz'))
    weights = [(npz[f'W{i}'], npz[f'b{i}']) for i in range(4)]
    obs_mean = npz['obs_mean']
    obs_var = npz['obs_var']
    eps = float(npz['eps'])
    return cfg, weights, obs_mean, obs_var, eps


def _infer(obs: np.ndarray, weights, obs_mean, obs_var, eps: float) -> np.ndarray:
    x = (obs - obs_mean) / np.sqrt(obs_var + eps)
    for i, (w, b) in enumerate(weights):
        x = x @ w + b
        if i < len(weights) - 1:
            x = _elu(x)
    return x


def _build_scene_cfg(step_h: float, tread_w: float) -> InteractiveSceneCfg:
    @configclass
    class StepClimbSceneCfg(InteractiveSceneCfg):
        terrain = TerrainImporterCfg(
            prim_path='/World/ground',
            terrain_type='plane',
            collision_group=-1,
            physics_material=sim_utils.RigidBodyMaterialCfg(
                friction_combine_mode='multiply',
                restitution_combine_mode='multiply',
                static_friction=1.0,
                dynamic_friction=1.0,
                restitution=0.0,
            ),
            debug_vis=False,
        )
        light = AssetBaseCfg(
            prim_path='/World/skyLight',
            spawn=sim_utils.DomeLightCfg(intensity=3000.0, color=(0.75, 0.75, 0.75)),
        )
        robot = ZOE_HEXAPOD_CFG.replace(prim_path='{ENV_REGEX_NS}/Robot')
        contact_forces = ContactSensorCfg(
            prim_path='{ENV_REGEX_NS}/Robot/.*NFOOT.*',
            history_length=1,
            track_air_time=False,
        )

    cfg = StepClimbSceneCfg(num_envs=1, env_spacing=4.0)
    # Add 5 ascending steps starting at x=1.0 m (0.28 m tread, step_h rise)
    for k in range(1, 6):
        h = k * step_h
        if k < 5:
            sx = tread_w
            cx = 1.0 + (k - 0.5) * tread_w
        else:
            sx = 2.0
            cx = 1.0 + 4 * tread_w + 1.0
        setattr(
            cfg,
            f'step_{k}',
            AssetBaseCfg(
                prim_path=f'/World/step_{k}',
                init_state=AssetBaseCfg.InitialStateCfg(pos=(cx, 0.0, 0.5 * h)),
                spawn=sim_utils.CuboidCfg(
                    size=(sx, 3.0, h),
                    collision_props=sim_utils.CollisionPropertiesCfg(),
                    physics_material=sim_utils.RigidBodyMaterialCfg(
                        friction_combine_mode='multiply',
                        restitution_combine_mode='multiply',
                        static_friction=1.0,
                        dynamic_friction=1.0,
                        restitution=0.0,
                    ),
                ),
            ),
        )
    return cfg


def _inspect_usd_physics(stage) -> dict:
    foot_prims = []
    for prim in stage.Traverse():
        pstr = str(prim.GetPath())
        if 'NFOOT' in pstr and prim.HasAPI(UsdPhysics.CollisionAPI):
            c_api = PhysxSchema.PhysxCollisionAPI(prim)
            entry = {
                'prim_path': pstr,
                'contact_offset': float(c_api.GetContactOffsetAttr().Get()) if c_api.GetContactOffsetAttr() else None,
                'rest_offset': float(c_api.GetRestOffsetAttr().Get()) if c_api.GetRestOffsetAttr() else None,
                'torsional_patch_radius': float(c_api.GetTorsionalPatchRadiusAttr().Get()) if c_api.GetTorsionalPatchRadiusAttr() else None,
            }
            foot_prims.append(entry)
    return {'foot_collision_prims': foot_prims[:6], 'num_foot_collision_prims': len(foot_prims)}


def main():
    dt = 0.005
    decimation = 4
    physx_cfg = sim_utils.PhysxCfg(enable_external_forces_every_iteration=True)
    sim_cfg = sim_utils.SimulationCfg(dt=dt, device='cuda:0', physx=physx_cfg)
    sim = sim_utils.SimulationContext(sim_cfg)
    scene_cfg = _build_scene_cfg(args_cli.step_height, args_cli.tread_width)
    scene = InteractiveScene(scene_cfg)
    sim.reset()

    usd_info = _inspect_usd_physics(sim.stage)

    robot = scene['robot']
    contact_sensor = scene['contact_forces']
    cfg, weights, obs_mean, obs_var, eps = _load_policy(args_cli.policy_dir)

    sim_joint_names = list(robot.joint_names)
    by_sim = ZOE_PARAMS.joint_info_by_sim_name
    ros_names_order = [j['ros'] for j in cfg['joint_order']]
    ros_to_sim = {by_sim[n]['ros_name']: idx for idx, n in enumerate(sim_joint_names)}
    policy_to_sim = [ros_to_sim[r] for r in ros_names_order]

    default_sim_q = torch.zeros((1, len(sim_joint_names)), device=sim.device)
    for idx, sname in enumerate(sim_joint_names):
        default_sim_q[0, idx] = float(by_sim[sname]['default_pos_rad'])

    default_pol_q = np.array(cfg['default_joint_pos_rad'], dtype=np.float32)
    q_min = np.array(cfg['joint_limits_rad']['lower'], dtype=np.float32)
    q_max = np.array(cfg['joint_limits_rad']['upper'], dtype=np.float32)

    # Settle in default pose for 0.5 s
    root_state = robot.data.default_root_state.clone()
    root_state[0, 2] = 0.145
    robot.write_root_state_to_sim(root_state)
    robot.write_joint_state_to_sim(default_sim_q, torch.zeros_like(default_sim_q))
    robot.set_joint_position_target(default_sim_q)
    for _ in range(100):
        robot.write_data_to_sim()
        sim.step()
        scene.update(dt)

    last_action = np.zeros(18, dtype=np.float32)
    prev_target = default_pol_q.copy()
    rate_lim = math.radians(6.0)
    cmd = np.array([0.15, 0.0, 0.0], dtype=np.float32)

    n_ctrl = int(round(args_cli.duration / (dt * decimation)))
    x_hist, z_hist, tilt_hist = [], [], []
    torques_all = []
    foot_fz_all, foot_ft_all, mu_eff_stance = [], [], []

    for _ in range(n_ctrl):
        # Build 63-D policy observation in robot body frame
        ang_vel = robot.data.root_ang_vel_b[0].detach().cpu().numpy()
        proj_grav = robot.data.projected_gravity_b[0].detach().cpu().numpy()
        q_sim = robot.data.joint_pos[0].detach().cpu().numpy()
        dq_sim = robot.data.joint_vel[0].detach().cpu().numpy()
        q_pol = q_sim[policy_to_sim]
        dq_pol = dq_sim[policy_to_sim]

        obs = np.concatenate([
            np.clip(ang_vel * 0.25, -5.0, 5.0),
            proj_grav,
            cmd,
            np.clip(q_pol - default_pol_q, -5.0, 5.0),
            np.clip(dq_pol * 0.05, -5.0, 5.0),
            last_action,
        ]).astype(np.float32)

        raw_act = _infer(obs, weights, obs_mean, obs_var, eps)
        last_action = raw_act.copy()

        raw_target = default_pol_q + 0.50 * raw_act
        delta = np.clip(raw_target - prev_target, -rate_lim, rate_lim)
        target_pol = np.clip(prev_target + delta, q_min, q_max)
        prev_target = target_pol.copy()

        target_sim = default_sim_q.clone()
        for p_idx, s_idx in enumerate(policy_to_sim):
            target_sim[0, s_idx] = float(target_pol[p_idx])

        step_torques = []
        step_fz = []
        step_ft = []
        for _ in range(decimation):
            robot.set_joint_position_target(target_sim)
            robot.write_data_to_sim()
            sim.step()
            scene.update(dt)
            tau = robot.data.applied_torque[0].detach().cpu().numpy()[policy_to_sim]
            step_torques.append(tau)
            cf = contact_sensor.data.net_forces_w[0].detach().cpu().numpy()  # (6, 3)
            fz = cf[:, 2]
            ft = np.hypot(cf[:, 0], cf[:, 1])
            step_fz.append(fz)
            step_ft.append(ft)

        pos = robot.data.root_pos_w[0].detach().cpu().numpy()
        pg = robot.data.projected_gravity_b[0].detach().cpu().numpy()
        tilt_deg = math.degrees(math.acos(float(np.clip(-pg[2], -1.0, 1.0))))
        x_hist.append(float(pos[0]))
        z_hist.append(float(pos[2]))
        tilt_hist.append(float(tilt_deg))
        torques_all.append(np.max(np.abs(np.stack(step_torques, axis=0)), axis=0))
        fz_arr = np.mean(np.stack(step_fz, axis=0), axis=0)
        ft_arr = np.mean(np.stack(step_ft, axis=0), axis=0)
        foot_fz_all.append(fz_arr)
        foot_ft_all.append(ft_arr)
        for fi in range(len(fz_arr)):
            if fz_arr[fi] > 2.0:
                mu_eff_stance.append(float(ft_arr[fi] / fz_arr[fi]))

    torques_np = np.stack(torques_all, axis=0)
    fz_np = np.stack(foot_fz_all, axis=0)
    ft_np = np.stack(foot_ft_all, axis=0)

    out = {
        'sim_dt_s': dt,
        'decimation': decimation,
        'step_height_m': args_cli.step_height,
        'tread_width_m': args_cli.tread_width,
        'duration_s': args_cli.duration,
        'final_x_m': x_hist[-1],
        'net_dx_m': x_hist[-1] - x_hist[0],
        'progress_ratio': (x_hist[-1] - x_hist[0]) / (0.15 * args_cli.duration),
        'final_z_m': z_hist[-1],
        'max_tilt_deg': max(tilt_hist),
        'mean_tilt_deg': float(np.mean(tilt_hist)),
        'torque_peak_abs_nm': float(np.max(torques_np)),
        'torque_rms_nm': float(np.sqrt(np.mean(torques_np ** 2))),
        'torque_sat_frac_ge_2p375nm': float(np.mean(torques_np >= 2.375)),
        'torque_peak_by_group_nm': {
            'coxa': float(np.max(torques_np[:, 0:6])),
            'thigh': float(np.max(torques_np[:, 6:12])),
            'foot': float(np.max(torques_np[:, 12:18])),
        },
        'foot_force_peak_fz_n': float(np.max(fz_np)),
        'foot_force_peak_ft_n': float(np.max(ft_np)),
        'foot_stance_ft_over_fz_p95': float(np.percentile(mu_eff_stance, 95)) if mu_eff_stance else 0.0,
        'foot_stance_ft_over_fz_max': float(np.max(mu_eff_stance)) if mu_eff_stance else 0.0,
        'usd_physics': usd_info,
    }
    os.makedirs(os.path.dirname(os.path.abspath(args_cli.out)), exist_ok=True)
    with open(args_cli.out, 'w', encoding='utf-8') as f:
        json.dump(out, f, indent=2)
    print(json.dumps(out, indent=2))
    sim_app.close()


if __name__ == '__main__':
    main()

