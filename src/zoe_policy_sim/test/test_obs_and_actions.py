"""Unit tests for 63-D obs builder, ActionPipeline (d=0,1,2), and CommandHandler."""

import math
import os
import numpy as np

from zoe_policy_sim.action_pipeline import ActionPipeline
from zoe_policy_sim.command_handler import CommandHandler
from zoe_policy_sim.contract import load_and_validate_contract
from zoe_policy_sim.obs_builder import (
    build_observation,
    project_gravity_from_quat_xyzw,
    ros_to_policy_body_frame,
)

POLICY_DIR = os.path.abspath(
    os.path.join(os.path.dirname(__file__), '..', 'policy', 'stage2_swtest')
)


def test_projected_gravity_and_frame_flip():
    # Level REP-103 base_link -> projected gravity (0, 0, -1)
    g_level = project_gravity_from_quat_xyzw(0.0, 0.0, 0.0, 1.0)
    assert np.allclose(g_level, [0.0, 0.0, -1.0], atol=1e-6)

    # 180-deg roll -> (0, 0, +1)
    g_flipped = project_gravity_from_quat_xyzw(1.0, 0.0, 0.0, 0.0)
    assert np.allclose(g_flipped, [0.0, 0.0, 1.0], atol=1e-6)

    # ROS->USD policy body alignment flips Y and Z
    ang, grav, cmd = ros_to_policy_body_frame(
        np.array([0.4, 0.8, 1.2]),
        g_level,
        np.array([0.15, 0.12, 0.40]),
        flip_x_pi=True,
    )
    assert np.allclose(ang, [0.4, -0.8, -1.2])
    assert np.allclose(grav, [0.0, 0.0, 1.0])
    assert np.allclose(cmd, [0.15, -0.12, -0.40])


def test_observation_blocks_scaling_and_clipping():
    contract = load_and_validate_contract(POLICY_DIR, sim=True)
    default_q = np.array(contract.default_joint_pos_rad, dtype=np.float32)

    obs = build_observation(
        ang_vel=np.array([4.0, -40.0, 2.0]),       # *0.25 -> [1.0, -10->-5, 0.5]
        proj_gravity=np.array([0.0, 0.0, 1.0]),
        cmd_vel=np.array([0.15, -0.1, 0.3]),
        joint_pos=default_q + np.linspace(-0.2, 0.2, 18, dtype=np.float32),
        joint_vel=np.full(18, 200.0, dtype=np.float32),  # *0.05 -> 10 -> clipped to 5.0
        prev_raw_action=np.full(18, -0.35, dtype=np.float32),
        contract=contract,
    )
    assert obs.shape == (63,)
    assert np.allclose(obs[0:3], [1.0, -5.0, 0.5], atol=1e-6)
    assert np.allclose(obs[3:6], [0.0, 0.0, 1.0], atol=1e-6)
    assert np.allclose(obs[6:9], [0.15, -0.1, 0.3], atol=1e-6)
    assert np.allclose(obs[9:27], np.linspace(-0.2, 0.2, 18), atol=1e-6)
    assert np.allclose(obs[27:45], 5.0, atol=1e-6)
    assert np.allclose(obs[45:63], -0.35, atol=1e-6)


def test_action_pipeline_delays_rate_limit_and_reset():
    default_q = np.zeros(18, dtype=np.float32)
    rate = math.radians(6.0)

    # Hand-computed test for delay = 0, 1, 2
    # Step 0: raw = +1.0 -> target_undelayed = +0.5
    # Step 1: raw = 0.0  -> target_undelayed = 0.0
    # Step 2: raw = 0.0  -> target_undelayed = 0.0
    a0 = np.ones(18, dtype=np.float32)
    az = np.zeros(18, dtype=np.float32)

    # d = 0: immediate response, clamped to +rate on step 0, then ramps down by -rate
    p0 = ActionPipeline(default_q, action_scale=0.5, rate_limit_rad=rate, max_delay_steps=2, delay_steps=0)
    out0 = p0.step(a0)
    assert np.allclose(out0, rate, atol=1e-6)
    assert np.allclose(p0.last_raw_action, 1.0)
    out1 = p0.step(az)
    assert np.allclose(out1, 0.0, atol=1e-6)
    assert np.allclose(p0.last_raw_action, 0.0)

    # d = 1: step 0 sees initial buffer[1]=0 -> out=0; step 1 sees buffer[1]=0.5 -> out=+rate
    p1 = ActionPipeline(default_q, action_scale=0.5, rate_limit_rad=rate, max_delay_steps=2, delay_steps=1)
    assert np.allclose(p1.step(a0), 0.0, atol=1e-6)
    assert np.allclose(p1.last_raw_action, 1.0)  # raw action stored immediately without delay
    assert np.allclose(p1.step(az), rate, atol=1e-6)
    assert np.allclose(p1.step(az), 0.0, atol=1e-6)

    # d = 2: step 0 & 1 see buffer[2]=0; step 2 sees buffer[2]=0.5 -> out=+rate
    p2 = ActionPipeline(default_q, action_scale=0.5, rate_limit_rad=rate, max_delay_steps=2, delay_steps=2)
    assert np.allclose(p2.step(a0), 0.0, atol=1e-6)
    assert np.allclose(p2.step(az), 0.0, atol=1e-6)
    assert np.allclose(p2.step(az), rate, atol=1e-6)
    assert np.allclose(p2.step(az), 0.0, atol=1e-6)

    # Rate limit is relative to previous RATE-LIMITED target across consecutive steps
    p_ramp = ActionPipeline(default_q, action_scale=0.5, rate_limit_rad=rate, max_delay_steps=2, delay_steps=0)
    s0 = p_ramp.step(a0)
    s1 = p_ramp.step(a0)
    assert np.allclose(s0, rate, atol=1e-6)
    assert np.allclose(s1, 2.0 * rate, atol=1e-6)

    # Reset restores default pose & zeros last_raw_action
    p_ramp.reset(delay_steps=1)
    assert p_ramp.delay_steps == 1
    assert np.allclose(p_ramp.prev_targets, default_q)
    assert np.allclose(p_ramp.last_raw_action, 0.0)


def test_command_handler_training_bounds_slew_and_timeout():
    ch = CommandHandler(max_accel=(1.0, 1.0, 2.0), timeout_sec=0.5, dt=0.02)
    ch.set_command(vx=0.9, vy=-0.9, wz=2.0, now_sec=1.0)
    # Clamped to training bounds: vx <= 0.30, vy >= -0.20, wz <= 0.60
    assert np.allclose(ch.target_cmd, [0.30, -0.20, 0.60], atol=1e-6)

    # Slew-limited per 20 ms step: dvx=0.02, dvy=-0.02, dwz=0.04
    c0 = ch.step(now_sec=1.02)
    assert np.allclose(c0, [0.02, -0.02, 0.04], atol=1e-6)

    # After 0.5 s timeout, target resets to 0 and slews back toward zero
    c_timeout = ch.step(now_sec=1.51)
    assert np.allclose(ch.target_cmd, [0.0, 0.0, 0.0], atol=1e-6)
    assert np.allclose(c_timeout, [0.0, 0.0, 0.0], atol=1e-6)

