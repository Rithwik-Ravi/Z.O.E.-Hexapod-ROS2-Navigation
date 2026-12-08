"""Unit tests for B3 obs_noise / d=3 hooks and B7 hardware-like sensor impairment model."""

import math
import os
import numpy as np

from zoe_policy_sim.contract import load_and_validate_contract
from zoe_policy_sim.runners import NumpyMLPRunner
from zoe_policy_sim.sensor_impairment import (
    HardwareSensorImpairmentConfig,
    HardwareSensorImpairmentModel,
)
from zoe_policy_sim.zoe_policy_node import PolicyStepCore

POLICY_DIR = os.path.abspath(
    os.path.join(os.path.dirname(__file__), '..', 'policy', 'stage2_swtest')
)


def test_12bit_quantization_and_filtered_diff_velocity():
    cfg = HardwareSensorImpairmentConfig(
        enabled=True,
        seed=42,
        quant_bits=12,
        diff_vel_enabled=True,
        diff_vel_alpha=0.5,
        diff_min_dt_sec=0.015,
        packet_drop_prob=0.0,
        latency_min_ms=0.0,
        latency_max_ms=0.0,
        gyro_bias_max_rad_s=0.0,
        tilt_error_deg=0.0,
        imu_gyro_noise_std=0.0,
        imu_grav_noise_std=0.0,
    )
    m = HardwareSensorImpairmentModel(cfg)
    expected_step = 2.0 * math.pi / 4096.0
    assert abs(math.degrees(expected_step) - 0.087890625) < 1e-6

    q0 = np.zeros(18, dtype=np.float32)
    v_fake = np.full(18, 99.0, dtype=np.float32)  # must be ignored by diff_vel
    m.push_joint_state(1.00, q0, v_fake)
    m.push_joint_state(1.02, q0 + 0.04, v_fake)  # true vel = 2.0 rad/s over 20 ms
    pos, vel, js_t, _, _, _ = m.poll(1.02)
    assert pos is not None and vel is not None
    assert abs(js_t - 1.02) < 1e-6
    assert np.all(np.abs(pos - (round(0.04 / expected_step) * expected_step)) < 1e-5)
    # Filtered diff with alpha=0.5 from initial 0.0 gives ~1.0 rad/s (never v_fake=99)
    assert np.all((vel > 0.8) & (vel < 1.2))


def test_latency_queue_and_packet_drop_and_imu_tilt_bias():
    cfg = HardwareSensorImpairmentConfig(
        enabled=True,
        seed=7,
        quant_bits=0,
        diff_vel_enabled=False,
        packet_drop_prob=0.10,
        latency_min_ms=20.0,
        latency_max_ms=20.0,
        imu_gyro_noise_std=0.0,
        imu_grav_noise_std=0.0,
        gyro_bias_max_rad_s=0.05,
        tilt_error_deg=3.0,
    )
    m = HardwareSensorImpairmentModel(cfg)
    assert np.all(np.abs(m.gyro_bias) <= 0.05)
    assert abs(m.mount_roll_deg) <= 3.0 and abs(m.mount_pitch_deg) <= 3.0

    # Push 1000 packets with p=0.10 drop and confirm drops occur in plausible range (60..140)
    q = np.zeros(18, dtype=np.float32)
    for k in range(1000):
        t = 1.0 + k * 0.01
        m.push_joint_state(t, q, q)
    assert 60 <= m.js_drop_count <= 140

    # Zero-drop latency test: pushed at t=10.0, not visible at 10.015, visible at 10.025
    cfg2 = HardwareSensorImpairmentConfig(
        enabled=True, seed=9, packet_drop_prob=0.0, latency_min_ms=20.0, latency_max_ms=20.0,
        gyro_bias_max_rad_s=0.0, tilt_error_deg=3.0, imu_gyro_noise_std=0.0, imu_grav_noise_std=0.0,
    )
    m2 = HardwareSensorImpairmentModel(cfg2)
    m2.push_imu(10.0, np.array([0.0, 0.0, 0.0], dtype=np.float32), np.array([0.0, 0.0, -1.0], dtype=np.float32))
    _, _, _, g1, gr1, t1 = m2.poll(10.015)
    assert g1 is None and gr1 is None and t1 < 0.0
    _, _, _, g2, gr2, t2 = m2.poll(10.025)
    assert g2 is not None and gr2 is not None and abs(t2 - 10.020) < 1e-6
    # Tilted gravity vector must remain unit norm with tilt within sqrt(2)*3 deg
    assert abs(float(np.linalg.norm(gr2)) - 1.0) < 1e-5
    tilt_deg = math.degrees(math.acos(max(-1.0, min(1.0, -float(gr2[2])))))
    assert 0.0 < tilt_deg <= 4.3


def test_policy_core_delay3_and_obs_noise_scale():
    contract = load_and_validate_contract(POLICY_DIR, sim=True)
    runner = NumpyMLPRunner(
        contract.numpy_path,
        expected_obs_dim=contract.obs_dim,
        expected_act_dim=contract.act_dim,
        action_clip=contract.action_clip,
    )
    core = PolicyStepCore(
        contract=contract,
        runner=runner,
        delay_steps=3,
        stand_ramp_sec=0.1,
        obs_noise_scale=2.0,
        rng_seed=123,
    )
    assert core.action_pipeline.delay_steps == 3
    q = np.array(contract.default_joint_pos_rad, dtype=np.float32)
    dq = np.zeros(18, dtype=np.float32)
    ang = np.zeros(3, dtype=np.float32)
    grav = np.array([0.0, 0.0, -1.0], dtype=np.float32)
    # Ramp to WALK and execute one inference step with direct proj_gravity_ros
    core.tick(1.0, q, dq, 1.0, ang, None, 1.0, proj_gravity_ros=grav)
    core.tick(1.2, q, dq, 1.2, ang, None, 1.2, proj_gravity_ros=grav)
    assert core.mode == 'WALK'
    qt, tel = core.tick(1.22, q, dq, 1.22, ang, None, 1.22, proj_gravity_ros=grav)
    assert qt is not None and tel['mode'] == 'WALK'

