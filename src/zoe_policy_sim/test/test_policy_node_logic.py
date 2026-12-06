"""Pure-Python unit tests for PolicyStepCore state machine & fault guards (no Gazebo)."""

import math
import os
import numpy as np

from zoe_policy_sim.contract import load_and_validate_contract
from zoe_policy_sim.runners import NumpyMLPRunner
from zoe_policy_sim.zoe_policy_node import PolicyStepCore

POLICY_DIR = os.path.abspath(
    os.path.join(os.path.dirname(__file__), '..', 'policy', 'stage2_swtest')
)


def _make_core(delay_steps: int = 0, stand_ramp_sec: float = 1.0) -> PolicyStepCore:
    contract = load_and_validate_contract(POLICY_DIR, sim=True, verify_sha256=True)
    runner = NumpyMLPRunner(
        contract.numpy_path,
        expected_obs_dim=contract.obs_dim,
        expected_act_dim=contract.act_dim,
        action_clip=contract.action_clip,
    )
    return PolicyStepCore(
        contract=contract,
        runner=runner,
        delay_steps=delay_steps,
        stand_ramp_sec=stand_ramp_sec,
        stale_timeout_sec=0.25,
        tilt_fault_deg=50.0,
        flip_x_pi=True,
    )


def test_stand_ramp_transitions_to_walk_and_steps():
    core = _make_core(delay_steps=0, stand_ramp_sec=0.2)
    q0 = np.zeros(18, dtype=np.float32)
    dq0 = np.zeros(18, dtype=np.float32)
    ang0 = np.zeros(3, dtype=np.float32)
    quat_level = (0.0, 0.0, 0.0, 1.0)

    # Waiting when sim clock == 0
    cmd, tel = core.tick(0.0, q0, dq0, 0.0, ang0, quat_level, 0.0)
    assert cmd is None
    assert tel['waiting_for_sensors'] is True

    # t=1.0 -> STAND starts
    cmd, tel = core.tick(1.0, q0, dq0, 1.0, ang0, quat_level, 1.0)
    assert core.mode == 'STAND'
    assert np.allclose(cmd, q0, atol=1e-6)

    # t=1.1 -> halfway ramp to default_pos
    cmd, tel = core.tick(1.1, q0, dq0, 1.1, ang0, quat_level, 1.1)
    assert core.mode == 'STAND'
    assert abs(float(cmd[12]) - (-math.pi / 4.0)) < 1e-4

    # t=1.2 -> ramp complete -> WALK
    cmd, tel = core.tick(1.2, core.default_pos.copy(), dq0, 1.2, ang0, quat_level, 1.2)
    assert core.mode == 'WALK'
    assert np.allclose(cmd, core.default_pos, atol=1e-6)

    # Next tick runs policy inference and respects flip_x_pi (obs_gravity_z == +1.0)
    core.cmd_handler.set_command(0.15, 0.0, 0.0, now_sec=1.22)
    cmd, tel = core.tick(1.22, core.default_pos.copy(), dq0, 1.22, ang0, quat_level, 1.22)
    assert core.mode == 'WALK'
    assert tel['step'] == 1
    assert abs(tel['obs_gravity_z'] - 1.0) < 1e-6
    assert np.all(np.isfinite(cmd))


def test_fault_on_stale_sensor_tilt_and_reset():
    core = _make_core(stand_ramp_sec=0.1)
    q_def = core.default_pos.copy()
    dq0 = np.zeros(18, dtype=np.float32)
    ang0 = np.zeros(3, dtype=np.float32)
    quat_level = (0.0, 0.0, 0.0, 1.0)

    core.tick(1.0, q_def, dq0, 1.0, ang0, quat_level, 1.0)
    core.tick(1.1, q_def, dq0, 1.1, ang0, quat_level, 1.1)
    assert core.mode == 'WALK'

    # Stale IMU > 0.25s -> FAULT
    cmd, tel = core.tick(1.5, q_def, dq0, 1.5, ang0, quat_level, 1.1)
    assert core.mode == 'FAULT'
    assert 'stale_imu' in core.fault_reason
    assert np.allclose(cmd, q_def)

    # RESET clears fault back to STAND
    assert core.request_mode('RESET') is True
    assert core.mode == 'STAND'

    # Enter WALK then test excessive tilt (90 deg roll)
    core.tick(2.0, q_def, dq0, 2.0, ang0, quat_level, 2.0)
    core.tick(2.1, q_def, dq0, 2.1, ang0, quat_level, 2.1)
    assert core.mode == 'WALK'

    s45 = math.sin(math.radians(45.0))  # 90 deg roll: qx = sin(45), qw = cos(45)
    cmd, tel = core.tick(2.12, q_def, dq0, 2.12, ang0, (s45, 0.0, 0.0, s45), 2.12)
    assert core.mode == 'FAULT'
    assert 'excessive_tilt' in core.fault_reason

