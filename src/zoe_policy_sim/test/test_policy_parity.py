"""Parity tests against `stage2_swtest/reference_rollout.npz` (Gate S0)."""

import os
import numpy as np
import pytest

from zoe_policy_sim.contract import load_and_validate_contract
from zoe_policy_sim.runners import NumpyMLPRunner, OnnxPolicyRunner

POLICY_DIR = os.path.abspath(
    os.path.join(os.path.dirname(__file__), '..', 'policy', 'stage2_swtest')
)


def test_numpy_mlp_parity_with_reference_rollout():
    contract = load_and_validate_contract(POLICY_DIR, sim=True)
    runner = NumpyMLPRunner(
        contract.numpy_path,
        expected_obs_dim=contract.obs_dim,
        expected_act_dim=contract.act_dim,
        action_clip=contract.action_clip,
    )
    ref = np.load(contract.reference_rollout_path, allow_pickle=False)
    obs = ref['obs']
    expected_actions = ref['actions']

    pred_batch = runner(obs)
    max_err_batch = float(np.max(np.abs(pred_batch - expected_actions)))
    mean_err_batch = float(np.mean(np.abs(pred_batch - expected_actions)))

    # Also verify single-step inference matches
    pred_single = np.stack([runner(obs[i]) for i in range(obs.shape[0])], axis=0)
    max_err_single = float(np.max(np.abs(pred_single - expected_actions)))

    print(
        f'\n[GATE S0] NumpyMLPRunner parity (500 steps): '
        f'max_abs_err={max_err_batch:.3e}, mean_abs_err={mean_err_batch:.3e}, '
        f'single_step_max_err={max_err_single:.3e}'
    )
    assert max_err_batch <= 1e-4
    assert max_err_single <= 1e-4


def test_onnx_parity_with_reference_rollout():
    contract = load_and_validate_contract(POLICY_DIR, sim=True)
    try:
        runner = OnnxPolicyRunner(
            contract.onnx_path,
            expected_obs_dim=contract.obs_dim,
            expected_act_dim=contract.act_dim,
            action_clip=contract.action_clip,
        )
    except ImportError:
        pytest.skip('onnxruntime not installed in this Python environment')

    ref = np.load(contract.reference_rollout_path, allow_pickle=False)
    pred = runner(ref['obs'])
    max_err = float(np.max(np.abs(pred - ref['actions'])))
    assert max_err <= 1e-4

