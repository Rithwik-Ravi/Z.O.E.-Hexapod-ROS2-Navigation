"""Contract loader, checksum, joint order, and hardware-safety tests."""

import os
import shutil
import pytest
import yaml

from zoe_policy_sim.contract import (
    EXPECTED_JOINT_ORDER,
    load_and_validate_contract,
)

POLICY_DIR = os.path.abspath(
    os.path.join(os.path.dirname(__file__), '..', 'policy', 'stage2_swtest')
)


def test_load_valid_contract_in_sim_mode():
    contract = load_and_validate_contract(POLICY_DIR, sim=True)
    assert list(contract.joint_names) == EXPECTED_JOINT_ORDER
    assert contract.obs_dim == 63
    assert contract.act_dim == 18
    assert contract.control_hz == 50.0
    assert contract.action_scale == 0.5
    assert contract.sim_only is True


def test_not_for_hardware_refused_when_sim_false():
    with pytest.raises(PermissionError):
        load_and_validate_contract(POLICY_DIR, sim=False)


def test_checksum_mismatch_refused(tmp_path):
    dst = tmp_path / 'stage2_swtest'
    shutil.copytree(POLICY_DIR, dst)
    with open(dst / 'deploy.yaml', 'a', encoding='utf-8') as f:
        f.write('\n# tampered\n')
    with pytest.raises(ValueError, match='Checksum mismatch'):
        load_and_validate_contract(str(dst), sim=True, verify_sha256=True)


def test_joint_order_mismatch_refused(tmp_path):
    dst = tmp_path / 'stage2_swtest'
    shutil.copytree(POLICY_DIR, dst)
    deploy_file = dst / 'deploy.yaml'
    with open(deploy_file, 'r', encoding='utf-8') as f:
        data = yaml.safe_load(f)
    data['joint_order'][0], data['joint_order'][1] = data['joint_order'][1], data['joint_order'][0]
    with open(deploy_file, 'w', encoding='utf-8') as f:
        yaml.safe_dump(data, f)
    with pytest.raises(ValueError, match='Joint order mismatch'):
        load_and_validate_contract(str(dst), sim=True, verify_sha256=False)


def test_obs_dim_mismatch_refused(tmp_path):
    dst = tmp_path / 'stage2_swtest'
    shutil.copytree(POLICY_DIR, dst)
    deploy_file = dst / 'deploy.yaml'
    with open(deploy_file, 'r', encoding='utf-8') as f:
        data = yaml.safe_load(f)
    data['obs_spec'][0]['dim'] = 4
    with open(deploy_file, 'w', encoding='utf-8') as f:
        yaml.safe_dump(data, f)
    with pytest.raises(ValueError, match='obs_spec mismatch'):
        load_and_validate_contract(str(dst), sim=True, verify_sha256=False)


def test_name_based_reordering():
    contract = load_and_validate_contract(POLICY_DIR, sim=True)
    leg_grouped = [
        f'{prefix}{leg}_joint'
        for leg in range(1, 7)
        for prefix in ('NCCUP', 'NTHIGH', 'NFOOT')
    ]
    vec = list(range(18))
    reordered = contract.reorder_to_target(vec, leg_grouped)
    # In contract order, index 1 is NCCUP1_joint, index 7 is NTHIGH1_joint, index 13 is NFOOT1_joint
    assert reordered[0:3] == [1.0, 7.0, 13.0]

