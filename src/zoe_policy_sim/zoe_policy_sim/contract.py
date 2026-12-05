"""Contract loader and validator for Z.O.E. Hexapod Isaac Lab deploy exports."""

from dataclasses import dataclass
import hashlib
import math
import os
from typing import Dict, List, Optional, Tuple
import yaml


EXPECTED_JOINT_ORDER: List[str] = [
    'NCCUP6_joint', 'NCCUP1_joint', 'NCCUP5_joint',
    'NCCUP4_joint', 'NCCUP3_joint', 'NCCUP2_joint',
    'NTHIGH6_joint', 'NTHIGH1_joint', 'NTHIGH5_joint',
    'NTHIGH4_joint', 'NTHIGH3_joint', 'NTHIGH2_joint',
    'NFOOT6_joint', 'NFOOT1_joint', 'NFOOT5_joint',
    'NFOOT4_joint', 'NFOOT3_joint', 'NFOOT2_joint',
]

EXPECTED_OBS_TERMS: List[Tuple[str, int, Optional[float]]] = [
    ('base_ang_vel', 3, 0.25),
    ('projected_gravity', 3, 1.0),
    ('velocity_commands', 3, None),
    ('joint_pos_rel', 18, 1.0),
    ('joint_vel', 18, 0.05),
    ('last_action', 18, None),
]


@dataclass(frozen=True)
class ObsTermSpec:
    """Validated observation term specification."""

    name: str
    dim: int
    scale: float
    clip: Optional[Tuple[float, float]]


@dataclass(frozen=True)
class PolicyContract:
    """Validated deployment contract parsed from `deploy.yaml`."""

    policy_dir: str
    onnx_path: str
    numpy_path: str
    reference_rollout_path: str
    control_hz: float
    action_scale: float
    action_clip: Optional[Tuple[float, float]]
    joint_names: Tuple[str, ...]
    default_joint_pos_rad: Tuple[float, ...]
    joint_limits_lower: Tuple[float, ...]
    joint_limits_upper: Tuple[float, ...]
    obs_terms: Tuple[ObsTermSpec, ...]
    obs_dim: int
    act_dim: int
    export_command_limits: Dict[str, Tuple[float, float]]
    actuator_status: str
    sim_only: bool

    def joint_index_map(self, target_names: List[str]) -> List[int]:
        """
        Return index list mapping `target_names` into this contract's joint order.

        For each joint `j` in `self.joint_names`, `result[i]` is the index in
        `target_names` corresponding to `self.joint_names[i]`.
        """
        lookup = {name: idx for idx, name in enumerate(target_names)}
        missing = [name for name in self.joint_names if name not in lookup]
        if missing:
            raise KeyError(f'Missing joints in target list: {missing}')
        return [lookup[name] for name in self.joint_names]

    def reorder_to_target(self, values_policy_order, target_names: List[str]) -> List[float]:
        """Reorder an 18-element policy-order vector into `target_names` order by name."""
        if len(values_policy_order) != self.act_dim:
            raise ValueError(f'Expected {self.act_dim} values, got {len(values_policy_order)}')
        by_name = dict(zip(self.joint_names, values_policy_order))
        missing = [name for name in target_names if name not in by_name]
        if missing:
            raise KeyError(f'Target joint names not in policy contract: {missing}')
        return [float(by_name[name]) for name in target_names]


def _sha256_file(path: str) -> str:
    """Compute hex SHA-256 digest for a file."""
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(65536), b''):
            h.update(chunk)
    return h.hexdigest()


def verify_checksums(policy_dir: str, manifest_name: str = 'SHA256SUMS') -> None:
    """Verify SHA-256 digests listed in `SHA256SUMS` inside `policy_dir`."""
    manifest_path = os.path.join(policy_dir, manifest_name)
    if not os.path.isfile(manifest_path):
        raise FileNotFoundError(f'Checksum manifest not found: {manifest_path}')

    entries: Dict[str, str] = {}
    with open(manifest_path, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith('#'):
                continue
            parts = line.split()
            if len(parts) < 2:
                raise ValueError(f'Malformed SHA256SUMS line: {line}')
            digest, filename = parts[0].lower(), parts[-1].lstrip('*')
            entries[filename] = digest

    required = {'deploy.yaml', 'policy_mlp.npz', 'policy.onnx', 'reference_rollout.npz'}
    missing = required - set(entries.keys())
    if missing:
        raise ValueError(f'SHA256SUMS missing entries for: {sorted(missing)}')

    for filename, expected_digest in entries.items():
        fpath = os.path.join(policy_dir, filename)
        if not os.path.isfile(fpath):
            raise FileNotFoundError(f'Artifact listed in SHA256SUMS not found: {fpath}')
        actual = _sha256_file(fpath)
        if actual != expected_digest:
            raise ValueError(
                f'Checksum mismatch for {filename}: expected {expected_digest}, got {actual}'
            )


def load_and_validate_contract(
    policy_dir: str,
    sim: bool = False,
    verify_sha256: bool = True,
) -> PolicyContract:
    """
    Load `deploy.yaml` from `policy_dir` and enforce all Z.O.E. RL contract invariants.

    Refuses to run on checksum mismatch, joint order/dimension mismatch, or when a
    `NOT_FOR_HARDWARE` export is loaded with `sim=False`.
    """
    policy_dir = os.path.abspath(policy_dir)
    if verify_sha256:
        verify_checksums(policy_dir)

    deploy_path = os.path.join(policy_dir, 'deploy.yaml')
    if not os.path.isfile(deploy_path):
        raise FileNotFoundError(f'deploy.yaml not found in {policy_dir}')

    with open(deploy_path, 'r', encoding='utf-8') as f:
        raw = yaml.safe_load(f) or {}

    if int(raw.get('schema_version', -1)) != 1:
        raise ValueError(f"Unsupported deploy.yaml schema_version: {raw.get('schema_version')}")

    actuator_status = str(raw.get('actuator_assumptions', {}).get('status', 'UNKNOWN'))
    sim_only = actuator_status.upper().startswith('NOT_FOR_HARDWARE')
    if sim_only and not sim:
        raise PermissionError(
            f'Policy export status is {actuator_status}; refusing to run without sim:=true'
        )

    pol_cfg = raw.get('policy', {})
    control_hz = float(pol_cfg.get('control_hz', 0.0))
    if abs(control_hz - 50.0) > 1e-6:
        raise ValueError(f'Expected control_hz == 50, got {control_hz}')

    action_scale = float(pol_cfg.get('action_scale', 0.0))
    if abs(action_scale - 0.5) > 1e-6:
        raise ValueError(f'Expected action_scale == 0.5, got {action_scale}')

    raw_clip = pol_cfg.get('action_clip', None)
    action_clip = (float(raw_clip[0]), float(raw_clip[1])) if raw_clip is not None else None

    joint_entries = raw.get('joint_order', [])
    if len(joint_entries) != 18:
        raise ValueError(f'Expected 18 joints in deploy.yaml, got {len(joint_entries)}')
    joint_names = [str(entry['ros']) for entry in joint_entries]
    if joint_names != EXPECTED_JOINT_ORDER:
        raise ValueError(
            f'Joint order mismatch.\nExpected: {EXPECTED_JOINT_ORDER}\nGot:      {joint_names}'
        )

    defaults = [float(x) for x in raw.get('default_joint_pos_rad', [])]
    if len(defaults) != 18:
        raise ValueError(f'Expected 18 default_joint_pos_rad entries, got {len(defaults)}')
    expected_defaults = [0.0] * 12 + [-math.pi / 2.0] * 6
    if any(abs(a - b) > 1e-5 for a, b in zip(defaults, expected_defaults)):
        raise ValueError(f'Unexpected default_joint_pos_rad: {defaults}')

    limits = raw.get('joint_limits_rad', {})
    lower = [float(x) for x in limits.get('lower', [])]
    upper = [float(x) for x in limits.get('upper', [])]
    if len(lower) != 18 or len(upper) != 18:
        raise ValueError(f'Expected 18 lower/upper limits, got {len(lower)}/{len(upper)}')

    obs_raw = raw.get('obs_spec', [])
    if len(obs_raw) != len(EXPECTED_OBS_TERMS):
        raise ValueError(f'Expected {len(EXPECTED_OBS_TERMS)} obs_spec entries, got {len(obs_raw)}')

    obs_terms: List[ObsTermSpec] = []
    obs_dim = 0
    for item, (exp_name, exp_dim, exp_scale) in zip(obs_raw, EXPECTED_OBS_TERMS):
        name = str(item.get('name', ''))
        dim = int(item.get('dim', -1))
        scale = float(item.get('scale', 1.0))
        if name != exp_name or dim != exp_dim:
            raise ValueError(
                f'obs_spec mismatch: expected ({exp_name}, {exp_dim}), got ({name}, {dim})'
            )
        if exp_scale is not None and abs(scale - exp_scale) > 1e-6:
            raise ValueError(f'obs_spec scale mismatch for {name}: expected {exp_scale}, got {scale}')
        clip_raw = item.get('clip', None)
        clip = (float(clip_raw[0]), float(clip_raw[1])) if clip_raw is not None else None
        obs_terms.append(ObsTermSpec(name=name, dim=dim, scale=scale, clip=clip))
        obs_dim += dim

    if obs_dim != 63:
        raise ValueError(f'Expected total obs_dim == 63, got {obs_dim}')

    cmd_lim_raw = raw.get('command_limits', {})
    cmd_limits = {
        k: (float(v[0]), float(v[1]))
        for k, v in cmd_lim_raw.items()
        if isinstance(v, (list, tuple)) and len(v) == 2
    }

    return PolicyContract(
        policy_dir=policy_dir,
        onnx_path=os.path.join(policy_dir, str(pol_cfg.get('onnx', 'policy.onnx'))),
        numpy_path=os.path.join(policy_dir, str(pol_cfg.get('numpy', 'policy_mlp.npz'))),
        reference_rollout_path=os.path.join(policy_dir, 'reference_rollout.npz'),
        control_hz=control_hz,
        action_scale=action_scale,
        action_clip=action_clip,
        joint_names=tuple(joint_names),
        default_joint_pos_rad=tuple(defaults),
        joint_limits_lower=tuple(lower),
        joint_limits_upper=tuple(upper),
        obs_terms=tuple(obs_terms),
        obs_dim=obs_dim,
        act_dim=18,
        export_command_limits=cmd_limits,
        actuator_status=actuator_status,
        sim_only=sim_only,
    )

