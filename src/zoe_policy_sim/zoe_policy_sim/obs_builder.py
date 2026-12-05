"""63-D Actor observation builder matching Z.O.E. Isaac Lab `deploy.yaml`."""

import math
from typing import Optional, Tuple
import numpy as np

from .contract import PolicyContract


def project_gravity_from_quat_xyzw(qx: float, qy: float, qz: float, qw: float) -> np.ndarray:
    """
    Rotate world gravity `(0, 0, -1)` into the robot body frame via quaternion conjugate.

    Identity quaternion `(0, 0, 0, 1)` returns `(0, 0, -1)`.
    """
    norm = math.sqrt(qx * qx + qy * qy + qz * qz + qw * qw)
    if norm < 1e-6:
        return np.array([0.0, 0.0, -1.0], dtype=np.float32)
    x, y, z, w = qx / norm, qy / norm, qz / norm, qw / norm

    # q^{-1} * [0, 0, -1] * q
    gx = -2.0 * (x * z - w * y)
    gy = -2.0 * (y * z + w * x)
    gz = -(1.0 - 2.0 * (x * x + y * y))
    return np.array([gx, gy, gz], dtype=np.float32)


def ros_to_policy_body_frame(
    ang_vel_ros: np.ndarray,
    proj_gravity_ros: np.ndarray,
    cmd_vel_ros: np.ndarray,
    flip_x_pi: bool = True,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Align upright REP-103 body vectors (`+X` fwd, `+Y` left, `+Z` up) to Isaac USD body frame.

    In `SpdrBot-main/hexapod/hexa.usd`, `base_link` is inverted (`-Z` is UP), so the robot
    is spawned with a 180-deg X roll (`rot_wxyz=(0,1,0,0)`). That transforms body vectors by
    `R_x(pi) = diag(+1, -1, -1)`, so upright `projected_gravity` in policy training inputs is
    `(0, 0, +1)` and positive `vy`/`wz` in REP-103 map to `-vy`/`-wz` in USD `base_link`.
    """
    ang = np.asarray(ang_vel_ros, dtype=np.float32)
    grav = np.asarray(proj_gravity_ros, dtype=np.float32)
    cmd = np.asarray(cmd_vel_ros, dtype=np.float32)
    if not flip_x_pi:
        return ang.copy(), grav.copy(), cmd.copy()
    sign = np.array([1.0, -1.0, -1.0], dtype=np.float32)
    return ang * sign, grav * sign, cmd * sign


def _scale_and_clip(
    vec: np.ndarray,
    scale: float,
    clip: Optional[Tuple[float, float]],
) -> np.ndarray:
    out = np.asarray(vec, dtype=np.float32) * np.float32(scale)
    if clip is not None:
        out = np.clip(out, np.float32(clip[0]), np.float32(clip[1]))
    return out


def build_observation(
    ang_vel: np.ndarray,
    proj_gravity: np.ndarray,
    cmd_vel: np.ndarray,
    joint_pos: np.ndarray,
    joint_vel: np.ndarray,
    prev_raw_action: np.ndarray,
    contract: Optional[PolicyContract] = None,
    default_joint_pos: Optional[np.ndarray] = None,
) -> np.ndarray:
    """
    Assemble the exact 63-D float32 Actor observation vector defined in `deploy.yaml`.

    Blocks:
      [0:3]   base_ang_vel * 0.25, clipped [-5, 5]
      [3:6]   projected_gravity * 1.0
      [6:9]   velocity_commands (vx, vy, wz)
      [9:27]  (joint_pos - default_joint_pos) * 1.0, clipped [-5, 5]
      [27:45] joint_vel * 0.05, clipped [-5, 5]
      [45:63] last_action (un-delayed, un-scaled raw policy output)
    """
    if contract is not None:
        default_pos = np.asarray(contract.default_joint_pos_rad, dtype=np.float32)
        terms = {t.name: t for t in contract.obs_terms}
        ang_scale, ang_clip = terms['base_ang_vel'].scale, terms['base_ang_vel'].clip
        grav_scale, grav_clip = terms['projected_gravity'].scale, terms['projected_gravity'].clip
        cmd_scale, cmd_clip = terms['velocity_commands'].scale, terms['velocity_commands'].clip
        q_scale, q_clip = terms['joint_pos_rel'].scale, terms['joint_pos_rel'].clip
        dq_scale, dq_clip = terms['joint_vel'].scale, terms['joint_vel'].clip
        act_scale, act_clip = terms['last_action'].scale, terms['last_action'].clip
    else:
        if default_joint_pos is None:
            raise ValueError('Either contract or default_joint_pos must be provided')
        default_pos = np.asarray(default_joint_pos, dtype=np.float32)
        ang_scale, ang_clip = 0.25, (-5.0, 5.0)
        grav_scale, grav_clip = 1.0, None
        cmd_scale, cmd_clip = 1.0, None
        q_scale, q_clip = 1.0, (-5.0, 5.0)
        dq_scale, dq_clip = 0.05, (-5.0, 5.0)
        act_scale, act_clip = 1.0, None

    b_ang = _scale_and_clip(ang_vel, ang_scale, ang_clip)
    b_grav = _scale_and_clip(proj_gravity, grav_scale, grav_clip)
    b_cmd = _scale_and_clip(cmd_vel, cmd_scale, cmd_clip)
    b_q = _scale_and_clip(np.asarray(joint_pos, dtype=np.float32) - default_pos, q_scale, q_clip)
    b_dq = _scale_and_clip(joint_vel, dq_scale, dq_clip)
    b_act = _scale_and_clip(prev_raw_action, act_scale, act_clip)

    obs = np.concatenate([b_ang, b_grav, b_cmd, b_q, b_dq, b_act]).astype(np.float32)
    if obs.shape != (63,):
        raise ValueError(f'Expected 63-D observation, got {obs.shape}')
    return obs

