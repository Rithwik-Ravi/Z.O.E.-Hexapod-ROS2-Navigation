"""Velocity command clamping, slew-rate limiting, and timeout handler for Z.O.E. policy."""

from typing import Tuple
import numpy as np


# Training command ranges from `SpdrBot-main/.../zoe_deploy/params.py:122-124`
# Note: `stage2_swtest/deploy.yaml` exported Stage 2 traversal-only `command_limits`
# (`vx [0.1, 0.25], vy [-0.1, 0.1], wz [-0.3, 0.3]`), which is an export defect for
# standing/backward/full-yaw teleop; training ranges are used here.
TRAIN_VX_RANGE: Tuple[float, float] = (-0.25, 0.30)
TRAIN_VY_RANGE: Tuple[float, float] = (-0.20, 0.20)
TRAIN_WZ_RANGE: Tuple[float, float] = (-0.60, 0.60)


class CommandHandler:
    """Clamps, slew-limits, and times out `(vx, vy, wz)` velocity commands at 50 Hz."""

    def __init__(
        self,
        vx_range: Tuple[float, float] = TRAIN_VX_RANGE,
        vy_range: Tuple[float, float] = TRAIN_VY_RANGE,
        wz_range: Tuple[float, float] = TRAIN_WZ_RANGE,
        max_accel: Tuple[float, float, float] = (0.8, 0.6, 1.5),
        timeout_sec: float = 0.5,
        dt: float = 0.02,
    ):
        self.vx_range = vx_range
        self.vy_range = vy_range
        self.wz_range = wz_range
        self.max_step_delta = np.asarray(max_accel, dtype=np.float32) * np.float32(dt)
        self.timeout_sec = float(timeout_sec)

        self.target_cmd = np.zeros(3, dtype=np.float32)
        self.current_cmd = np.zeros(3, dtype=np.float32)
        self.last_cmd_time_sec: float = -1e9

    def set_command(self, vx: float, vy: float, wz: float, now_sec: float) -> None:
        """Clamp an incoming velocity command to the training envelope and timestamp it."""
        self.target_cmd[0] = float(np.clip(vx, self.vx_range[0], self.vx_range[1]))
        self.target_cmd[1] = float(np.clip(vy, self.vy_range[0], self.vy_range[1]))
        self.target_cmd[2] = float(np.clip(wz, self.wz_range[0], self.wz_range[1]))
        self.last_cmd_time_sec = float(now_sec)

    def reset(self) -> None:
        """Zero both target and slew-filtered commands."""
        self.target_cmd[:] = 0.0
        self.current_cmd[:] = 0.0
        self.last_cmd_time_sec = -1e9

    def step(self, now_sec: float) -> np.ndarray:
        """Advance command filter by one control step; zero target after timeout."""
        if (float(now_sec) - self.last_cmd_time_sec) > self.timeout_sec:
            self.target_cmd[:] = 0.0

        delta = np.clip(
            self.target_cmd - self.current_cmd,
            -self.max_step_delta,
            self.max_step_delta,
        )
        self.current_cmd = (self.current_cmd + delta).astype(np.float32)
        return self.current_cmd.copy()

