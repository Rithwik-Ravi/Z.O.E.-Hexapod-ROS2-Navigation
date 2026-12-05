"""Action delay buffer and rate limiter matching Isaac Lab `DelayedRateLimitedJointPositionAction`."""

import math
from typing import Optional
import numpy as np


class ActionPipeline:
    """
    Exact NumPy port of `DelayedRateLimitedJointPositionAction` (`zoe_deploy/mdp/actions.py`).

    Pipeline per 50 Hz step:
      1. Store raw policy output `last_raw_action = raw_action.copy()` for next `last_action` obs.
      2. Compute `target_undelayed = default_pos + action_scale * raw_action`.
      3. Shift delay ring buffer and read `delayed_target = buffer[delay_steps]`.
      4. Clamp step delta relative to previous RATE-LIMITED target `prev_targets`:
         `delta = clip(delayed_target - prev_targets, -rate_limit_rad, +rate_limit_rad)`
         `processed = prev_targets + delta`
      5. Optionally clamp `processed` to `[joint_limits_lower, joint_limits_upper]`.
      6. Save `prev_targets = processed.copy()`.
    """

    def __init__(
        self,
        default_pos: np.ndarray,
        action_scale: float = 0.5,
        rate_limit_rad: float = math.radians(6.0),
        max_delay_steps: int = 2,
        delay_steps: int = 0,
        joint_limits_lower: Optional[np.ndarray] = None,
        joint_limits_upper: Optional[np.ndarray] = None,
    ):
        self.default_pos = np.asarray(default_pos, dtype=np.float32).copy()
        self.num_joints = self.default_pos.shape[0]
        self.action_scale = float(action_scale)
        self.rate_limit_rad = float(rate_limit_rad)
        self.max_delay_steps = int(max_delay_steps)
        if not (0 <= delay_steps <= self.max_delay_steps):
            raise ValueError(f'delay_steps={delay_steps} must be in [0, {self.max_delay_steps}]')
        self.delay_steps = int(delay_steps)

        self.lower = (
            np.asarray(joint_limits_lower, dtype=np.float32)
            if joint_limits_lower is not None else None
        )
        self.upper = (
            np.asarray(joint_limits_upper, dtype=np.float32)
            if joint_limits_upper is not None else None
        )

        self.buffer_len = self.max_delay_steps + 1
        self.action_buffer = np.zeros((self.buffer_len, self.num_joints), dtype=np.float32)
        self.prev_targets = np.zeros(self.num_joints, dtype=np.float32)
        self.last_raw_action = np.zeros(self.num_joints, dtype=np.float32)
        self.total_clipped_joints = 0
        self.total_commanded_joints = 0
        self.reset(delay_steps=self.delay_steps)

    def reset(
        self,
        delay_steps: Optional[int] = None,
        initial_pos: Optional[np.ndarray] = None,
    ) -> None:
        """Reset delay buffer, `prev_targets`, and `last_raw_action` (matches `actions.py:reset`)."""
        if delay_steps is not None:
            if not (0 <= delay_steps <= self.max_delay_steps):
                raise ValueError(f'delay_steps={delay_steps} must be in [0, {self.max_delay_steps}]')
            self.delay_steps = int(delay_steps)

        init_val = self.default_pos if initial_pos is None else np.asarray(initial_pos, dtype=np.float32)
        self.action_buffer[:] = init_val[None, :]
        self.prev_targets[:] = init_val
        self.last_raw_action[:] = 0.0

    def step(self, raw_action: np.ndarray) -> np.ndarray:
        """Process one 50 Hz raw policy action vector and return rate-limited joint position targets."""
        raw = np.asarray(raw_action, dtype=np.float32)
        if raw.shape != (self.num_joints,):
            raise ValueError(f'Expected raw_action shape ({self.num_joints},), got {raw.shape}')

        # 1. Preserve un-delayed raw policy output for `last_action` observation
        self.last_raw_action[:] = raw

        # 2. Un-delayed target
        target_undelayed = self.default_pos + self.action_scale * raw

        # 3. Shift delay ring buffer forward
        if self.buffer_len > 1:
            self.action_buffer[1:] = self.action_buffer[:-1].copy()
        self.action_buffer[0] = target_undelayed

        # 4. Select delayed target
        delayed_target = self.action_buffer[self.delay_steps]

        # 5. Rate-limit relative to previous RATE-LIMITED target
        delta = delayed_target - self.prev_targets
        clipped_delta = np.clip(delta, -self.rate_limit_rad, self.rate_limit_rad)
        self.total_clipped_joints += int(np.sum(delta != clipped_delta))
        self.total_commanded_joints += int(delta.size)

        processed = (self.prev_targets + clipped_delta).astype(np.float32)

        # 6. Optional joint limit clamp
        if self.lower is not None and self.upper is not None:
            processed = np.clip(processed, self.lower, self.upper).astype(np.float32)

        self.prev_targets[:] = processed
        return processed.copy()

