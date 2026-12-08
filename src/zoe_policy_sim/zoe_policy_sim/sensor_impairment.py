"""Software-only hardware-like sensor impairment pipeline (B7 audit)."""

from collections import deque
from dataclasses import dataclass
import math
from typing import Deque, Optional, Tuple
import numpy as np


def _rot_xy_rpy(roll_rad: float, pitch_rad: float) -> np.ndarray:
    """Return 3x3 rotation matrix R_y(pitch) @ R_x(roll)."""
    cr, sr = math.cos(roll_rad), math.sin(roll_rad)
    cp, sp = math.cos(pitch_rad), math.sin(pitch_rad)
    rx = np.array([[1.0, 0.0, 0.0], [0.0, cr, -sr], [0.0, sr, cr]], dtype=np.float64)
    ry = np.array([[cp, 0.0, sp], [0.0, 1.0, 0.0], [-sp, 0.0, cp]], dtype=np.float64)
    return ry @ rx


@dataclass
class HardwareSensorImpairmentConfig:
    """Configurable hardware-like sensor impairments for B7 testing."""

    enabled: bool = False
    seed: int = 0

    # Servo feedback
    quant_bits: int = 12  # 2*pi / 4096 = 0.08789 deg
    diff_vel_enabled: bool = True
    diff_vel_alpha: float = 0.5  # EMA smoothing on quantized finite difference
    diff_min_dt_sec: float = 0.015  # Emulate 50 Hz servo bus sampling period for difference

    # Packet drops and transport latency
    packet_drop_prob: float = 0.001  # 0.1% packet drop
    latency_min_ms: float = 10.0
    latency_max_ms: float = 40.0

    # IMU noise, constant per-episode gyro bias, and static mounting tilt error
    imu_gyro_noise_std: float = 0.02
    imu_grav_noise_std: float = 0.01
    gyro_bias_max_rad_s: float = 0.05
    tilt_error_deg: float = 3.0

    @property
    def quant_step_rad(self) -> float:
        if self.quant_bits <= 0:
            return 0.0
        return (2.0 * math.pi) / float(1 << self.quant_bits)


class HardwareSensorImpairmentModel:
    """
    Applies realistic hardware sensor degradation on top of Gazebo messages.

    Simulates:
      1. 0.1% random packet drops on joint_states and IMU streams.
      2. 12-bit angular position quantization (0.088 deg step).
      3. Filtered finite-difference joint velocity estimation from quantized positions.
      4. Random per-message transport latency (10..40 ms) via release queues.
      5. IMU gyro noise, per-episode constant gyro bias, gravity noise, and +-3 deg
         static mounting misalignment applied consistently to gyro and gravity vectors.
    """

    def __init__(self, cfg: HardwareSensorImpairmentConfig):
        self.cfg = cfg
        self.rng = np.random.default_rng(cfg.seed)

        # Sample per-episode constant gyro bias and static IMU tilt misalignment
        if cfg.gyro_bias_max_rad_s > 0.0:
            self.gyro_bias = self.rng.uniform(
                -cfg.gyro_bias_max_rad_s, cfg.gyro_bias_max_rad_s, size=3
            ).astype(np.float64)
        else:
            self.gyro_bias = np.zeros(3, dtype=np.float64)

        if cfg.tilt_error_deg > 0.0:
            self.mount_roll_deg = float(self.rng.uniform(-cfg.tilt_error_deg, cfg.tilt_error_deg))
            self.mount_pitch_deg = float(self.rng.uniform(-cfg.tilt_error_deg, cfg.tilt_error_deg))
        else:
            self.mount_roll_deg = 0.0
            self.mount_pitch_deg = 0.0

        self.R_mount = _rot_xy_rpy(
            math.radians(self.mount_roll_deg), math.radians(self.mount_pitch_deg)
        )

        # Finite-difference state
        self._last_diff_q: Optional[np.ndarray] = None
        self._last_diff_t: Optional[float] = None
        self._filt_vel: Optional[np.ndarray] = None

        # Latency delay queues storing (deliver_at_sec, msg_rx_sec, payload)
        self._js_queue: Deque[Tuple[float, float, np.ndarray, np.ndarray]] = deque()
        self._imu_queue: Deque[Tuple[float, float, np.ndarray, np.ndarray]] = deque()

        # Latest delivered values
        self._delivered_pos: Optional[np.ndarray] = None
        self._delivered_vel: Optional[np.ndarray] = None
        self._delivered_js_sec: float = -1e9

        self._delivered_gyro: Optional[np.ndarray] = None
        self._delivered_grav: Optional[np.ndarray] = None
        self._delivered_imu_sec: float = -1e9

        # Telemetry counters
        self.js_rx_count = 0
        self.js_drop_count = 0
        self.imu_rx_count = 0
        self.imu_drop_count = 0

    def quantize_positions(self, pos: np.ndarray) -> np.ndarray:
        step = self.cfg.quant_step_rad
        if step <= 0.0:
            return np.asarray(pos, dtype=np.float32)
        return (np.round(np.asarray(pos, dtype=np.float64) / step) * step).astype(np.float32)

    def _sample_latency_sec(self) -> float:
        lo = min(self.cfg.latency_min_ms, self.cfg.latency_max_ms) * 1e-3
        hi = max(self.cfg.latency_min_ms, self.cfg.latency_max_ms) * 1e-3
        if hi <= 0.0:
            return 0.0
        if abs(hi - lo) < 1e-9:
            return float(lo)
        return float(self.rng.uniform(lo, hi))

    def push_joint_state(self, rx_sec: float, pos: np.ndarray, true_vel: np.ndarray) -> None:
        """Ingest one raw `/joint_states` measurement."""
        self.js_rx_count += 1
        if self.cfg.packet_drop_prob > 0.0 and self.rng.random() < self.cfg.packet_drop_prob:
            self.js_drop_count += 1
            return

        q_quant = self.quantize_positions(pos)

        if self.cfg.diff_vel_enabled:
            if self._last_diff_q is None or self._last_diff_t is None:
                self._last_diff_q = q_quant.astype(np.float64).copy()
                self._last_diff_t = float(rx_sec)
                self._filt_vel = np.zeros_like(q_quant, dtype=np.float64)
            else:
                dt = float(rx_sec) - self._last_diff_t
                if dt >= max(1e-4, self.cfg.diff_min_dt_sec):
                    raw_dq = (q_quant.astype(np.float64) - self._last_diff_q) / dt
                    a = max(0.0, min(1.0, self.cfg.diff_vel_alpha))
                    self._filt_vel = a * raw_dq + (1.0 - a) * self._filt_vel
                    self._last_diff_q = q_quant.astype(np.float64).copy()
                    self._last_diff_t = float(rx_sec)
            vel_est = self._filt_vel.astype(np.float32)
        else:
            vel_est = np.asarray(true_vel, dtype=np.float32)

        deliver_at = float(rx_sec) + self._sample_latency_sec()
        # Keep monotonic delivery timestamp in queue tail
        if self._js_queue and deliver_at < self._js_queue[-1][0]:
            deliver_at = self._js_queue[-1][0]
        self._js_queue.append((deliver_at, float(rx_sec), q_quant, vel_est))

    def push_imu(self, rx_sec: float, ang_vel_ros: np.ndarray, proj_grav_ros: np.ndarray) -> None:
        """Ingest one raw `/imu` measurement (in REP-103 ROS body frame)."""
        self.imu_rx_count += 1
        if self.cfg.packet_drop_prob > 0.0 and self.rng.random() < self.cfg.packet_drop_prob:
            self.imu_drop_count += 1
            return

        gyro = (self.R_mount @ np.asarray(ang_vel_ros, dtype=np.float64)) + self.gyro_bias
        if self.cfg.imu_gyro_noise_std > 0.0:
            gyro = gyro + self.rng.normal(0.0, self.cfg.imu_gyro_noise_std, size=3)

        grav = self.R_mount @ np.asarray(proj_grav_ros, dtype=np.float64)
        if self.cfg.imu_grav_noise_std > 0.0:
            grav = grav + self.rng.normal(0.0, self.cfg.imu_grav_noise_std, size=3)
        gnorm = float(np.linalg.norm(grav))
        if gnorm > 1e-6:
            grav = grav / gnorm

        deliver_at = float(rx_sec) + self._sample_latency_sec()
        if self._imu_queue and deliver_at < self._imu_queue[-1][0]:
            deliver_at = self._imu_queue[-1][0]
        self._imu_queue.append(
            (deliver_at, float(rx_sec), gyro.astype(np.float32), grav.astype(np.float32))
        )

    def poll(self, now_sec: float) -> Tuple[
        Optional[np.ndarray],
        Optional[np.ndarray],
        float,
        Optional[np.ndarray],
        Optional[np.ndarray],
        float,
    ]:
        """Release all buffered messages whose simulated latency has elapsed."""
        while self._js_queue and self._js_queue[0][0] <= now_sec:
            deliver_at, _rx_t, q_pos, q_vel = self._js_queue.popleft()
            self._delivered_pos = q_pos
            self._delivered_vel = q_vel
            self._delivered_js_sec = deliver_at

        while self._imu_queue and self._imu_queue[0][0] <= now_sec:
            deliver_at, _rx_t, gyro, grav = self._imu_queue.popleft()
            self._delivered_gyro = gyro
            self._delivered_grav = grav
            self._delivered_imu_sec = deliver_at

        return (
            self._delivered_pos,
            self._delivered_vel,
            self._delivered_js_sec,
            self._delivered_gyro,
            self._delivered_grav,
            self._delivered_imu_sec,
        )

