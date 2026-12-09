#!/usr/bin/env python3
"""
zoe_policy_node.py — 50 Hz Closed-Loop RL Locomotion Controller for Z.O.E. Hexapod.

Reads `/imu`, `/joint_states`, and `/cmd_vel`, transforms REP-103 body vectors via
`R_x(pi)` (`flip_x_pi:=true`) to match the Isaac USD training frame, builds the
63-D observation, runs `NumpyMLPRunner` (or optional ONNX Runtime), processes
18 joint targets through `ActionPipeline` (scale 0.5, 6 deg/step slew limit,
0..2 step delay), and publishes to `/zoe_pd_controller/commands`.
"""

import json
import math
import os
import time

# Pin BLAS/OMP threads to 1 before importing numpy unless explicitly disabled for R2 attribution
if os.environ.get('ZOE_DISABLE_SINGLE_THREAD_BLAS', '0') != '1':
    os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
    os.environ.setdefault('OMP_NUM_THREADS', '1')
    os.environ.setdefault('MKL_NUM_THREADS', '1')

from typing import Dict, List, Optional, Tuple
from ament_index_python.packages import get_package_share_directory
from geometry_msgs.msg import Twist
import numpy as np
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Imu, JointState
from std_msgs.msg import Float64MultiArray, String

from .action_pipeline import ActionPipeline
from .command_handler import CommandHandler
from .contract import PolicyContract, load_and_validate_contract
from .obs_builder import (
    build_observation,
    project_gravity_from_quat_xyzw,
    ros_to_policy_body_frame,
)
from .runners import NumpyMLPRunner, OnnxPolicyRunner
from .sensor_impairment import HardwareSensorImpairmentConfig, HardwareSensorImpairmentModel


class PolicyStepCore:
    """
    Pure-Python 50 Hz RL state machine and inference core (unit-testable without ROS).

    Modes:
      - `STAND`: Linearly ramps from initial measured joint angles to `default_pos`
        over `stand_ramp_sec`, resets `ActionPipeline` and `CommandHandler`, then enters `WALK`.
      - `WALK`: Monitors staleness, NaN/Inf, and tilt (`> tilt_fault_deg`); otherwise runs
        63-D obs -> policy -> delayed rate-limited target generation.
      - `SIT`: Holds `default_pos` safely without policy inference.
      - `FAULT`: Stops inference on fault and holds `default_pos` until `RESET`.
    """

    def __init__(
        self,
        contract: PolicyContract,
        runner,
        delay_steps: int = 0,
        stand_ramp_sec: float = 3.0,
        stale_timeout_sec: float = 0.25,
        tilt_fault_deg: float = 50.0,
        flip_x_pi: bool = True,
        imu_ang_vel_noise_std: float = 0.0,
        imu_gravity_noise_std: float = 0.0,
        obs_noise_scale: float = 0.0,
        rng_seed: int = 0,
    ):
        self.contract = contract
        self.runner = runner
        self.stand_ramp_sec = max(0.05, float(stand_ramp_sec))
        self.stale_timeout_sec = float(stale_timeout_sec)
        self.tilt_fault_deg = float(tilt_fault_deg)
        self.flip_x_pi = bool(flip_x_pi)
        self.imu_ang_vel_noise_std = float(imu_ang_vel_noise_std)
        self.imu_gravity_noise_std = float(imu_gravity_noise_std)
        self.obs_noise_scale = float(obs_noise_scale)
        self.rng = np.random.default_rng(rng_seed)

        self.default_pos = np.asarray(contract.default_joint_pos_rad, dtype=np.float32)
        self.dt = 1.0 / float(contract.control_hz)
        self.cmd_handler = CommandHandler(timeout_sec=0.5, dt=self.dt)
        self.action_pipeline = ActionPipeline(
            default_pos=self.default_pos,
            action_scale=contract.action_scale,
            rate_limit_rad=math.radians(6.0),
            max_delay_steps=max(2, int(delay_steps)),
            delay_steps=int(delay_steps),
        )
        self.delay_steps = int(delay_steps)

        self.mode: str = 'STAND'
        self.fault_reason: str = ''
        self.stand_start_sec: Optional[float] = None
        self.stand_start_pos: Optional[np.ndarray] = None
        self.step_count: int = 0

    def request_mode(self, requested: str) -> bool:
        """Handle mode requests: `STAND`, `WALK`, `SIT`, `RESET`."""
        req = requested.strip().upper()
        if req == 'RESET':
            self.fault_reason = ''
            self.mode = 'STAND'
            self.stand_start_sec = None
            self.stand_start_pos = None
            self.cmd_handler.reset()
            self.action_pipeline.reset(delay_steps=self.delay_steps, initial_pos=self.default_pos)
            return True
        if req == 'SIT':
            self.mode = 'SIT'
            self.cmd_handler.reset()
            return True
        if req == 'STAND' and self.mode != 'FAULT':
            self.mode = 'STAND'
            self.stand_start_sec = None
            self.stand_start_pos = None
            self.cmd_handler.reset()
            return True
        if req == 'WALK' and self.mode != 'FAULT':
            self.action_pipeline.reset(delay_steps=self.delay_steps, initial_pos=self.default_pos)
            self.cmd_handler.reset()
            self.mode = 'WALK'
            return True
        return False

    def _trigger_fault(self, reason: str, current_q: Optional[np.ndarray]) -> Tuple[np.ndarray, Dict]:
        self.mode = 'FAULT'
        self.fault_reason = reason
        self.cmd_handler.reset()
        target = self.default_pos.copy() if current_q is None else self.default_pos.copy()
        return target, {
            'mode': self.mode,
            'fault_reason': self.fault_reason,
            'step': self.step_count,
        }

    def tick(
        self,
        now_sec: float,
        joint_pos: Optional[np.ndarray],
        joint_vel: Optional[np.ndarray],
        last_js_sec: float,
        ang_vel_ros: Optional[np.ndarray],
        quat_xyzw: Optional[Tuple[float, float, float, float]],
        last_imu_sec: float,
        proj_gravity_ros: Optional[np.ndarray] = None,
    ) -> Tuple[Optional[np.ndarray], Dict]:
        """Advance one 50 Hz control cycle and return `(target_q_policy_order, telemetry)`."""
        has_imu_att = (proj_gravity_ros is not None) or (quat_xyzw is not None)
        if now_sec <= 0.0 or joint_pos is None or joint_vel is None or ang_vel_ros is None or not has_imu_att:
            return None, {'mode': self.mode, 'waiting_for_sensors': True, 'sim_t': now_sec}

        # Validate finite sensor values
        if (
            not np.all(np.isfinite(joint_pos))
            or not np.all(np.isfinite(joint_vel))
            or not np.all(np.isfinite(ang_vel_ros))
            or (quat_xyzw is not None and not np.all(np.isfinite(quat_xyzw)))
            or (proj_gravity_ros is not None and not np.all(np.isfinite(proj_gravity_ros)))
        ):
            return self._trigger_fault('non_finite_sensor_input', joint_pos)

        proj_g_ros = (
            np.asarray(proj_gravity_ros, dtype=np.float32).copy()
            if proj_gravity_ros is not None
            else project_gravity_from_quat_xyzw(*quat_xyzw)
        )
        tilt_deg = math.degrees(math.acos(max(-1.0, min(1.0, -float(proj_g_ros[2])))))

        if self.mode == 'FAULT':
            return self.default_pos.copy(), {
                'mode': self.mode,
                'fault_reason': self.fault_reason,
                'tilt_deg': tilt_deg,
                'sim_t': now_sec,
            }

        if self.mode == 'SIT':
            self.cmd_handler.reset()
            return self.default_pos.copy(), {
                'mode': self.mode,
                'tilt_deg': tilt_deg,
                'sim_t': now_sec,
            }

        if self.mode == 'STAND':
            if self.stand_start_sec is None or self.stand_start_pos is None:
                self.stand_start_sec = float(now_sec)
                self.stand_start_pos = np.asarray(joint_pos, dtype=np.float32).copy()
            elapsed = max(0.0, float(now_sec) - self.stand_start_sec)
            alpha = min(1.0, elapsed / self.stand_ramp_sec)
            q_cmd = (1.0 - alpha) * self.stand_start_pos + alpha * self.default_pos
            if (elapsed + 1e-9) >= self.stand_ramp_sec:
                self.action_pipeline.reset(delay_steps=self.delay_steps, initial_pos=self.default_pos)
                self.cmd_handler.reset()
                self.mode = 'WALK'
            return q_cmd.astype(np.float32), {
                'mode': self.mode,
                'stand_alpha': float(alpha),
                'tilt_deg': tilt_deg,
                'sim_t': now_sec,
            }

        # WALK mode checks
        if (now_sec - last_js_sec) > self.stale_timeout_sec:
            return self._trigger_fault(
                f'stale_joint_states ({now_sec - last_js_sec:.3f}s > {self.stale_timeout_sec}s)',
                joint_pos,
            )
        if (now_sec - last_imu_sec) > self.stale_timeout_sec:
            return self._trigger_fault(
                f'stale_imu ({now_sec - last_imu_sec:.3f}s > {self.stale_timeout_sec}s)',
                joint_pos,
            )
        if tilt_deg > self.tilt_fault_deg:
            return self._trigger_fault(
                f'excessive_tilt ({tilt_deg:.1f}deg > {self.tilt_fault_deg:.1f}deg)',
                joint_pos,
            )

        ang_in = np.asarray(ang_vel_ros, dtype=np.float32).copy()
        grav_in = proj_g_ros.copy()
        q_in = np.asarray(joint_pos, dtype=np.float32).copy()
        dq_in = np.asarray(joint_vel, dtype=np.float32).copy()
        if self.imu_ang_vel_noise_std > 0.0:
            ang_in += self.rng.normal(0.0, self.imu_ang_vel_noise_std, size=3).astype(np.float32)
        if self.imu_gravity_noise_std > 0.0:
            grav_in += self.rng.normal(0.0, self.imu_gravity_noise_std, size=3).astype(np.float32)
            gnorm = float(np.linalg.norm(grav_in))
            if gnorm > 1e-6:
                grav_in /= np.float32(gnorm)
        if self.obs_noise_scale > 0.0:
            s = float(self.obs_noise_scale)
            ang_in += self.rng.uniform(-0.2 * s, 0.2 * s, size=3).astype(np.float32)
            grav_in += self.rng.uniform(-0.05 * s, 0.05 * s, size=3).astype(np.float32)
            q_in += self.rng.uniform(-0.01 * s, 0.01 * s, size=len(q_in)).astype(np.float32)
            dq_in += self.rng.uniform(-1.5 * s, 1.5 * s, size=len(dq_in)).astype(np.float32)

        cmd_ros = self.cmd_handler.step(now_sec)
        ang_pol, grav_pol, cmd_pol = ros_to_policy_body_frame(
            ang_in, grav_in, cmd_ros, flip_x_pi=self.flip_x_pi
        )

        obs = build_observation(
            ang_vel=ang_pol,
            proj_gravity=grav_pol,
            cmd_vel=cmd_pol,
            joint_pos=q_in,
            joint_vel=dq_in,
            prev_raw_action=self.action_pipeline.last_raw_action,
            contract=self.contract,
        )
        if not np.all(np.isfinite(obs)):
            return self._trigger_fault('non_finite_observation', joint_pos)

        raw_action = self.runner(obs)
        if not np.all(np.isfinite(raw_action)):
            return self._trigger_fault('non_finite_policy_action', joint_pos)

        q_target = self.action_pipeline.step(raw_action)
        self.step_count += 1
        return q_target.astype(np.float32), {
            'mode': self.mode,
            'step': self.step_count,
            'sim_t': now_sec,
            'tilt_deg': tilt_deg,
            'cmd_vx': float(cmd_ros[0]),
            'cmd_vy': float(cmd_ros[1]),
            'cmd_wz': float(cmd_ros[2]),
            'max_abs_action': float(np.max(np.abs(raw_action))),
            'obs_gravity_z': float(grav_pol[2]),
        }


class ZoePolicyNode(Node):
    """ROS 2 50 Hz RL policy bridge node."""

    def __init__(self):
        super().__init__('zoe_policy_node')

        default_policy_dir = os.path.join(
            get_package_share_directory('zoe_policy_sim'), 'policy', 'stage2_swtest'
        )
        self.declare_parameter('policy_dir', default_policy_dir)
        self.declare_parameter('sim', False)
        self.declare_parameter('delay_steps', 0)
        self.declare_parameter('command_topic', '/zoe_pd_controller/commands')
        self.declare_parameter('imu_topic', '/imu')
        self.declare_parameter('joint_states_topic', '/joint_states')
        self.declare_parameter('cmd_vel_topic', '/cmd_vel')
        self.declare_parameter('stand_ramp_sec', 3.0)
        self.declare_parameter('stale_timeout_sec', 0.25)
        self.declare_parameter('tilt_fault_deg', 50.0)
        self.declare_parameter('flip_x_pi', True)
        self.declare_parameter('imu_ang_vel_noise_std', 0.0)
        self.declare_parameter('imu_gravity_noise_std', 0.0)
        self.declare_parameter('obs_noise_scale', 0.0)
        self.declare_parameter('rng_seed', 0)
        self.declare_parameter('hw_sensor_mode', False)
        self.declare_parameter('hw_sensor_cfg_json', '')
        self.declare_parameter('use_onnx', False)

        policy_dir = str(self.get_parameter('policy_dir').value)
        sim_flag = bool(self.get_parameter('sim').value)
        delay_steps = int(self.get_parameter('delay_steps').value)
        cmd_topic = str(self.get_parameter('command_topic').value)
        imu_topic = str(self.get_parameter('imu_topic').value)
        js_topic = str(self.get_parameter('joint_states_topic').value)
        cmd_vel_topic = str(self.get_parameter('cmd_vel_topic').value)
        stand_ramp_sec = float(self.get_parameter('stand_ramp_sec').value)
        stale_timeout_sec = float(self.get_parameter('stale_timeout_sec').value)
        tilt_fault_deg = float(self.get_parameter('tilt_fault_deg').value)
        flip_x_pi = bool(self.get_parameter('flip_x_pi').value)
        ang_noise = float(self.get_parameter('imu_ang_vel_noise_std').value)
        grav_noise = float(self.get_parameter('imu_gravity_noise_std').value)
        obs_noise_scale = float(self.get_parameter('obs_noise_scale').value)
        rng_seed = int(self.get_parameter('rng_seed').value)
        hw_sensor_mode = bool(self.get_parameter('hw_sensor_mode').value)
        hw_cfg_json = str(self.get_parameter('hw_sensor_cfg_json').value).strip()
        use_onnx = bool(self.get_parameter('use_onnx').value)

        self._hw_impairment: Optional[HardwareSensorImpairmentModel] = None
        if hw_sensor_mode:
            cfg_kwargs = {'enabled': True, 'seed': rng_seed}
            if hw_cfg_json:
                cfg_kwargs.update(json.loads(hw_cfg_json))
            self._hw_impairment = HardwareSensorImpairmentModel(
                HardwareSensorImpairmentConfig(**cfg_kwargs)
            )

        self.contract = load_and_validate_contract(policy_dir, sim=sim_flag, verify_sha256=True)
        if use_onnx:
            self.runner = OnnxPolicyRunner(
                self.contract.onnx_path,
                expected_obs_dim=self.contract.obs_dim,
                expected_act_dim=self.contract.act_dim,
                action_clip=self.contract.action_clip,
            )
        else:
            self.runner = NumpyMLPRunner(
                self.contract.numpy_path,
                expected_obs_dim=self.contract.obs_dim,
                expected_act_dim=self.contract.act_dim,
                action_clip=self.contract.action_clip,
            )

        self.core = PolicyStepCore(
            contract=self.contract,
            runner=self.runner,
            delay_steps=delay_steps,
            stand_ramp_sec=stand_ramp_sec,
            stale_timeout_sec=stale_timeout_sec,
            tilt_fault_deg=tilt_fault_deg,
            flip_x_pi=flip_x_pi,
            imu_ang_vel_noise_std=ang_noise,
            imu_gravity_noise_std=grav_noise,
            obs_noise_scale=obs_noise_scale,
            rng_seed=rng_seed,
        )

        self.cmd_pub = self.create_publisher(Float64MultiArray, cmd_topic, 10)
        self.mode_pub = self.create_publisher(String, '/zoe_policy/mode', 10)
        self.state_pub = self.create_publisher(String, '/zoe_policy/state', 10)

        self.create_subscription(JointState, js_topic, self._on_joint_states, 50)
        self.create_subscription(Imu, imu_topic, self._on_imu, 50)
        self.create_subscription(Twist, cmd_vel_topic, self._on_cmd_vel, 10)
        self.create_subscription(String, '/zoe_policy/set_mode', self._on_set_mode, 10)

        self._js_pos: Optional[np.ndarray] = None
        self._js_vel: Optional[np.ndarray] = None
        self._last_js_sec: float = -1e9
        self._js_idx_map: Optional[List[int]] = None
        self._js_cached_names: Optional[Tuple[str, ...]] = None

        self._ang_vel_ros: Optional[np.ndarray] = None
        self._quat_xyzw: Optional[Tuple[float, float, float, float]] = None
        self._last_imu_sec: float = -1e9
        self._prev_mode: str = ''

        period_sec = 1.0 / float(self.contract.control_hz)
        self.create_timer(period_sec, self._on_timer)
        self.get_logger().info(
            f'ZoePolicyNode ready: policy={policy_dir}, hz={self.contract.control_hz}, '
            f'delay={delay_steps}, flip_x_pi={flip_x_pi}, stand_ramp={stand_ramp_sec}s, '
            f'runner={"ONNX" if use_onnx else "NumPy"} -> {cmd_topic}'
        )

    def _now_sec(self) -> float:
        return self.get_clock().now().nanoseconds * 1e-9

    def _on_joint_states(self, msg: JointState) -> None:
        if len(msg.name) < self.contract.act_dim or len(msg.position) < self.contract.act_dim:
            return
        names_tuple = tuple(msg.name)
        if self._js_cached_names != names_tuple:
            try:
                self._js_idx_map = self.contract.joint_index_map(list(msg.name))
                self._js_cached_names = names_tuple
            except KeyError as exc:
                self.get_logger().warn(f'JointStates missing expected joint: {exc}', throttle_duration_sec=2.0)
                return

        assert self._js_idx_map is not None
        pos = np.array([msg.position[i] for i in self._js_idx_map], dtype=np.float32)
        if len(msg.velocity) == len(msg.name):
            vel = np.array([msg.velocity[i] for i in self._js_idx_map], dtype=np.float32)
        else:
            vel = np.zeros(self.contract.act_dim, dtype=np.float32)

        now_sec = self._now_sec()
        if self._hw_impairment is not None:
            self._hw_impairment.push_joint_state(now_sec, pos, vel)
        self._js_pos = pos
        self._js_vel = vel
        self._last_js_sec = now_sec

    def _on_imu(self, msg: Imu) -> None:
        now_sec = self._now_sec()
        ang = np.array(
            [msg.angular_velocity.x, msg.angular_velocity.y, msg.angular_velocity.z],
            dtype=np.float32,
        )
        quat = (
            float(msg.orientation.x),
            float(msg.orientation.y),
            float(msg.orientation.z),
            float(msg.orientation.w),
        )
        if self._hw_impairment is not None:
            grav = project_gravity_from_quat_xyzw(*quat)
            self._hw_impairment.push_imu(now_sec, ang, grav)
        self._ang_vel_ros = ang
        self._quat_xyzw = quat
        self._last_imu_sec = now_sec

    def _on_cmd_vel(self, msg: Twist) -> None:
        self.core.cmd_handler.set_command(
            vx=float(msg.linear.x),
            vy=float(msg.linear.y),
            wz=float(msg.angular.z),
            now_sec=self._now_sec(),
        )

    def _on_set_mode(self, msg: String) -> None:
        ok = self.core.request_mode(msg.data)
        self.get_logger().info(f'Mode request "{msg.data}" -> accepted={ok}, mode={self.core.mode}')

    def _on_timer(self) -> None:
        now_sec = self._now_sec()
        if self._hw_impairment is not None:
            q_pos, q_vel, js_t, gyro, grav, imu_t = self._hw_impairment.poll(now_sec)
            q_target, telemetry = self.core.tick(
                now_sec=now_sec,
                joint_pos=q_pos,
                joint_vel=q_vel,
                last_js_sec=js_t,
                ang_vel_ros=gyro,
                quat_xyzw=None,
                last_imu_sec=imu_t,
                proj_gravity_ros=grav,
            )
        else:
            q_target, telemetry = self.core.tick(
                now_sec=now_sec,
                joint_pos=self._js_pos,
                joint_vel=self._js_vel,
                last_js_sec=self._last_js_sec,
                ang_vel_ros=self._ang_vel_ros,
                quat_xyzw=self._quat_xyzw,
                last_imu_sec=self._last_imu_sec,
            )

        if self.core.mode != self._prev_mode:
            if self.core.mode == 'FAULT':
                self.get_logger().error(f'Entered FAULT mode: {self.core.fault_reason}')
            else:
                self.get_logger().info(f'Policy mode -> {self.core.mode}')
            self._prev_mode = self.core.mode

        mode_msg = String()
        mode_msg.data = self.core.mode
        self.mode_pub.publish(mode_msg)

        telemetry['wall_t'] = time.monotonic()
        state_msg = String()
        state_msg.data = json.dumps(telemetry)
        self.state_pub.publish(state_msg)

        if q_target is not None:
            cmd_msg = Float64MultiArray()
            cmd_msg.data = [float(x) for x in q_target]
            self.cmd_pub.publish(cmd_msg)


def main(args=None):
    rclpy.init(args=args)
    node = ZoePolicyNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
