"""Sensor-frame relative pose commands for Isaac Lab differential IK."""

import math

import torch
from isaaclab.envs.mdp import DifferentialInverseKinematicsActionCfg
from isaaclab.envs.mdp.actions.task_space_actions import DifferentialInverseKinematicsAction
from isaaclab.utils import configclass
from isaaclab.utils.math import quat_apply, quat_conjugate, quat_mul, skew_symmetric_matrix


class SensorRelativeDiffIKAction(DifferentialInverseKinematicsAction):
    """Command a displacement and rotation vector in the current F/T sensor frame."""

    command_channel_names = ("dx_m", "dy_m", "dz_m", "rx_rad", "ry_rad", "rz_rad")

    def __init__(self, cfg, env):
        if cfg.controller.command_type != "pose" or not cfg.controller.use_relative_mode:
            raise ValueError("Sensor-frame DiffIK requires relative pose commands.")
        if cfg.body_offset is not None or cfg.clip is not None:
            raise ValueError("Sensor-frame DiffIK uses the sensor origin and its own per-axis command limits.")
        speeds = (cfg.max_tcp_linear_speed, cfg.max_tcp_angular_speed)
        if any(not math.isfinite(value) or value <= 0.0 for value in speeds):
            raise ValueError("DiffIK speed limits must be finite and positive.")
        if not 0.0 < cfg.scale <= 1.0:
            raise ValueError("DiffIK command scale must be in (0, 1].")
        super().__init__(cfg, env)
        self.linear_displacement_limit = cfg.max_tcp_linear_speed * env.step_dt
        self.angular_displacement_limit = cfg.max_tcp_angular_speed * env.step_dt
        self.accepted_normalized_actions = torch.zeros_like(self.raw_actions)
        self.previous_accepted_normalized_actions = torch.zeros_like(self.raw_actions)
        self._delta_limits = self.raw_actions.new_tensor(
            [self.linear_displacement_limit] * 3 + [self.angular_displacement_limit] * 3
        )
        self._sensor_com_offset = self._asset.data.body_com_pos_b[:, self._body_idx].clone()

    @property
    def IO_descriptor(self):
        # Native metadata export assumes a body offset is present. The sensor
        # frame is itself a rigid link here, so its offset is intentionally None.
        descriptor = super(DifferentialInverseKinematicsAction, self).IO_descriptor
        descriptor.shape = (self.action_dim,)
        descriptor.dtype = str(self.raw_actions.dtype)
        descriptor.action_type = "TaskSpaceAction"
        descriptor.body_name = self._body_name
        descriptor.joint_names = self._joint_names
        descriptor.scale = self.cfg.scale
        descriptor.clip = [(-1.0, 1.0)] * self.action_dim
        descriptor.extras.update(
            controller_cfg=self.cfg.controller.__dict__,
            body_offset=None,
            command_frame="sensor_link",
            channel_names=self.command_channel_names,
            linear_displacement_limit_m=self.linear_displacement_limit,
            angular_displacement_limit_rad=self.angular_displacement_limit,
        )
        return descriptor

    def process_actions(self, actions: torch.Tensor):
        self._raw_actions.copy_(actions)
        self.previous_accepted_normalized_actions.copy_(self.accepted_normalized_actions)
        finite_actions = torch.nan_to_num(actions, nan=0.0, posinf=0.0, neginf=0.0)
        accepted = (finite_actions * self.cfg.scale).clamp(-1.0, 1.0)
        self.accepted_normalized_actions.copy_(accepted)
        self._processed_actions.copy_(accepted * self._delta_limits)

        current_position, current_orientation = self._compute_frame_pose()
        # Isaac Lab's relative pose API consumes both vectors in robot base axes.
        delta_base = torch.cat(
            (quat_apply(current_orientation, self._processed_actions[:, :3]),
             quat_apply(current_orientation, self._processed_actions[:, 3:])),
            dim=-1,
        )
        self._ik_controller.set_command(delta_base, current_position, current_orientation)

    def _compute_frame_jacobian(self):
        jacobian = self.jacobian_b
        robot = self._asset.data
        sensor_orientation = quat_mul(quat_conjugate(robot.root_quat_w), robot.body_link_quat_w[:, self._body_idx])
        sensor_to_com = quat_apply(sensor_orientation, self._sensor_com_offset)
        # PhysX provides the COM-point linear velocity. Shift the Jacobian to
        # the sensor link origin where the position error is evaluated.
        jacobian[:, :3] += torch.bmm(skew_symmetric_matrix(sensor_to_com), jacobian[:, 3:])
        return jacobian

    def reset(self, env_ids=None):
        rows = slice(None) if env_ids is None else env_ids
        super().reset(rows)
        self._processed_actions[rows] = 0.0
        self.accepted_normalized_actions[rows] = 0.0
        self.previous_accepted_normalized_actions[rows] = 0.0


@configclass
class SensorRelativeDiffIKActionCfg(DifferentialInverseKinematicsActionCfg):
    class_type: type = SensorRelativeDiffIKAction
    scale: float = 1.0
    # UR5e Technical Specification lists a maximum TCP linear speed of 4 m/s.
    max_tcp_linear_speed: float = 4.0
    # Use the 180 deg/s joint specification as the reference for each rotation-vector component.
    max_tcp_angular_speed: float = math.pi
