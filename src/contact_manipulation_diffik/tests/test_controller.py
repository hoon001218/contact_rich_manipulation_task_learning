"""Exercise bounded DiffIK with Isaac Lab math and a CPU articulation view."""

import ast
import logging
import math
import os
from pathlib import Path
import runpy
import sys
from types import ModuleType, SimpleNamespace
from unittest.mock import patch

import torch


def load_action():
    project = Path(__file__).resolve().parents[1]
    lab_root = Path(os.environ.get("ISAACLAB_PATH", project.parents[1] / "IsaacLab"))
    lab = lab_root / "source/isaaclab/isaaclab"
    math_module = ModuleType("isaaclab.utils.math")
    math_module.__dict__.update(runpy.run_path(lab / "utils/math.py"))
    with patch.dict(sys.modules, {"isaaclab.utils.math": math_module}):
        native_controller = runpy.run_path(lab / "controllers/differential_ik.py")["DifferentialIKController"]

    class ActionTerm:
        def __init__(self, cfg, env):
            self.cfg, self._asset = cfg, env.robot
            self.num_envs, self.device = env.num_envs, "cpu"

        @property
        def IO_descriptor(self):
            return SimpleNamespace(extras={})

    # The native action imports Kit at module scope. Execute its actual class
    # with the lightweight manager base above and the real DiffIK controller.
    path = lab / "envs/mdp/actions/task_space_actions.py"
    tree = ast.parse(path.read_text())
    tree.body = [node for node in tree.body if (
        isinstance(node, ast.ImportFrom) and node.module == "__future__"
        or isinstance(node, ast.ClassDef) and node.name == "DifferentialInverseKinematicsAction"
    )]
    scope = dict(torch=torch, math_utils=math_module, logger=logging.getLogger(__name__),
                 ActionTerm=ActionTerm, DifferentialIKController=native_controller)
    exec(compile(tree, str(path), "exec"), scope)

    path = project / "contact_manipulation_diffik/controller.py"
    tree = ast.parse(path.read_text())
    tree.body = [node for node in tree.body if not isinstance(node, ast.ImportFrom)]
    scope.update(DifferentialInverseKinematicsActionCfg=object, configclass=lambda cls: cls)
    scope.update({name: getattr(math_module, name) for name in (
        "quat_apply", "quat_conjugate", "quat_mul", "skew_symmetric_matrix",
    )})
    exec(compile(tree, str(path), "exec"), scope)
    return scope["SensorRelativeDiffIKAction"], scope["SensorRelativeDiffIKActionCfg"], math_module


def test_diffik_axis_limits_sensor_frame_jacobian_and_history():
    action_type, action_cfg, math_utils = load_action()
    orientations = torch.tensor([[math.sqrt(0.5), 0.0, 0.0, math.sqrt(0.5)]]).expand(3, 4)
    robot_data = SimpleNamespace(
        root_pos_w=torch.zeros(3, 3), root_quat_w=torch.tensor([[1.0, 0.0, 0.0, 0.0]]).expand(3, 4),
        body_pos_w=torch.zeros(3, 1, 3), body_quat_w=orientations[:, None],
        body_link_quat_w=orientations[:, None], body_com_pos_b=torch.tensor([[[0.1, 0.0, 0.0]]]).expand(3, 1, 3),
    )
    robot = SimpleNamespace(
        data=robot_data, is_fixed_base=True, num_joints=6,
        find_joints=lambda names: (list(range(6)), names), find_bodies=lambda name: ([1], [name]),
        root_physx_view=SimpleNamespace(get_jacobians=lambda: torch.eye(6).repeat(3, 1, 1, 1)),
    )
    # PhysX omits the fixed base from its Jacobian rows.
    for name in ("body_pos_w", "body_quat_w", "body_link_quat_w", "body_com_pos_b"):
        setattr(robot_data, name, getattr(robot_data, name).repeat(1, 2, 1))

    cfg = action_cfg()
    assert cfg.scale == 0.5
    cfg.joint_names, cfg.body_name = list("abcdef"), "ToolForceTorqueLink"
    cfg.body_offset, cfg.clip = None, None
    cfg.controller = SimpleNamespace(command_type="pose", use_relative_mode=True, ik_method="dls",
                                     ik_params={"lambda_val": 0.05})
    policy_dt = 0.02
    arm = action_type(cfg, SimpleNamespace(robot=robot, num_envs=3, step_dt=policy_dt))
    raw = torch.tensor([
        [1.0, 0.0, 0.0, 0.0, 1.0, 0.0],
        [2.0, -2.0, 2.0, -2.0, 2.0, -2.0],
        [3.4e38, 0.125, -0.25, 0.4, -3.4e38, -0.2],
    ])
    arm.process_actions(raw)

    # Raw +/-2 reaches each axis bound independently. Inputs close to the
    # float32 limit still leave the remaining channels on their scaled values.
    accepted = torch.tensor([
        [0.5, 0.0, 0.0, 0.0, 0.5, 0.0],
        [1.0, -1.0, 1.0, -1.0, 1.0, -1.0],
        [1.0, 0.0625, -0.125, 0.2, -1.0, -0.1],
    ])
    torch.testing.assert_close(arm.accepted_normalized_actions, accepted)
    per_axis_limit = torch.tensor([0.08] * 3 + [math.pi * policy_dt] * 3)
    torch.testing.assert_close(arm.processed_actions, accepted * per_axis_limit)
    torch.testing.assert_close(arm._ik_controller.ee_pos_des[0], torch.tensor([0.0, 0.04, 0.0]))
    _, rotation_error = math_utils.compute_pose_error(
        robot_data.root_pos_w, orientations, arm._ik_controller.ee_pos_des, arm._ik_controller.ee_quat_des,
    )
    torch.testing.assert_close(rotation_error[0], torch.tensor([-0.5 * math.pi * policy_dt, 0.0, 0.0]))
    torch.testing.assert_close(arm._compute_frame_jacobian()[:, 0, 5], torch.full((3,), 0.1))
    assert math.isclose(arm.IO_descriptor.extras["linear_displacement_limit_m"], 0.08)

    arm.process_actions(torch.zeros_like(raw))
    arm.reset(torch.tensor([0, 2]))
    torch.testing.assert_close(arm.previous_accepted_normalized_actions[1], accepted[1])
    assert not arm.previous_accepted_normalized_actions[[0, 2]].any()
