"""Exercise relative DiffIK with Isaac Lab math and a CPU articulation view."""

import ast
from dataclasses import MISSING, dataclass
from functools import partial
import logging
import math
import os
from pathlib import Path
import runpy
import sys
from types import ModuleType, SimpleNamespace
from typing import Literal
from unittest.mock import patch

import torch


def execute_class(path, name, scope):
    tree = ast.parse(path.read_text())
    tree.body = [node for node in tree.body if (
        isinstance(node, ast.ImportFrom) and node.module == "__future__"
        or isinstance(node, ast.ClassDef) and node.name == name
    )]
    exec(compile(tree, str(path), "exec"), scope)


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
    scope = dict(torch=torch, math_utils=math_module, logger=logging.getLogger(__name__),
                 ActionTerm=ActionTerm, DifferentialIKController=native_controller,
                 configclass=partial(dataclass, kw_only=True), MISSING=MISSING, Literal=Literal)
    execute_class(lab / "envs/mdp/actions/task_space_actions.py", "DifferentialInverseKinematicsAction", scope)
    execute_class(lab / "controllers/differential_ik_cfg.py", "DifferentialIKControllerCfg", scope)
    execute_class(lab / "managers/manager_term_cfg.py", "ActionTermCfg", scope)
    scope["task_space_actions"] = SimpleNamespace(
        DifferentialInverseKinematicsAction=scope["DifferentialInverseKinematicsAction"],
    )
    execute_class(lab / "envs/mdp/actions/actions_cfg.py", "DifferentialInverseKinematicsActionCfg", scope)

    scope.update({name: getattr(math_module, name) for name in (
        "quat_apply", "quat_conjugate", "quat_mul", "skew_symmetric_matrix",
    )})
    scope["math"] = math
    package = project / "contact_manipulation_diffik"
    execute_class(package / "controller.py", "SensorRelativeDiffIKAction", scope)

    # Build the production action configuration without importing Kit's scene classes.
    env_cfg = package / "env_cfg.py"
    scope.update(arm_joints=list("abcdef"), FORCE_TORQUE_BODY_NAME="ToolForceTorqueLink")
    arm_config = next(node for node in ast.walk(ast.parse(env_cfg.read_text()))
                      if isinstance(node, ast.Assign) and ast.unparse(node.targets[0]) == "self.actions.arm_action")
    cfg = eval(compile(ast.Expression(arm_config.value), str(env_cfg), "eval"), scope)
    assert type(cfg) is scope["DifferentialInverseKinematicsActionCfg"]
    assert cfg.class_type is scope["SensorRelativeDiffIKAction"]
    return cfg, math_module


def test_diffik_scales_raw_sensor_frame_commands_and_resets_selected_rows():
    cfg, math_utils = load_action()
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

    assert cfg.scale == 0.5
    assert cfg.controller.command_type == "pose" and cfg.controller.use_relative_mode
    assert cfg.controller.ik_method == "dls" and cfg.controller.ik_params == {"lambda_val": 0.05}
    arm = cfg.class_type(cfg, SimpleNamespace(robot=robot, num_envs=3))
    raw = torch.tensor([
        [1.0, 0.0, 0.0, 0.0, 1.0, 0.0],
        [2.75, -2.5, 0.625, -2.125, 2.5, -0.5],
        [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
    ])
    arm.process_actions(raw)

    command = 0.5 * raw
    torch.testing.assert_close(arm.raw_actions, raw)
    torch.testing.assert_close(arm.processed_actions, command)
    torch.testing.assert_close(arm._ik_controller.ee_pos_des, torch.tensor([
        [0.0, 0.5, 0.0],
        [1.25, 1.375, 0.3125],
        [0.0, 0.0, 0.0],
    ]))
    _, rotation_error = math_utils.compute_pose_error(
        robot_data.root_pos_w, orientations, arm._ik_controller.ee_pos_des, arm._ik_controller.ee_quat_des,
    )
    torch.testing.assert_close(rotation_error[0], torch.tensor([-0.5, 0.0, 0.0]))
    torch.testing.assert_close(rotation_error[2], torch.zeros(3))
    torch.testing.assert_close(arm._compute_frame_jacobian()[:, 0, 5], torch.full((3,), 0.1))
    descriptor = arm.IO_descriptor
    assert descriptor.scale == 0.5
    assert descriptor.clip is None

    arm.reset(torch.tensor([0, 2]))
    torch.testing.assert_close(arm.raw_actions[1], raw[1])
    torch.testing.assert_close(arm.processed_actions[1], command[1])
    assert not arm.raw_actions[[0, 2]].any()
    assert not arm.processed_actions[[0, 2]].any()
