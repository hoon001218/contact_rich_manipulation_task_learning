"""Compare the production OSC input hooks with Isaac Lab's native CPU calculations."""

from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import torch

import test_mdp as fixtures


class WrenchInputTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        fixtures.SensorFrameWrenchControllerTests.setUpClass()
        cls.fixture = fixtures.SensorFrameWrenchControllerTests()
        cls.native = cls.fixture.Adapter.__base__

    def action(self, gravity=True, **options):
        osc = self.fixture.controller(3, gravity)
        for name, value in options.items():
            setattr(osc.cfg, name, value)
        cfg = SimpleNamespace(controller_cfg=osc.cfg, wrench_scale=(10., 10., 10., 1., 1., 1.),
                              body_offset=None, body_name="sensor", task_frame_rel_path="Robot/sensor")
        data = SimpleNamespace(body_com_pos_b=torch.zeros(3, 1, 3), body_vel_w=torch.ones(3, 1, 6),
                               root_vel_w=torch.zeros(3, 6), root_quat_w=fixtures.identity(3).float(),
                               joint_pos=torch.ones(3, 8), joint_vel=torch.ones(3, 8))
        view = Mock()
        view.get_generalized_mass_matrices.return_value = torch.eye(8).expand(3, -1, -1)
        view.get_gravity_compensation_forces.return_value = torch.arange(24).reshape(3, 8).float()
        asset = SimpleNamespace(data=data, root_physx_view=view, set_joint_effort_target=Mock())

        def init(action, cfg, env):
            action.cfg, action._osc, action._asset = cfg, osc, asset
            action._ee_body_idx, action._joint_ids = 0, [7, 1, 5, 2, 4, 6]
            action._raw_actions = torch.zeros(3, 6)

        with patch.object(self.native, "__init__", init):
            return self.fixture.Adapter(cfg, None)

    def test_native_efforts_match_without_unused_reads(self):
        # Execute Isaac Lab's actual apply_actions() and compute() for two substeps.
        with patch.dict(self.native._compute_ee_velocity.__globals__, math_utils=self.fixture.labmath):
            for gravity in (True, False):
                action = self.action(gravity)
                self.assertIs(action.apply_actions.__func__, self.native.apply_actions)
                self.assertTrue(action._skip_unused_osc_inputs)
                view = action._asset.root_physx_view
                action._ee_pose_b = torch.tensor([[.2, .1, .6, .5, .5, .5, .5]]).repeat(3, 1)
                action._compute_ee_pose = Mock()
                action._compute_ee_jacobian = Mock()
                action._ee_force_b = torch.zeros(3, 3)
                action._nullspace_joint_pos_target = None
                action._gravity = torch.zeros(3, 6)
                action._joint_efforts = torch.empty(3, 6)
                action._osc.set_command(torch.arange(18).reshape(3, 6).float(),
                                        current_task_frame_pose_b=action._ee_pose_b)
                for step in range(2):
                    action._jacobian_b = torch.arange(108).reshape(3, 6, 6).float() / 108 + step
                    view.get_gravity_compensation_forces.return_value.add_(1.)
                    for name in ("_ee_vel_w", "_ee_vel_b", "_joint_pos", "_joint_vel"):
                        setattr(action, name, torch.full((3, 6), torch.nan))
                    action._mass_matrix = torch.full((3, 6, 6), torch.nan)
                    view.reset_mock()
                    action.apply_actions()
                    actual = action._asset.set_joint_effort_target.call_args.args[0].clone()
                    view.get_generalized_mass_matrices.assert_not_called()
                    self.assertEqual(view.get_gravity_compensation_forces.call_count, int(gravity))
                    for name in ("_ee_vel_w", "_ee_vel_b", "_joint_pos", "_joint_vel", "_mass_matrix"):
                        self.assertTrue(torch.isnan(getattr(action, name)).all())
                    with patch.object(action, "_skip_unused_osc_inputs", False):
                        action.apply_actions()
                    view.get_generalized_mass_matrices.assert_called_once()
                    torch.testing.assert_close(actual, action._joint_efforts, rtol=0, atol=0)

    def test_other_modes_keep_native_state_reads(self):
        for key, value in (("contact_wrench_stiffness_task", 1.), ("nullspace_control", "position"),
                           ("inertial_dynamics_decoupling", True), ("partial_inertial_dynamics_decoupling", True)):
            with self.subTest(option=key):
                self.assertFalse(self.action(**{key: value})._skip_unused_osc_inputs)
