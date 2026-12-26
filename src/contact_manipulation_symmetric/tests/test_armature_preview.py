"""Check training and preview physics overrides without importing Isaac Sim."""
from pathlib import Path
import runpy
import sys
from types import SimpleNamespace as Record
import unittest
from unittest.mock import Mock, patch

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from contact_manipulation_symmetric import armature, armature_preview as preview


class ArmaturePreviewTest(unittest.TestCase):
    def test_armature_cli_defaults_and_opt_out(self):
        # Stop at the first call to the external CLI helpers, before Kit starts.
        scripts = Path(__file__).resolve().parents[1] / "scripts"
        for name in ("train.py", "play.py", "play_multiview.py"):
            with self.subTest(entry=name):
                capture = Mock(side_effect=StopIteration)
                modules = {"isaaclab.app": Record(AppLauncher=None), "cli_args": Record(add_rsl_rl_args=capture)}
                with patch.dict(sys.modules, modules), patch.object(sys, "path", sys.path.copy()):
                    with self.assertRaises(StopIteration):
                        runpy.run_path(str(scripts / name))
                parser = capture.call_args.args[0]
                self.assertIsNone(parser.parse_args([]).setup)
                for number in range(1, 7):
                    self.assertEqual(parser.parse_args(["--setup", str(number)]).setup, number)
                with patch.object(sys, "stderr", Mock()):
                    for invalid in ("0", "7"):
                        with self.assertRaises(SystemExit):
                            parser.parse_args(["--setup", invalid])
                self.assertTrue(parser.parse_args([]).armature)
                self.assertTrue(parser.parse_args(["--armature"]).armature)
                self.assertFalse(parser.parse_args(["--no-armature"]).armature)
                if name == "play.py":
                    self.assertEqual(parser.parse_args(["--armature_preview"]).armature_preview, "proposed")
                    self.assertEqual(parser.parse_args(["--zero_armature_preview"]).armature_preview, "zero")

    def test_training_override_preserves_all_other_environment_settings(self):
        from test_experiment_configs import freeze, load_configs

        env_type, _, _, _ = load_configs()
        cfg = env_type()
        before = freeze(cfg)
        self.assertEqual(armature.configure_armature(cfg), 1.)
        self.assertEqual(freeze(env_type()), before)
        before["scene"]["robot"]["actuators"]["arm"]["armature"] = armature.ARMATURE
        before["terminations"]["hand_velocity"] = None
        self.assertEqual(freeze(cfg), before)
        self.assertIsNot(cfg.scene.robot.actuators["arm"].armature, armature.ARMATURE)

    def test_runtime_check_covers_other_environments_and_velocity_termination(self):
        values = torch.tensor([list(armature.ARMATURE.values())] * 2)
        robot = Record(find_joints=lambda names, **kwargs: (list(range(6)), names),
                       root_physx_view=Record(get_dof_armatures=lambda: values))
        env = Record(scene={"robot": robot}, termination_manager=Record(active_terms=["hand_velocity"]))
        with self.assertRaisesRegex(RuntimeError, "termination is still active"):
            armature.verify_armature(env)
        env.termination_manager.active_terms.clear()
        values[1, 2] = 0.
        with self.assertRaisesRegex(RuntimeError, "mismatch in env 1"):
            armature.verify_armature(env)

    def test_only_arm_and_velocity_termination_are_overridden(self):
        joints = list(preview.ARMATURE)
        actuators = {"arm": Record(armature=None), "hand": Record(armature=0.0001)}
        terms = Record(hand_velocity=Record(params={"max_velocity": 1.0}),
                       time_out=True, object_drop=True, target_displacement=True, shelf_displacement=True)
        cfg = Record(scene=Record(robot=Record(actuators=actuators)), terminations=terms,
                     actions=Record(arm_action=Record(joint_names=joints)))
        agent = Record(actor=Record(compile_model=True), critic=Record(compile_model=True))
        for enabled in (True, False):
            with self.subTest(use_armature=enabled):
                terms.hand_velocity = Record(params={"max_velocity": 1.0})
                self.assertEqual(preview.configure_preview(cfg, agent, use_armature=enabled), 1.)
                self.assertIsNone(terms.hand_velocity)
                self.assertTrue(all((terms.time_out, terms.object_drop, terms.target_displacement, terms.shelf_displacement)))
                self.assertEqual(actuators["hand"].armature, 0.0001)
                if enabled:
                    self.assertEqual(list(actuators["arm"].armature.values()),
                                     [1.73119, 1.53147, 1.86773, 0.21349, 0.20968, 0.21081])
                else:
                    self.assertEqual(actuators["arm"].armature, 0.0)

    def test_arm_only_and_terminal_sample(self):
        values = torch.tensor([list(preview.ARMATURE.values())])
        robot = Record(find_joints=lambda names, **kwargs: (list(range(6)), names),
                       root_physx_view=Record(get_dof_armatures=lambda: values))
        env = Record(sim=Record(has_gui=lambda: False), scene={"robot": robot}, step_dt=.02,
                     cfg=Record(viewer=Record(env_index=0)), termination_manager=Record(active_terms=[]),
                     _contact_mdp=Record(robot_observation_dim=202, cfg=Record(joint_velocity_scale=2.)))
        monitor = preview.JointVelocityMonitor(env, 1.0, None)
        self.assertEqual(monitor.armature_label, "ON")
        with self.assertRaisesRegex(RuntimeError, "PhysX armature mismatch"):
            preview.JointVelocityMonitor(env, 1.0, None, use_armature=False)
        values.zero_()
        monitor = preview.JointVelocityMonitor(env, 1.0, None, use_armature=False)
        self.assertEqual(monitor.armature_label, "OFF")
        obs = torch.zeros(1, 356)
        obs[0, -202+12] = -.5  # Exactly -1 rad/s.
        obs[0, -202+18] = 2.   # A fast hand joint.
        obs[0, -101+12] = 2.   # A fast previous sample.
        monitor.update({"terminal_observation": obs}, torch.tensor([0]))
        self.assertEqual(monitor.over_steps, 0)
        self.assertEqual(monitor.history[0][-1], -1.)
        obs[0, -202+17] = -1.25
        monitor.update({"terminal_observation": obs}, torch.tensor([1]))
        self.assertEqual((monitor.over_steps, monitor.peak, monitor.resets), (1, 2.5, 1))
        self.assertFalse(any(monitor.history))
        self.assertEqual(monitor.episode_steps, 0)


if __name__ == "__main__":
    unittest.main()
