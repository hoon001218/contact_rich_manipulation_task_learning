"""Check preview isolation and pre-reset telemetry without importing Isaac Sim."""
import importlib.util
from pathlib import Path
from types import SimpleNamespace as Record
import unittest

import torch

path = Path(__file__).resolve().parents[1] / "contact_manipulation_symmetric/armature_preview.py"
spec = importlib.util.spec_from_file_location("armature_preview", path)
preview = importlib.util.module_from_spec(spec)
spec.loader.exec_module(preview)


class ArmaturePreviewTest(unittest.TestCase):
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
