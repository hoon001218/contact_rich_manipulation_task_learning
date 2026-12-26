"""Exercise native time costs with Blocker-only forces and actual XY clipping."""

from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from test_mdp import native_fixture, native_motion_rewards, rewards, task


class TimeWaiverTests(unittest.TestCase):
    def setUp(self):
        self.env, _, _ = native_fixture(3)
        env = self.env
        env.cfg.terminations = {}
        env.cfg.rewards = SimpleNamespace(time_penalty=SimpleNamespace(weight=0.0))
        env.cfg.mdp.wrap_progress_requires_thumb = True
        env.cfg.mdp.wrap_progress_records = True
        env.cfg.independent_scene_resets = True
        env.termination_manager = SimpleNamespace(active_terms=[], terminated=torch.zeros(3, dtype=torch.bool))
        self.force = torch.zeros(3, 17, 3)
        sensor = SimpleNamespace(_blocker_id=env.task_scene_data.blocker_id, blocker_force_w=self.force)
        env.scene["tactile_contact"] = sensor
        env._blocker_progress_contact_binding = sensor, torch.arange(17)
        self.pose = env.scene["object_collection"].data.object_link_pose_w[:, 0]
        self.enclosure = torch.full((3,), .30)
        self.enterContext(patch.object(rewards, "blocker_enclosure", return_value=self.enclosure))
        self.enterContext(native_motion_rewards())
        task.reset_task(env)

    def step(self, x, pads=(1, 5)):
        self.pose[:, 0] = x
        self.force.zero_()
        if pads:
            self.force[:, list(pads), 0] = .02
        self.env.common_step_counter += 1

    def advance(self, x, pads=(1, 5)):
        self.step(x, pads)
        return rewards.time_penalty(self.env)

    def test_exit_while_lifted_release_reentry_and_fresh_exit(self):
        # No contact at t-2. The thumb and finger pads may change at t.
        self.advance(-.1, ())
        self.advance(-.1, (1, 6))
        self.pose[:, 2] = .15
        torch.testing.assert_close(self.advance(-.3, (4, 7)), torch.zeros(3))
        self.assertFalse(task.get_task_state(self.env).success.any())
        self.env.cfg.rewards.time_penalty.weight = -.05
        torch.testing.assert_close(self.advance(-.3, ()), torch.zeros(3))
        # A sliver (~1 mm²) revokes the waiver immediately, even though
        # the center stays outside and native success uses a tolerance.
        torch.testing.assert_close(self.advance(-.24999, (5,)), torch.ones(3))
        overlap = task.get_task_state(self.env).blocker_overlap
        self.assertTrue(((overlap > 0) & (overlap < 1e-5)).all())
        torch.testing.assert_close(self.advance(-.3), torch.ones(3))
        torch.testing.assert_close(self.advance(-.3), torch.ones(3))
        self.advance(-.1)
        torch.testing.assert_close(self.advance(-.3), torch.zeros(3))
        # Requalifying does not require fresh clearance record gains.
        torch.testing.assert_close(rewards.clearance_wrap_improvement(self.env), torch.zeros(3))

    def test_thumb_finger_and_enclosure_required_at_both_endpoints(self):
        for invalid_step in (0, 1):
            with self.subTest(invalid_step=invalid_step):
                self.pose[:, 0] = -.1
                task.reset_task(self.env)
                self.advance(-.1)
                for step, x in enumerate((-.1, -.3)):
                    self.step(x, (0, 1, 5, 6))
                    self.enclosure.fill_(.30)
                    if step == invalid_step:
                        self.force[0, 1] = 0  # Palm + two fingers cannot replace thumb.
                        self.force[1, 5:7] = 0  # Palm + thumb lacks another finger.
                        self.enclosure[2] = .29999
                    torch.testing.assert_close(rewards.time_penalty(self.env), torch.ones(3))
                self.assertFalse(task.get_task_state(self.env).time_waived.any())

    def test_missing_or_invalid_contact_at_each_sample_cannot_be_repaired_outside(self):
        # Total tactile force can also come from non-Blocker objects.
        self.env.sensors.tactile_force.fill_(1.)
        self.step(-.1)
        self.force[0, 1, 0] = .01
        self.force[1, 5, 0] = float("nan")
        torch.testing.assert_close(rewards.time_penalty(self.env), torch.ones(3))
        self.env.sensors.tactile_valid[2, 1] = False
        torch.testing.assert_close(self.advance(-.3), torch.ones(3))
        self.env.sensors.tactile_valid.fill_(True)
        for _ in range(2):
            torch.testing.assert_close(self.advance(-.3), torch.ones(3))

    def test_partial_reset_clears_only_selected_histories_and_waivers(self):
        self.advance(-.1)
        task.reset_task(self.env, torch.tensor([0]))
        self.env.termination_manager.terminated[2] = True
        torch.testing.assert_close(self.advance(-.3), torch.tensor([1., 0., 0.]))
        state = task.get_task_state(self.env)
        self.assertEqual(state.time_waived.tolist(), [False, True, True])
        self.pose[2, 0] = -.1
        task.reset_task(self.env, torch.tensor([2]))
        self.env.termination_manager.terminated.zero_()
        torch.testing.assert_close(self.advance(-.3), torch.tensor([1., 0., 1.]))

    def test_progress_first_also_waives_time_without_a_second_sensor_read(self):
        self.step(-.1)
        rewards.clearance_wrap_improvement(self.env)
        self.step(-.3)
        torch.testing.assert_close(rewards.clearance_wrap_improvement(self.env), torch.full((3,), 2.))
        with patch.object(rewards, "_current_blocker_contacts", side_effect=AssertionError("second read")), \
                patch.object(rewards, "blocker_enclosure", side_effect=AssertionError("second computation")):
            # Two pads open the thumb progress gate but not the three-pad motion gate.
            self.assertFalse(rewards._wrap_state(self.env).wrap_active.any())
            torch.testing.assert_close(rewards.time_penalty(self.env), torch.zeros(3))
            torch.testing.assert_close(rewards.time_penalty(self.env), torch.zeros(3))

    def test_waiver_survives_delayed_time_schedule(self):
        # The reward manager skips the time term entirely when its weight is zero.
        for x in (-.1, -.3):
            self.step(x)
            rewards.clearance_wrap_improvement(self.env)
        self.env.cfg.rewards.time_penalty.weight = -.3
        torch.testing.assert_close(self.advance(-.3, ()), torch.zeros(3))
