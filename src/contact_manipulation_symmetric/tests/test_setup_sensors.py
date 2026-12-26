"""CPU checks for sensor ablations at the shared actor/critic observation boundary."""

from itertools import product
from types import SimpleNamespace
import unittest

import torch

from test_mdp import native_fixture, obs, task


def expected_history(history, setup):
    expected = history.clone()
    if setup in (4, 6):
        expected[..., 31:37] = 0
    if setup in (5, 6):
        expected[..., 37:54] = 0
    return expected


class SetupSensorTests(unittest.TestCase):
    def test_only_requested_sensor_channels_are_masked_in_every_sample(self):
        geometry = torch.randn(3, 10, 10)
        spaces = torch.randn(3, 6, 9)
        for setup, steps, width in product((None, 1, 2, 3, 4, 5, 6), (1, 2), (66, 101)):
            with self.subTest(setup=setup, steps=steps, width=width):
                history = torch.randn(3, steps, width)
                history[..., 37:54] = torch.randint(-1, 2, (3, steps, 17))
                original = history.clone()
                packed = obs.pack_policy_observation(geometry, history, spaces, setup=setup)
                masked = expected_history(original, setup)
                expected = torch.cat((geometry.flatten(1), spaces.flatten(1), masked.flatten(1)), dim=-1)
                torch.testing.assert_close(packed, expected)
                torch.testing.assert_close(history, original)

    def test_reset_rollout_terminal_and_partial_reset_keep_raw_feedback_for_monitor(self):
        for setup in (4, 5, 6):
            with self.subTest(setup=setup):
                env, action, _ = native_fixture()
                env.cfg.setup = setup
                recorded = []
                env._tensorboard_sensor_monitor = SimpleNamespace(record=lambda batch: recorded.append(batch.sample.clone()))
                task.reset_task(env)
                state = env._contact_mdp

                def check_inputs():
                    expected = expected_history(state.history, setup)
                    torch.testing.assert_close(obs.current_robot_sample(env), expected[:, 0])
                    torch.testing.assert_close(obs.previous_robot_sample(env), expected[:, 1])
                    torch.testing.assert_close(obs.critic_observation(env), obs.policy_observation(env))

                self.assertTrue(state.history[:, 0, 37:54].eq(-1).all())
                check_inputs()
                action.normalized_actions.fill_(.25)
                env.sensors.tactile_force[:, 0, 0] = 1.
                env.sensors.tactile_valid[:, 1] = False
                for step in (1, 2):
                    env.sensors.ideal_wrench[:, 0] += 1.
                    env.common_step_counter = step
                    terminal = obs.policy_observation(env).clone()
                    check_inputs()
                    torch.testing.assert_close(env.extras["terminal_observation"], terminal)
                raw = torch.stack(recorded[::-1], dim=1)
                self.assertTrue(raw[..., 31:37].ne(0).all())
                self.assertTrue(raw[..., 37].eq(1).all())
                self.assertTrue(raw[..., 38].eq(-1).all())
                torch.testing.assert_close(state.history, raw)
                torch.testing.assert_close(obs.current_robot_sample(env)[:, 54:66], action.normalized_actions)
                task.reset_task(env, torch.tensor([1]))
                check_inputs()
                torch.testing.assert_close(env.extras["terminal_observation"], terminal)
                torch.testing.assert_close(obs.policy_observation(env)[[0, 2]], terminal[[0, 2]])
