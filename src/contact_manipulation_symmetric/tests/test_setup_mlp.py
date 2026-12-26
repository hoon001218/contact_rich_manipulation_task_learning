"""CPU checks for whole-observation MLPs and sensor ablations in both PPO models."""

from pathlib import Path
import sys
import unittest

import torch
from tensordict import TensorDict

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from contact_manipulation_symmetric.config.ur5e.agents.model import (
    ModelCfg, NativeContactActor, NativeContactCritic, build_policy_masks,
)


def models(setup, *, normalize=False):
    flat = setup == 3
    cfg = ModelCfg(setup=setup, scene_frame="base", max_spaces=6, step_features=101,
                   scene_readout="flat_mlp" if flat else "attention")
    objects = torch.ones(3, 10, 10)
    objects[:, -1] = 0
    spaces = torch.ones(3, 6, 9)
    spaces[:, -1] = 0
    history = torch.randn(3, 2, 101)
    history[..., 37:54] = torch.randint(0, 2, (3, 2, 17))
    history[0, 1] = 0  # Previous sample unavailable on reset.
    raw = torch.cat([values.flatten(1) for values in (objects, spaces, history)], dim=-1)
    obs = TensorDict({"policy": raw, "critic": raw.clone()}, batch_size=[3])
    groups = {"actor": ["policy"], "critic": ["critic"]}
    params = dict(model_cfg=cfg, hidden_dims=[392, 256, 128] if flat else [256, 128],
                  activation="elu", obs_normalization=normalize, max_forward_batch_size=2)
    return obs, NativeContactActor(obs, groups, "actor", 12, **params), NativeContactCritic(
        obs, groups, "critic", 1, **params,
    )


class SetupModelTests(unittest.TestCase):
    def test_setup_numbers_and_legacy_checkpoint(self):
        for invalid in (0, 7, False, 2.0, "3"):
            with self.assertRaisesRegex(ValueError, "setup"):
                ModelCfg(setup=invalid)
        _, actor, _ = models(None)
        state = actor.state_dict()
        del state["_extra_state"]["model_cfg"]["setup"]
        actor.load_state_dict(state)

    def test_flat_model_uses_every_slot_in_one_mlp(self):
        obs, actor, critic = models(3)
        for model, n_params, width in ((actor, 275008, 12), (critic, 273577, 1)):
            self.assertIsNone(model.encoder.scene_encoder)
            self.assertEqual(sum(p.numel() for p in model.encoder.parameters()), 0)
            self.assertEqual(sum(p.numel() for p in model.parameters()), n_params)
            self.assertEqual(model.cfg.scene_dim, 154)
            self.assertEqual(model.cfg.observation_dim, 356)
            torch.testing.assert_close(model.get_latent(obs), obs["policy"])
            torch.testing.assert_close(model(obs), model.mlp(obs["policy"]))
            self.assertEqual(model(obs).shape, (3, width))
            self.assertEqual(model.state_dict()["_extra_state"]["model_cfg"]["setup"], 3)

        # Include the stochastic PPO path, gradients and checkpoint replay.
        sampled = actor(obs, stochastic_output=True)
        self.assertEqual(actor.distribution.std_param.shape, (12,))
        (actor.get_output_log_prob(sampled).mean() + critic(obs).mean()).backward()
        for model in (actor, critic):
            self.assertTrue(all(p.grad is not None and p.grad.isfinite().all() for p in model.parameters()))
        _, restored_actor, restored_critic = models(3)
        for source, restored in ((actor, restored_actor), (critic, restored_critic)):
            restored.load_state_dict(source.state_dict())
            torch.testing.assert_close(restored(obs), source(obs))

    def test_flat_model_masks_padded_slots_and_missing_samples(self):
        obs, actor, critic = models(3)
        for values in obs.values():
            values[:, 90:100] = torch.nan
            values[:, 145:154] = torch.inf
            values[0, -1] = 1.0  # History sample with a zero TCP quaternion.
            values[1, 154 + 37] = -1
        expected = obs["policy"].clone()
        expected[:, 90:100] = 0
        expected[:, 145:154] = 0
        expected[0, -101:] = 0
        expected[1, 154 + 37] = 0
        for model in (actor, critic):
            torch.testing.assert_close(model.get_latent(obs), expected)

    def test_excluded_measurements_cannot_change_actions_values_or_masks(self):
        for setup, excluded in ((4, slice(31, 37)), (5, slice(37, 54)), (6, slice(31, 54))):
            with self.subTest(setup=setup):
                obs, actor, critic = models(setup, normalize=True)
                poisoned = obs.clone()
                for values in poisoned.values():
                    values[:, -202:].view(3, 2, 101)[..., excluded] = torch.nan
                before = build_policy_masks(obs["policy"], actor.cfg)
                after = build_policy_masks(poisoned["policy"], actor.cfg)
                self.assertTrue(torch.equal(before.history_valid, after.history_valid))
                self.assertTrue(torch.equal(before.tactile_valid, after.tactile_valid))
                self.assertEqual(bool(before.tactile_valid.any()), setup == 4)
                for model in (actor, critic):
                    expected = obs["policy"][:, -202:].view(3, 2, 101).clone()
                    expected[..., excluded] = 0
                    raw = model.encoder.history_input(poisoned["policy"], masks=after)
                    torch.testing.assert_close(raw.view_as(expected), expected)
                    model.update_normalization(poisoned)
                    means = model.obs_normalizer.mean.view(2, 101)
                    self.assertEqual(means[..., excluded].count_nonzero(), 0)
                    # Nonzero saved means must not reintroduce excluded inputs.
                    model.obs_normalizer._mean.fill_(0.5)
                    history = model.get_latent(obs)[:, -202:].view(3, 2, 101)
                    self.assertEqual(history[..., excluded].count_nonzero(), 0)
                    self.assertEqual(history[0, 1].count_nonzero(), 0)
                    self.assertGreater(history[..., 54:66].count_nonzero(), 0)
                    torch.testing.assert_close(model(obs), model(poisoned), rtol=0, atol=0)
