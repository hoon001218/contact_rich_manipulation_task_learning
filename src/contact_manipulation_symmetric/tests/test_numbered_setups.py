"""Exercise the CLI presets and native PPO checkpoint lifecycle without Kit."""

from contextlib import redirect_stdout
from copy import deepcopy
import io
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import torch

from test_experiment_configs import freeze, load_configs
from test_learning import ModelCfg, OnPolicyRunner, SmallVectorEnv, runner_config
from contact_manipulation_symmetric.config.ur5e.agents.ppo import load_checkpoint, prepare_inference_checkpoint
from contact_manipulation_symmetric.setups import configure_setup, resolve_setup


def agent_config():
    cfg = runner_config(ModelCfg())
    cfg["max_iterations"] = 90_000
    for role in ("actor", "critic"):
        cfg[role] = SimpleNamespace(**cfg[role])
    return SimpleNamespace(**cfg)


def runner(agent):
    cfg = deepcopy(vars(agent))
    for role in ("actor", "critic"):
        cfg[role] = vars(cfg[role])
    env = SmallVectorEnv(ModelCfg(**agent.actor.model_cfg))
    return OnPolicyRunner(env, cfg, log_dir=None, device="cpu")


class NumberedSetupTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.env_type, cls.agent_type, _, _ = load_configs()

    def test_numbered_setups_preserve_all_other_settings(self):
        for number in range(1, 7):
            with self.subTest(number=number):
                env, agent = self.env_type(), self.agent_type()
                before, original_ppo = freeze(env), freeze(agent.algorithm)
                configure_setup(env, agent, number)
                before["setup"] = number
                before["time_penalty_start_fraction"] = .5 if number == 1 else 0.
                before["rewards"]["time_penalty"]["weight"] = -.3 if number == 1 else -.05
                self.assertEqual(freeze(env), before)
                self.assertEqual(freeze(agent.algorithm), original_ppo)
                for model in (agent.actor, agent.critic):
                    self.assertEqual(model.model_cfg["setup"], number)
                    self.assertEqual(model.model_cfg["scene_readout"], "flat_mlp" if number == 3 else "attention")
                    self.assertEqual(model.hidden_dims, [392, 256, 128] if number == 3 else [256, 128])
                    self.assertEqual(model.activation, "elu")

    def test_play_and_resume_each_setup_including_same_width_mismatches(self):
        with TemporaryDirectory() as directory, redirect_stdout(io.StringIO()):
            path = Path(directory) / "model.pt"
            for number in range(1, 7):
                with self.subTest(number=number):
                    agent = agent_config()
                    configure_setup(self.env_type(), agent, number)
                    source = runner(agent)
                    saved = dict(source.alg.save(), iter=8700, infos={})
                    torch.save(saved, path)
                    self.assertEqual(resolve_setup(None, saved), number)
                    self.assertEqual(resolve_setup(number, saved), number)
                    env, player = self.env_type(), agent_config()
                    checkpoint = prepare_inference_checkpoint(player, path, env_cfg=env)
                    self.assertEqual(env.setup, number)
                    self.assertEqual(env.rewards.time_penalty.weight, 0. if number == 1 else -.05)
                    for inference, cfg in ((True, player), (False, agent)):
                        restored = runner(cfg)
                        load_checkpoint(restored, path, inference=inference, checkpoint=checkpoint)
                        self.assertEqual(restored.current_learning_iteration, 8700)
                        for role in ("actor", "critic"):
                            self.assertEqual(getattr(restored.alg, role).cfg.setup, number)
                    with self.assertRaisesRegex(ValueError, "requested --setup"):
                        prepare_inference_checkpoint(player, path, setup=number % 6 + 1)
                    saved["critic_state_dict"]["_extra_state"]["model_cfg"]["setup"] = number % 6 + 1
                    with self.assertRaisesRegex(ValueError, "different setup"):
                        resolve_setup(None, saved)

    def test_untagged_base_checkpoint_retains_native_weights(self):
        with TemporaryDirectory() as directory, redirect_stdout(io.StringIO()):
            path = Path(directory) / "base.pt"
            agent = agent_config()
            configure_setup(self.env_type(), agent, 1)
            source = runner(agent)
            saved = dict(source.alg.save(), iter=8700, infos={})
            for role in ("actor", "critic"):
                del saved[role + "_state_dict"]["_extra_state"]["model_cfg"]["setup"]
            torch.save(saved, path)
            self.assertIsNone(resolve_setup(None, saved))
            for number in (3, 4, 5, 6):
                with self.assertRaisesRegex(ValueError, "unnumbered"):
                    resolve_setup(number, saved)
            env, player = self.env_type(), agent_config()
            prepare_inference_checkpoint(player, path, env_cfg=env, setup=1)
            self.assertIsNone(player.actor.model_cfg["setup"])
            load_checkpoint(runner(player), path, inference=True)
            resumed = runner(agent)
            load_checkpoint(resumed, path)
            self.assertEqual(resumed.alg.actor.cfg.setup, 1)
            self.assertEqual(resumed.current_learning_iteration, 8700)
            self.assertNotIn("setup", torch.load(path, weights_only=False)["actor_state_dict"]["_extra_state"]["model_cfg"])
            for label, weight in ((44998, 0.), (44999, -.3), (45000, -.3)):
                configure_setup(env, player, 1, playback_iteration=label)
                self.assertEqual(env.rewards.time_penalty.weight, weight)
            (path.parent / "params").mkdir()
            (path.parent / "params/agent.yaml").write_text("max_iterations: 10000\n")
            prepare_inference_checkpoint(player, path, env_cfg=env, setup=1)
            self.assertEqual(env.rewards.time_penalty.weight, -.3)

    def test_preview_and_inconsistent_sensor_override(self):
        env, agent = self.env_type(), agent_config()
        env.setup = 4
        with self.assertRaisesRegex(ValueError, "--setup"):
            configure_setup(env, agent, None)
        env.setup = None
        configure_setup(env, agent, 1, preview=True)
        self.assertEqual(env.rewards.time_penalty.weight, 0.)
