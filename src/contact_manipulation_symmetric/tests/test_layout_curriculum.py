"""CPU checks for the native layout term, shared scene timing and checkpoint playback."""

import random
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import test_mdp as fixtures
from contact_manipulation_symmetric.mdp import curriculums as cur


RUNNER = SimpleNamespace(num_steps_per_env=36)


def make_cfg(mode="main"):
    return SimpleNamespace(
        scene_layout_mode=mode, seed=42, layout_two_object_warmup_iterations=5000,
        layout_curriculum_start_iteration=5000, layout_curriculum_end_iteration=15000,
        layout_curriculum_start_weights=(.85, .10, .05), layout_curriculum_end_weights=(1. / 3.,) * 3,
        layout_spawn_height_offset=.001, spawn_object_count_range=(2, 2),
        curriculum=SimpleNamespace(scene_object_count=object(), scene_layout=object()),
        spawn_rules=fixtures.task.SpawnRules(generation_mode="sequential", min_objects=15, max_objects=25,
                                            spawn_height_offset=.0001),
    )


def train_env(completed=0, **overrides):
    cfg = make_cfg()
    vars(cfg).update(overrides)
    managers = SimpleNamespace(CurriculumTermCfg=SimpleNamespace)
    with patch.dict(sys.modules, {"isaaclab.managers": managers}):
        cur.prepare_scene_layout(cfg, RUNNER, completed_iterations=completed, training=True)
    return SimpleNamespace(cfg=cfg, spawn_rules=cfg.spawn_rules, common_step_counter=0)


class LayoutCurriculumTests(unittest.TestCase):
    def test_native_term_updates_at_absolute_steps_and_preserves_capacity(self):
        env = train_env()
        term = env.cfg.curriculum.scene_layout
        self.assertIs(term.func, cur.scene_layout_curriculum)
        self.assertIsNone(env.cfg.curriculum.scene_object_count)
        self.assertEqual(env.spawn_rules.spawn_height_offset, .001)
        for iteration, progress, probabilities in (
            (4999, 0., (1., 0., 0.)),
            (5000, 0., (.85, .1, .05)),
            (10000, .5, (71 / 120, 13 / 60, 23 / 120)),
            (15000, 1., (1 / 3,) * 3),
            (90000, 1., (1 / 3,) * 3),
        ):
            with self.subTest(iteration=iteration):
                env.common_step_counter = iteration * 36
                metrics = term.func(env, [1], **term.params)
                self.assertEqual(metrics["progress"], progress)
                self.assertEqual(metrics["background_progress"], progress)
                self.assertEqual(metrics["warmup"], float(iteration < 5000))
                for name, expected in zip(("easy", "medium", "hard"), probabilities):
                    self.assertAlmostEqual(metrics[name + "_probability"], expected)
                rules, kwargs = cur.scene_sampling_parameters(env, 451)
                self.assertEqual(env.spawn_rules.max_objects, 25)
                if iteration < 5000:
                    self.assertEqual((rules.min_objects, rules.max_objects), (2, 2))
                    self.assertEqual(kwargs["layout"][1:], ("direct", "direct"))
                else:
                    self.assertIs(rules, env.spawn_rules)
                    self.assertEqual(kwargs["background_progress"], None if progress == 1 else progress)

    def test_partial_resets_do_not_draw_layout_or_change_current_scene(self):
        env = train_env(completed=5000)
        env._episode_reset = SimpleNamespace(shared_sample=object(), scene_generation=450)
        before = vars(env._episode_reset).copy()
        term = env.cfg.curriculum.scene_layout
        with patch.object(cur.random, "Random", side_effect=AssertionError("unexpected RNG draw")):
            for i in (0, 50, 90, 399):
                env.common_step_counter = i
                term.func(env, [0, 2], **term.params)
        self.assertEqual(before, vars(env._episode_reset))
        self.assertAlmostEqual(env.cfg.layout_background_progress, 399 / 360000)

    def test_resume_and_play_have_equal_initial_draws_but_only_train_advances(self):
        for completed in (4999, 5000, 8000, 15000):
            with self.subTest(completed=completed):
                env = train_env(completed)
                cfg = make_cfg()
                cur.prepare_playback_layout(cfg, RUNNER, {"iter": completed - 1})
                self.assertIsNone(cfg.curriculum.scene_layout)
                play = SimpleNamespace(cfg=cfg, spawn_rules=cfg.spawn_rules, common_step_counter=99_999)
                for generation in (0, 1, 20, 1349, 1350):
                    self.assertEqual(cur.scene_sampling_parameters(env, generation),
                                     cur.scene_sampling_parameters(play, generation))
                frozen = cur.scene_sampling_parameters(play, 20)
                play.common_step_counter += 100000
                self.assertEqual(cur.scene_sampling_parameters(play, 20), frozen)
                term = env.cfg.curriculum.scene_layout
                env.common_step_counter = (15000 - completed) * 36
                metrics = term.func(env, [0], **term.params)
                self.assertEqual(metrics["progress"], 1.)

    def test_main_random_stream_matches_independent_draws_with_near_side(self):
        for iteration in (0, 5000, 10000, 15000):
            env = train_env(iteration)
            for i in range(128):
                rng = random.Random(f"scene-layout/42/{i}")
                difficulty = rng.choices(range(3), weights=env.cfg.layout_probabilities)[0]
                pair = rng.choice(cur.SCENE_LAYOUTS_BY_DIFFICULTY[difficulty])
                near = rng.choice((-1, 1))
                if iteration < 5000:
                    pair = ("direct", "direct")
                _, kwargs = cur.scene_sampling_parameters(env, i)
                self.assertEqual(kwargs["layout"], (near, *pair))

    def test_rollback_playback_always_uses_full_original_rules(self):
        cfg = make_cfg("rollback")
        cur.prepare_playback_layout(cfg, RUNNER, {"iter": 0})
        env = SimpleNamespace(cfg=cfg, spawn_rules=cfg.spawn_rules)
        self.assertIsNone(cfg.curriculum.scene_layout)
        self.assertIsNone(cfg.curriculum.scene_object_count)
        self.assertIsNone(cfg.spawn_object_count_range)
        self.assertEqual(cur.scene_sampling_parameters(env, 42), (cfg.spawn_rules, {}))
        self.assertEqual(cfg.spawn_rules.spawn_height_offset, .0001)

    def test_invalid_config_is_rejected_before_first_reset(self):
        for overrides in (dict(scene_layout_mode="typo"), dict(layout_curriculum_end_iteration=5000),
                          dict(layout_curriculum_start_weights=(.6, .2, .1)),
                          dict(layout_two_object_warmup_iterations=-1)):
            with self.subTest(overrides=overrides), self.assertRaises(ValueError):
                train_env(**overrides)
        with self.assertRaises(ValueError):
            cur.prepare_playback_layout(make_cfg(), RUNNER, {"iter": -1})


if __name__ == "__main__":
    unittest.main()
