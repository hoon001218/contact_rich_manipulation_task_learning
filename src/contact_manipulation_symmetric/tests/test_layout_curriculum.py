"""CPU checks for reset-time layout sampling, episode timing and checkpoint playback."""

import random
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

import test_mdp as fixtures
from contact_manipulation_symmetric.config import object_pool
from contact_manipulation_symmetric.mdp import curriculums as cur


RUNNER = SimpleNamespace(num_steps_per_env=36)


def make_cfg(mode="main"):
    return SimpleNamespace(
        scene_layout_mode=mode, seed=42, layout_two_object_warmup_iterations=0,
        layout_initial_neighbor_range=(5, 7),
        layout_curriculum_start_iteration=5000, layout_curriculum_end_iteration=15000,
        layout_curriculum_start_weights=cur.EQUAL_LAYOUT_WEIGHTS, layout_curriculum_end_weights=cur.EQUAL_LAYOUT_WEIGHTS,
        layout_spawn_height_offset=.001, spawn_object_count_range=(2, 2),
        curriculum=SimpleNamespace(scene_object_count=object(), scene_layout=object()),
        spawn_rules=fixtures.task.SpawnRules(generation_mode="sequential", min_objects=object_pool.MIN_ACTIVE_OBJECTS,
                                            max_objects=object_pool.MAX_ACTIVE_OBJECTS,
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
        for iteration, progress in ((0, 0.), (4999, 0.), (5000, 0.), (10000, .5), (15000, 1.), (90000, 1.)):
            with self.subTest(iteration=iteration):
                env.common_step_counter = iteration * 36
                metrics = term.func(env, [1], **term.params)
                self.assertEqual(metrics["progress"], progress)
                self.assertEqual(metrics["background_progress"], progress)
                self.assertEqual(metrics["warmup"], 0.)
                for name in ("easy", "medium", "hard"):
                    self.assertAlmostEqual(metrics[name + "_probability"], 1 / 3)
                rules, kwargs = cur.scene_sampling_parameters(env, 451)
                self.assertEqual(env.spawn_rules.max_objects, object_pool.MAX_ACTIVE_OBJECTS)
                self.assertIs(rules, env.spawn_rules)
                self.assertEqual(kwargs["background_progress"], None if progress == 1 else progress)
                self.assertEqual("initial_neighbors" in kwargs, progress < 1)

    def test_count_includes_route_obstacles_and_preserves_required_guards(self):
        for fixed, draw, expected in ((2, 5, (7, 11, 15)), (6, 6, (8, 11, 15)), (9, 5, (9, 12, 15))):
            self.assertEqual(tuple(cur.background_object_count(fixed, 15, p, draw) for p in (0., .5, None)),
                             expected)
        self.assertEqual(cur.background_object_count(2, 6, 0., 7), 6)

    def test_legacy_main_schedule_is_still_selectable(self):
        settings = dict(layout_initial_neighbor_range=None, layout_two_object_warmup_iterations=5000,
                        layout_curriculum_start_weights=cur.LEGACY_LAYOUT_WEIGHTS)
        rules, kwargs = cur.scene_sampling_parameters(train_env(4999, **settings), 1)
        self.assertEqual((rules.min_objects, rules.max_objects), (2, 2))
        self.assertEqual(kwargs["layout"][1:], ("direct", "direct"))
        env = train_env(5000, **settings)
        self.assertEqual(env.cfg.layout_probabilities, (.85, .10, .05))
        self.assertEqual(env.cfg.layout_background_progress, 0.)
        self.assertNotIn("initial_neighbors", cur.scene_sampling_parameters(env, 1)[1])
        self.assertEqual(train_env(layout_initial_neighbor_range=None).cfg.layout_background_progress, 1.)

    def test_physical_pool_and_policy_slots_stay_fixed_across_density_changes(self):
        task = fixtures.task
        geometries = fixtures.EpisodeLayoutTests.catalog(copies=object_pool.OBJECT_COPIES_PER_ASSET)
        capacity = object_pool.MAX_ACTIVE_OBJECTS
        pool_size = len(geometries)
        lower = torch.tensor([g.lower for g in geometries])
        upper = torch.tensor([g.upper for g in geometries])
        upright = torch.zeros((pool_size, 4))
        upright[:, 0] = 1
        parked = torch.zeros((pool_size, 13))
        parked[:, 3] = 1
        samples = []
        for completed in (0, 10000, 15000):
            env = train_env(completed)
            rules, kwargs = cur.scene_sampling_parameters(env, 0)
            samples.append(task.sample_sequential_scene(geometries, rules, seed=42, **kwargs))
        states, active, slots = task.pack_episode_states(
            parked, samples, lower, upper, upright, max_objects=capacity)
        self.assertEqual(states.shape, (3, pool_size, 13))
        self.assertEqual(active.shape, (3, pool_size))
        self.assertEqual(slots.shape, (3, capacity))
        self.assertEqual(active.sum(1).tolist(), [len(s.active_ids) for s in samples])
        self.assertEqual(len(samples[0].active_ids), 7)
        self.assertLess(len(samples[0].active_ids), len(samples[1].active_ids))
        requested = samples[-1].parameter_certificate["requested_count"]
        self.assertGreaterEqual(requested, object_pool.MIN_ACTIVE_OBJECTS)
        self.assertLessEqual(requested, capacity)
        self.assertEqual(task.MdpCfg().max_objects, 10)

    def test_curriculum_update_does_not_draw_layout_or_change_current_scene(self):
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

    def test_independent_draws_follow_row_key_and_current_curriculum(self):
        env = train_env(independent_scene_resets=True)
        term = env.cfg.curriculum.scene_layout

        def draw(env_id, reset_count):
            key = fixtures.task._episode_seed(env.cfg.seed, env_id, reset_count)
            return cur.scene_sampling_parameters(env, key)[1]

        with self.assertRaisesRegex(ValueError, "reset key"):
            cur.scene_sampling_parameters(env, None)
        first = [draw(row, 0) for row in range(64)]
        self.assertEqual({cur.layout_difficulty(*item["layout"][1:]) for item in first}, {0, 1, 2})
        self.assertEqual({item["layout"][0] for item in first}, {-1, 1})
        self.assertEqual({item["initial_neighbors"] for item in first}, {5, 6, 7})
        subset = [7, 3, 61, 5]
        self.assertEqual([draw(row, 0) for row in subset], [first[row] for row in subset])
        self.assertNotEqual([draw(row, 1) for row in subset], [first[row] for row in subset])
        env.common_step_counter = 10000 * RUNNER.num_steps_per_env
        term.func(env, subset, **term.params)
        self.assertEqual([draw(row, 0) for row in subset],
                         [dict(first[row], background_progress=.5) for row in subset])
        self.assertTrue(all(item["background_progress"] == 0. for item in first))

    def test_independent_timeouts_ignore_shared_deadline(self):
        env = train_env(independent_scene_resets=True)
        env.max_episode_length = 400
        env.episode_length_buf = torch.tensor([1, 399, 400, 401])
        env.common_step_counter = 800
        env._episode_reset = SimpleNamespace(next_scene_step=800)
        self.assertEqual(fixtures.terminations.scene_time_out(env).tolist(), [False, False, True, True])
        env.cfg.independent_scene_resets = False
        self.assertTrue(fixtures.terminations.scene_time_out(env).all())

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
                _, kwargs = cur.scene_sampling_parameters(env, i)
                self.assertEqual(kwargs["layout"], (near, *pair))
                if iteration < 15000:
                    self.assertEqual(kwargs["initial_neighbors"], random.Random(f"neighbor-count/42/{i}").randint(5, 7))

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
                          dict(layout_initial_neighbor_range=(7, 5)), dict(layout_initial_neighbor_range=(-1, 6)),
                          dict(layout_initial_neighbor_range=(5,)), dict(layout_initial_neighbor_range=(5, 6.5)),
                          dict(layout_curriculum_start_weights=(.6, .2, .1)),
                          dict(layout_two_object_warmup_iterations=-1)):
            with self.subTest(overrides=overrides), self.assertRaises(ValueError):
                train_env(**overrides)
        with self.assertRaises(ValueError):
            cur.prepare_playback_layout(make_cfg(), RUNNER, {"iter": -1})


if __name__ == "__main__":
    unittest.main()
