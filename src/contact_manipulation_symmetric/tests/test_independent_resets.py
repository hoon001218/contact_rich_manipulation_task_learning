"""Independent scene selection and commit invariants, without Kit."""
from dataclasses import replace
import os
from types import SimpleNamespace
from unittest.mock import Mock, patch
import unittest

import torch

import test_mdp as fixtures

task = fixtures.task


class IndependentResetTests(unittest.TestCase):
    @staticmethod
    def commit(env, ids=None):
        # reset_scene hands its one-use authorization to reset_task.
        env._episode_reset.mdp_reset_scene = env.task_scene_data
        env._episode_reset.mdp_reset_ids = ids
        task.reset_task(env, ids)

    def test_only_fixed_catalog_reused_across_independent_resets(self):
        cached, _, _ = fixtures.native_fixture()
        direct, _, _ = fixtures.native_fixture()
        cached._episode_reset = SimpleNamespace()
        ids = torch.tensor([2, 0])
        with patch.object(task, "_prepare_reset_catalog", wraps=task._prepare_reset_catalog) as prepare:
            self.commit(cached)
            task.reset_task(direct)
            for env in (cached, direct):
                scene = env.task_scene_data
                scene.object_ids[ids, 0] = 1
                scene.observed_ids[ids, 1] = 1
                scene.target_id[ids] = 1
                scene.access_region[ids, 1] += .03
                scene.geometry_b[ids, 1, 0] += .04
            self.commit(cached, ids)
            self.assertEqual(prepare.call_count, 2)
            self.assertEqual(cached.sensor_read_count, 1)
            task.reset_task(direct, ids)
            self.assertEqual(prepare.call_count, 3)
        for name, value in vars(direct._contact_mdp).items():
            if isinstance(value, torch.Tensor):
                torch.testing.assert_close(getattr(cached._contact_mdp, name), value, rtol=0, atol=0)
        for name in ("object_ids", "local_center", "local_corners", "upright"):
            torch.testing.assert_close(getattr(cached._contact_mdp.bindings, name),
                                       getattr(direct._contact_mdp.bindings, name), rtol=0, atol=0)
        self.assertEqual(cached._contact_mdp.bindings.object_ids[:, 0].tolist(), [1, 2, 1])

    def test_reused_catalog_does_not_skip_episode_checks(self):
        env, _, _ = fixtures.native_fixture()
        env._episode_reset = SimpleNamespace()
        env.cfg.max_spaces = 6
        scene = env.task_scene_data
        scene.spaces_b = torch.zeros(3, 6, 9)
        scene.relocation_regions = torch.zeros(3, 1, 4, 2)
        scene.relocation_vertex_counts = torch.full((3, 1), 4)
        scene.relocation_valid = torch.ones(3, 1, dtype=torch.bool)
        self.commit(env)
        for name, index, value, message in (
            ("access_region", (1, 0), 1., "access_region"),
            ("relocation_vertex_counts", (1, 0), 5, "relocation regions"),
            ("relocation_regions", (1, 0, 2, 0), torch.nan, "relocation regions"),
            ("spaces_b", (1, 0, 1), torch.nan, "spaces_b"),
            ("geometry_b", (1, 0, 0), torch.nan, "Valid geometry"),
            ("observed_ids", (1, 1), 3, "distinct active objects"),
            ("object_ids", (1, 3), 4, "catalog bounds"),
            ("object_ids", (1, 3), 3, "must be unique"),
            ("blocker_id", 1, 2, "distinct active target"),
        ):
            field = getattr(scene, name)
            original = field[index].clone()
            field[index] = value
            with self.subTest(field=name), self.assertRaisesRegex(ValueError, message):
                self.commit(env, torch.tensor([1]))
            field[index] = original

    def test_replaced_catalog_and_direct_resets_are_revalidated(self):
        env, _, _ = fixtures.native_fixture()
        env._episode_reset = SimpleNamespace()
        self.commit(env)
        scene = env.task_scene_data
        scene.upper = scene.upper.clone()
        scene.upper[2, 0] += .02
        self.commit(env, torch.tensor([1]))
        self.assertAlmostEqual(float(env._contact_mdp.bindings.local_center[1, 0, 0]), .01)
        scene.workspace_bounds[1, 0] = torch.nan
        with self.assertRaisesRegex(ValueError, "workspace_bounds"):
            task.reset_task(env, torch.tensor([1]))
        scene.workspace_bounds = scene.workspace_bounds.clone()
        with self.assertRaisesRegex(ValueError, "workspace_bounds"):
            self.commit(env, torch.tensor([0]))

    @unittest.skipUnless(os.name == "posix", "POSIX reset workers")
    def test_workers_match_serial_and_close(self):
        from contact_manipulation_symmetric.placement.workers import ResetWorkers

        catalog = fixtures.EpisodeLayoutTests.catalog(copies=8)
        rules = task.SpawnRules(generation_mode="sequential", min_objects=15, max_objects=25)
        jobs = [
            (rules, 3, None, None, dict(layout=(-1, "blocked", "front"), background_progress=0., initial_neighbors=5)),
            (rules, 4, None, None, dict(layout=(1, "direct", "direct"))),
            (rules, 5, None, None, dict(layout=(1, "front", "blocked"))),
        ]
        expected = [task.sample_sequential_scene(catalog, rules, seed=seed, **kwargs)
                    for _, seed, _, _, kwargs in jobs]
        pool = ResetWorkers(catalog, 2)
        children = [proc for _, proc in pool._workers]
        try:
            self.assertEqual(pool.layouts(jobs), expected)
            self.assertEqual(pool.layouts(jobs[::-1]), expected[::-1])
        finally:
            pool.close()
        self.assertEqual([proc.poll() for proc in children], [0, 0])

    def test_new_layout_for_selected_rows_only(self):
        env, generate, _, generated = fixtures.SequentialSceneGenerationTests.builder_fixture()
        env.cfg.independent_scene_resets = env.cfg.dynamic_parking = True
        env.cfg.relocation_include_front_corridors = False
        env.sim.cfg = SimpleNamespace(gravity=(0., 0., -9.81))
        env.scene["object_collection"].refresh_parking = Mock()
        env._blocker_contact_hold = Mock()
        scene, runtime = env.task_scene_data, env._episode_reset
        scene.relocation_regions = scene.relocation_vertex_counts = scene.relocation_valid = None
        # The fixture alternates Blocker IDs and contracts the number of
        # reserved patches on the second reset to expose stale padding.
        def propose(*args, **kwargs):
            kwargs["blocker_id"] = 1 + len(generated) % 3
            sample = generate(*args, **kwargs)
            pockets = ((-.9, -.8, .2, .3), (-.9, -.8, -.3, -.2))
            return replace(sample, reserved_regions=pockets[:2 if len(generated) <= 5 else 1],
                           parameter_certificate={})

        def solve(env, samples, seeds, *, return_tensors=False, **kwargs):
            q = torch.arange(len(samples)).float()[:, None].expand(-1, 12)
            if return_tensors:
                return torch.cat((q, q.new_ones(len(samples), 5)), 1), q.new_zeros(len(samples), 6)
            torch.testing.assert_close(kwargs["anchor_positions"], q)
            return [(row + 1, torch.ones(6), torch.ones(3)) for row in q]

        with patch.object(task, "sample_sequential_scene", side_effect=propose) as draw, \
             patch.object(task, "_sample_robot_starts", side_effect=solve), \
             patch.object(task, "_check_physical_robot_starts",
                          side_effect=lambda env, samples, *a: torch.ones(len(samples), dtype=torch.bool)), \
             patch.object(task, "scene_sampling_parameters", wraps=task.scene_sampling_parameters) as phases:
            task.reset_scene(env)
            before = [t.clone() for t in (scene.geometry_b, runtime.episode_seeds, scene.blocker_id)]
            ids = torch.tensor([4, 1])
            task.reset_scene(env, ids)
        self.assertEqual(len(generated), 7)
        self.assertFalse(hasattr(runtime, "shared_template"))
        self.assertFalse(hasattr(runtime, "next_scene_step"))
        torch.testing.assert_close(runtime.reset_counts, torch.tensor([1, 2, 1, 1, 2]))
        self.assertEqual([call.args[1] for call in phases.call_args_list],
                         [call.kwargs["seed"] for call in draw.call_args_list])
        self.assertEqual(runtime.vision.observe_at_viewpoint.call_count, 2)
        self.assertEqual(scene.relocation_valid.sum(1).tolist(), [2, 1, 2, 2, 1])
        self.assertFalse(scene.relocation_regions[ids, 1].any())
        self.assertFalse(scene.relocation_vertex_counts[ids, 1].any())
        for t, old in zip((scene.geometry_b, runtime.episode_seeds, scene.blocker_id), before):
            torch.testing.assert_close(t[[0, 2, 3]], old[[0, 2, 3]])
        for i in ids.tolist():
            self.assertEqual(int(runtime.episode_seeds[i]), task._episode_seed(env.cfg.seed, i, 1))
        self.assertEqual(scene.blocker_id[ids].tolist(), [3, 1])
        self.assertEqual(env._blocker_contact_hold.configure_blocker.call_count, 2)
        self.assertIs(env._blocker_contact_hold.configure_blocker.call_args.args[0], scene.blocker_id)

    def test_batched_relocation_matches_single_scene_corridors(self):
        rules = task.SpawnRules(generation_mode="sequential")
        goals = ((-.9, -.8, .2, .3), (-.9, -.8, -.3, -.2))
        samples = []
        for size in (1, 2):
            strips = [(r[1], rules.x_range[1], *r[2:]) for r in goals[:size]]
            samples.append(SimpleNamespace(reserved_regions=goals[:size], parameter_certificate={
                "sequential_state": {"pocket_front_corridors": strips}}))
        for front in (False, True):
            opts = dict(include_front_corridors=front, device="cpu", dtype=torch.float32)
            batched = task._independent_relocation(samples, rules, **opts)
            for i, sample in enumerate(samples):
                single = task.build_initial_relocation_regions(sample, (), rules, **opts)
                for values, reference in zip(batched, single):
                    torch.testing.assert_close(values[i, :len(reference)], reference)
                    self.assertFalse(values[i, len(reference):].any())
