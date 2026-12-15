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
