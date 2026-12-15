"""CPU checks for scene geometry shared by rollout, playback and relocation rewards."""

from dataclasses import replace
from itertools import product
import unittest
from unittest.mock import patch

import numpy as np
import torch

import test_mdp as fixtures
from contact_manipulation_symmetric.mdp.layout_generator import LayoutGeometryCache
from contact_manipulation_symmetric.mdp.layout_geometry import lateral_cut_blocked


task = fixtures.task


class LayoutGeometryTests(unittest.TestCase):
    def test_incremental_rectangle_pruning_matches_full_pair_check(self):
        rng = np.random.default_rng(42)
        for _ in range(40):
            free = [(0., 1., 0., 1.)]
            for _ in range(20):
                x, y, w, h = rng.uniform(-.1, 1.), rng.uniform(-.1, 1.), rng.uniform(.03, .4), rng.uniform(.03, .4)
                obstacle = (x, x+w, y, y+h)
                expected = task._sequential_maxrects_cut_all(free, obstacle)
                free = task._sequential_maxrects_cut_all(free, obstacle, pruned=True)
                self.assertEqual(free, expected)

    @classmethod
    def setUpClass(cls):
        cls.geometries = fixtures.EpisodeLayoutTests.catalog(copies=8)
        cls.rules = task.SpawnRules(generation_mode="sequential", min_objects=15, max_objects=25)

    def test_repeated_layout_draws_reuse_only_static_geometry(self):
        cache = LayoutGeometryCache()
        cases = (
            dict(seed=3, layout=(-1, "blocked", "front"), background_progress=0., initial_neighbors=5),
            dict(seed=4, layout=(1, "direct", "direct")),
            dict(seed=5, layout=(1, "front", "blocked")),
        )
        reference = [task.sample_sequential_scene(self.geometries, self.rules, **case) for case in cases]
        with patch("contact_manipulation_symmetric.placement.sampling._check_inputs", wraps=task._check_inputs) as check:
            draws = [task.sample_sequential_scene(self.geometries, self.rules, geometry_cache=cache, **case)
                     for case in cases]
            self.assertEqual(check.call_count, 1)
        for result, expected in zip(draws, reference):
            self.assertEqual(result, expected)
            self.assertEqual(result.parameter_certificate, expected.parameter_certificate)
        self.assertTrue(all(yaw in (0., np.pi/2, np.pi, -np.pi/2) for _, yaw in cache.axis_shapes))

    def test_cached_footprints_respect_catalog_and_rule_changes(self):
        cache = LayoutGeometryCache()
        rules = replace(self.rules)
        catalog = list(self.geometries)
        tiny = ((0., 0.), (.01, 0.), (0., .01))
        catalog[0] = replace(catalog[0], collision_footprint_vertices=tiny, visual_footprint_vertices=tiny)
        catalog[1] = replace(catalog[0], name=catalog[1].name)
        catalog = tuple(catalog)
        first = task.SequentialSceneGenerator(catalog, rules, geometry_cache=cache)
        original = first._shape(0, 0.)
        self.assertNotEqual(first._goal_shape(0, 0.)["bounds"], original["bounds"])
        rules.max_objects -= 1
        second = task.SequentialSceneGenerator(catalog, rules, geometry_cache=cache)
        self.assertIs(second._shape(1, 0.), original)
        self.assertIsNot(second._shape(1, .2), first._shape(1, .2))
        rules.spawn_height_offset += .001
        third = task.SequentialSceneGenerator(catalog, rules, geometry_cache=cache)
        self.assertAlmostEqual(third._shape(1, 0.)["z"], original["z"] + .001)
        # ObjectGeometry excludes hulls from equality comparisons.
        other = (replace(catalog[0], collision_footprint_vertices=()), *catalog[1:])
        self.assertEqual(other, catalog)
        changed = task.SequentialSceneGenerator(other, rules, geometry_cache=cache)
        self.assertNotEqual(changed._shape(0, 0.)["bounds"], original["bounds"])
        rules.max_objects = 1
        with self.assertRaisesRegex(ValueError, "Active object limits"):
            task.SequentialSceneGenerator(other, rules, geometry_cache=cache)

    def test_rollback_seed_preserves_roles_pocket_and_background_draws(self):
        # Snapshot of the original sequential sampler at a906821, before adding layout selection.
        sample = task.sample_sequential_scene(self.geometries, self.rules, seed=42)
        self.assertEqual((sample.target_id, sample.blocker_id), (8, 0))
        self.assertEqual(sample.active_ids, (8, 0, 56, 16, 72, 24, 64, 40, 57, 17, 73, 25, 65, 41, 1, 58, 18, 74, 2))
        np.testing.assert_allclose(sample.reserved_regions, [
            (-.6128725807, -.5443373349, .1849129791, .2493473567),
        ])
        np.testing.assert_allclose(sample.positions[2][:2], (-.8475578304, .0532960333))
        self.assertAlmostEqual(sample.yaws[2], 4.6195330561)

    def test_warmup_reserves_both_sides_and_front_corridors(self):
        rules = replace(self.rules, min_objects=2, max_objects=2)
        sample = task.sample_sequential_scene(self.geometries, rules, seed=42, layout=(-1, "direct", "direct"))
        self.assertEqual(set(sample.active_ids), {sample.target_id, sample.blocker_id})
        self.assertAlmostEqual(sample.access_region[3] - sample.access_region[2], .202 + .020)
        self.assertEqual(len(sample.reserved_regions), 2)
        regions, counts, valid = task.build_initial_relocation_regions(
            sample, self.geometries, rules, include_front_corridors=True, device="cpu", dtype=torch.float64,
        )
        corridors = tuple((hi, rules.x_range[1], low_y, high_y)
                          for _, hi, low_y, high_y in sample.reserved_regions)
        expected = [task.rectangle_polygon(r) for r in (*sample.reserved_regions, *corridors)]
        np.testing.assert_allclose(regions.numpy(), expected)
        self.assertEqual(counts.tolist(), [4] * 4)
        self.assertTrue(valid.all())

    def test_density_only_changes_optional_background(self):
        def sample(progress):
            return task.sample_sequential_scene(self.geometries, self.rules, seed=42,
                                                layout=(-1, "blocked", "front"), background_progress=progress)

        sparse, middle, full = (sample(p) for p in (0., .5, 1.))
        fixed = {full.target_id, full.blocker_id, *full.parameter_certificate["layout_guards"]}
        self.assertGreater(len(fixed), 2)
        self.assertEqual(set(sparse.active_ids), fixed)
        expected = len(fixed) + (full.parameter_certificate["requested_count"] - len(fixed)) // 2
        self.assertEqual(middle.parameter_certificate["requested_count"], expected)
        for scene in (sparse, middle):
            self.assertEqual(scene.reserved_regions, full.reserved_regions)
            for i in fixed:
                self.assertEqual(scene.positions[i], full.positions[i])
                self.assertEqual(scene.yaws[i], full.yaws[i])

    def test_routes_and_barriers_survive_background_fill_on_either_side(self):
        statuses = ("direct", "front", "blocked")
        for near, close, far in product((-1, 1), statuses, statuses):
            if close == far == "blocked":
                continue
            layout = (near, close, far)
            with self.subTest(layout=layout):
                sample = task.sample_sequential_scene(self.geometries, self.rules, seed=42, layout=layout)
                data = sample.parameter_certificate
                self.assertEqual(len(set(sample.active_ids)), len(sample.active_ids))
                routes = {near: close, -near: far}
                paths = data["layout_paths"]
                self.assertEqual(set(paths), {str(s) for s, kind in routes.items() if kind != "blocked"})
                self.assertEqual(len(sample.reserved_regions), len(paths))
                obstacles = [task.footprint_polygon(self.geometries[i], sample.positions[i][:2], sample.yaws[i])
                             for i in sample.active_ids if i != sample.blocker_id]
                self.assertEqual(len(data["layout_barriers"]), sum(kind != "direct" for kind in routes.values()))
                for cut, limit in data["layout_barriers"]:
                    self.assertTrue(lateral_cut_blocked((*self.rules.x_range, *self.rules.y_range), cut,
                                                        data["layout_inscribed_radius_m"], obstacles, x_upper=limit))
                blocker = self.geometries[sample.blocker_id]
                for side, points in paths.items():
                    self.assertEqual(len(points), 2 if routes[int(side)] == "direct" else 3)
                    poses = [task.PlanarPose(x, y, sample.yaws[sample.blocker_id]) for x, y in points]
                    motions = tuple(task.PlanarMotion(a, b) for a, b in zip(poses, poses[1:]))
                    self.assertTrue(task._path_supported_clear(blocker, motions, obstacles, self.rules))
                    footprint = task.footprint_polygon(blocker, points[-1], poses[-1].yaw)
                    boundary = sample.access_region[2 if int(side) < 0 else 3]
                    self.assertTrue(all(int(side) * (y - boundary) > 0 for _, y in footprint))


if __name__ == "__main__":
    unittest.main()
