"""Independent reset IK geometry invariants, on CPU without Kit."""
from itertools import product
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

import test_mdp as fixtures

task = fixtures.task


class ResetIKInputTests(unittest.TestCase):
    def test_anchor_grid_keeps_candidate_order_for_all_rotation_masks(self):
        constants = {"start_origin": torch.zeros(3)}
        for axes in product((0., .1), repeat=3):
            rotations = list(product(*[(.05, .95) if a else (.5,) for a in axes]))
            if any(axes):
                rotations.insert(0, (.5, .5, .5))
            expected = [position + rotation + (.5,) * 6
                        for position in product((.05, .5, .95), repeat=3) for rotation in rotations]
            grid = task._anchor_grid(constants, axes)
            torch.testing.assert_close(grid, torch.tensor(expected), rtol=0, atol=0)
            self.assertIs(grid, task._anchor_grid(constants, tuple(a * 2 for a in axes)))

    def test_random_and_retry_rows_reuse_their_own_anchored_obstacles(self):
        fixtures.BatchedRobotKinematicsTests.setUpClass()
        model = fixtures.BatchedRobotKinematicsTests().model()
        model.shelf_boxes = []
        env = SimpleNamespace(
            robot_pose_model=model, device="cpu", spawn_rules=task.SpawnRules(x_range=(-.8, -.4)),
            spawn_geometries=tuple(task.ObjectGeometry(str(i), (-.02, -.02, 0.), (.02, .02, .08))
                                   for i in range(2)),
            cfg=SimpleNamespace(independent_scene_resets=True, robot_start=task.RobotStartRules(max_attempts=4)),
        )
        samples = [task.SceneSample((0, 1), 0, 1, {0: (-.7, y, 1.05), 1: (-.55, y, 1.05)},
                                    {0: 0., 1: y}, (-.6, -.4, -.05, .05), (-.55, .2))
                   for y in (-.2, 0., .2)]
        proposals = task._episode_proposals(samples, 2, "cpu", torch.float32)
        cache = SimpleNamespace(samples=samples, proposals=proposals, robot=None)
        seeds = [17, 41, 79]
        default = torch.tensor(model.default_joint_positions, dtype=torch.float32)

        def solve(positions, rotations, branches):
            n = len(positions)
            tcp = torch.eye(4).expand(n, -1, -1).clone()
            tcp[:, :3, 3] = positions
            return default.expand(n, -1), torch.ones(n, dtype=torch.bool), None, None, tcp

        def clear(_env, _frames, _joints, tcp, centers, *_):
            # A swapped scene can still pass IK. Check TCP proposals against the
            # matching obstacle row, including a retry of a non-contiguous subset.
            self.assertTrue(((tcp[:, 1, 3] - centers[:, 1, 1]).abs() <= .08).all())
            return torch.ones(len(tcp), dtype=torch.bool), centers[:, 1, 1]

        with patch.object(model, "solve_batch", side_effect=solve), \
             patch.object(task, "_robot_candidate_clearance", side_effect=clear):
            anchor = default.expand(3, -1)
            reference = task._sample_robot_starts(
                env, samples, seeds, proposals=proposals, anchor_positions=anchor, return_tensors=True)
            with patch.object(task, "_scene_boxes_tensor", wraps=task._scene_boxes_tensor) as boxes, \
                 patch.object(task, "_robot_start_regions", wraps=task._robot_start_regions) as regions:
                task._sample_robot_starts(env, samples, seeds, scene_cache=cache, return_tensors=True)
                for rows in (None, torch.tensor([2, 0])):
                    subset = range(3) if rows is None else rows.tolist()
                    actual = task._sample_robot_starts(
                        env, [samples[i] for i in subset], [seeds[i] for i in subset],
                        scene_cache=cache, scene_rows=rows, anchor_positions=anchor[list(subset)], return_tensors=True)
                    for value, full in zip(actual, reference):
                        torch.testing.assert_close(value, full[list(subset)], rtol=0, atol=0)
                self.assertEqual((boxes.call_count, regions.call_count), (1, 1))
