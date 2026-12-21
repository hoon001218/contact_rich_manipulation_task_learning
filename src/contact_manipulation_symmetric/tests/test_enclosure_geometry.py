"""Analytic and independent half-space checks of the hand occupancy reward."""
from itertools import product
import unittest

import numpy as np
from scipy.spatial import ConvexHull, HalfspaceIntersection
from scipy.spatial.transform import Rotation
import torch

from test_mdp import rewards


def boxes(points, center, half, rotation=(1., 0., 0., 0.), dtype=torch.float64):
    p = torch.as_tensor(points, dtype=dtype)
    def batch(x):
        return torch.as_tensor(x, dtype=dtype).expand(len(p), -1)
    return rewards.blocker_enclosure_quality(p, batch(center), batch(rotation), batch(half))


def cube():
    corners = np.array(list(product([-.05, .05], repeat=3)))
    # Duplicate corners, two extra points on flat faces, one on an edge, and one inside.
    return np.vstack((corners, corners[:5], [0., .05, .05], [0., .05, 0.], [0., 0., .05], [0., 0., 0.]))


class TestEnclosureGeometry(unittest.TestCase):
    def test_box_sizes_external_center_touching_and_empty(self):
        centers = np.zeros((6, 3))
        centers[:, 0] = [0., 0., .075, .125, .3, .025]
        half = np.array([.1, .025, .05, .075, .05, .025])[:, None] * np.ones((1, 3))
        expected = [1., .125, .25, 0., 0., .125]
        for dtype in (torch.float32, torch.float64):
            values = boxes(np.tile(cube(), (6, 1, 1)), centers, half, dtype=dtype)
            torch.testing.assert_close(values, torch.tensor(expected, dtype=dtype), atol=1.e-6, rtol=1.e-6)

    def test_planar_facets_with_duplicate_and_interior_points_are_permutation_invariant(self):
        rng = np.random.default_rng(87)
        p = np.stack([rng.permutation(cube()) for _ in range(20)])
        values = boxes(p, [.01, .02, .03], [.06, .06, .06])
        torch.testing.assert_close(values, torch.full_like(values, .9 * .8))

    def test_rotated_box_and_rigid_frame_invariance(self):
        rng = np.random.default_rng(121)
        rotation = Rotation.random(12, random_state=rng)
        box = rotation * Rotation.from_euler("z", np.pi / 4)
        origins = rng.uniform(-8, 8, (12, 3))
        points = cube() @ rotation.as_matrix().transpose(0, 2, 1) + origins[:, None]
        values = boxes(points, origins, [.05]*3, np.roll(box.as_quat(), 1, axis=1))
        torch.testing.assert_close(values, torch.full_like(values, 2*(np.sqrt(2)-1)), atol=1.e-9, rtol=1.e-9)

    def test_enlarging_box_away_from_hand_does_not_dilute_partial_grasp(self):
        scores = boxes(np.stack([cube(), cube()]), [[.09, 0, 0], [.19, 0, 0]],
                       [[.06, .03, .04], [.16, .03, .04]])
        torch.testing.assert_close(scores, torch.full_like(scores, .2*.6*.8))

    def test_tetrahedron_and_varying_hand_volume(self):
        tetra = np.zeros((17, 3))
        tetra[1:4] = np.eye(3) * .1
        hand = np.stack([tetra, cube(), cube()*2])
        scores = boxes(hand, [[.1, 0., 0.], [0., 0., 0.], [0., 0., 0.]],
                       [[.05, .2, .2], [.025]*3, [.025]*3])
        torch.testing.assert_close(scores, torch.tensor([.125, .125, .125/8], dtype=scores.dtype))

    def test_reference_random_obbs(self):
        # Independent construction of the intersection from all half-spaces.
        rng = np.random.default_rng(940)
        points = rng.uniform(-.09, .09, (100, 17, 3))
        center = points.mean(1) + rng.uniform(-.025, .025, (100, 3))
        rotation = Rotation.random(100, random_state=rng)
        half = rng.uniform(.045, .11, (100, 3))
        expected = []
        for p, c, rot, ext in zip(points, center, rotation.as_matrix(), half):
            hull = ConvexHull(p)
            normals = np.vstack((rot.T, -rot.T))
            planes = np.column_stack((normals, -normals @ c - np.tile(ext, 2)))
            clipped = HalfspaceIntersection(np.vstack((planes, hull.equations)), p.mean(0))
            expected.append(ConvexHull(clipped.intersections).volume / hull.volume)
        for dtype, tol in ((torch.float32, 1e-5), (torch.float64, 1e-9)):
            values = boxes(points, center, half, np.roll(rotation.as_quat(), 1, axis=1), dtype)
            torch.testing.assert_close(values, torch.tensor(expected, dtype=dtype), atol=tol, rtol=tol)

    def test_invalid_and_flat_rows_cannot_poison_other_environments(self):
        points = np.tile(cube(), (8, 1, 1))
        points[1, 5, 2] = np.nan
        points[2, :, 1] = 0.
        points[3] = 0.
        center = np.zeros((8, 3))
        center[4, 2] = np.inf
        half = np.full((8, 3), .025)
        half[5, 0] = 0.
        half[6, 1] = np.nan
        rotations = np.tile([1., 0., 0., 0.], (8, 1))
        rotations[7] = 0.
        values = boxes(points, center, half, rotations)
        torch.testing.assert_close(values, torch.tensor([.125]+[0.]*7, dtype=values.dtype))

    def test_input_shapes(self):
        with self.assertRaises(ValueError):
            boxes(np.zeros((1, 16, 3)), [0.]*3, [.1]*3)
        with self.assertRaises(ValueError):
            boxes(cube()[None], [0.]*3, [.1]*2)
        self.assertEqual(boxes(np.zeros((0,17,3)), [0.]*3, [.1]*3).shape, (0,))


if __name__ == "__main__":
    unittest.main()
