"""CPU checks for collision-certified reference path refinement."""

from pathlib import Path
import math
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from multiview_path import _curve_is_clear, _round_corners, _segment_length, shortest_relocation_path


def rectangle(center, half_width):
    return np.asarray(center) + half_width * np.array(((-1, -1), (1, -1), (1, 1), (-1, 1)))


class ReferencePathTests(unittest.TestCase):
    def test_goal_is_reached_before_next_grid_point(self):
        result = shortest_relocation_path(
            (0, 0), 0, (.05, .02), (-.2, .2, -.3, .3), (-.046, .16), (), grid_step=.01,
        )

        self.assertEqual(result.status, "ok")
        self.assertAlmostEqual(result.lattice_length_m, .06)
        self.assertAlmostEqual(result.length_m, .056, places=6)
        np.testing.assert_allclose(result.poses[-1, :2], [0, -.056], atol=1e-7)

    def test_unobstructed_bend_is_smoothed_and_measured_as_an_arc(self):
        poses = np.array(((0., 0., 0.), (1., 0., 0.), (1., 1., 0.)))
        shelf = (-.1, 1.1, -.1, 1.1)
        segments = _round_corners(poses, rectangle((0, 0), .01), shelf, ())

        self.assertTrue(any(len(segment) == 3 for segment in segments))
        self.assertLess(sum(map(_segment_length, segments)), 2.)
        self.assertAlmostEqual(_segment_length(poses), 1 + math.asinh(1) / math.sqrt(2))

    def test_mandatory_detour_is_shortened_with_curves(self):
        shelf = (-.28, .18, -.34, .34)
        access = (-.10, .10)
        start_x = -.18
        size = (.036, .032)
        walls = (
            np.array(((-.28, .045), (.095, .045), (.095, .072), (-.28, .072))),
            np.array(((-.28, -.072), (.135, -.072), (.135, -.045), (-.28, -.045))),
        )

        # At y = +/- .05, every straight route to either goal is still inside
        # its wall. The bound even allows the endpoint center at the shelf edge.
        min_goal_y = access[1] + min(size) / 2
        max_x_at_wall = start_x + (shelf[1] - start_x) * .05 / min_goal_y
        self.assertLess(max_x_at_wall, min(wall[:, 0].max() for wall in walls))

        result = shortest_relocation_path((start_x, 0), 0, size, shelf, access, walls)

        self.assertEqual(result.status, "ok")
        self.assertTrue(any(len(segment) == 3 for segment in result.segments))
        self.assertGreater(result.length_m, np.linalg.norm(result.poses[-1, :2] - result.poses[0, :2]))
        self.assertLess(result.length_m, result.lattice_length_m)
        self.assertGreater(result.poses[:, 0].max(), min(wall[:, 0].max() for wall in walls))

    def test_curve_does_not_cut_through_an_obstacle(self):
        control = np.array(((0., 0., 0.), (1., 0., 0.), (1., 1., 0.)))
        shelf = (-.1, 1.1, -.1, 1.1)
        obstacle = rectangle((.75, .25), .015)
        local = rectangle((0, 0), .01)

        self.assertTrue(_curve_is_clear(control, local, shelf, ()))
        self.assertFalse(_curve_is_clear(control, local, shelf, (obstacle,)))

    def test_rotation_checks_corners_between_clear_endpoints(self):
        control = np.array(((0., 0., 0.), (0., 0., math.pi / 4), (0., 0., math.pi / 2)))
        shelf = (-.1, .1, -.1, .1)
        obstacle = rectangle((.03, .03), .005)
        elongated = rectangle((0, 0), .05) * [1., .1]

        self.assertTrue(_curve_is_clear(control, elongated, shelf, ()))
        self.assertFalse(_curve_is_clear(control, elongated, shelf, (obstacle,)))
        self.assertEqual(_segment_length(control), 0.)


if __name__ == "__main__":
    unittest.main()
