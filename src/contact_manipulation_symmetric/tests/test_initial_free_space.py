"""Single-view free-space checks on synthetic 64×48 camera-Z images."""

from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from contact_manipulation_symmetric.initial_free_space import (
    ShelfGrid, SpaceMap, detect_free_space, partition_free_space, select_space_nodes,
)


K = np.array([[48, 0, 32], [0, 48, 24], [0, 0, 1]])
POSE = (0, 0, 0.18, 0.5, -0.5, -0.5, 0.5)  # looks along -X, image right is +Y
GRID = ShelfGrid(x_range=(-1.2, -0.8), y_range=(-0.25, 0.25), top=0)


class InitialFreeSpaceTests(unittest.TestCase):
    def setUp(self):
        self.depth = np.full((48, 64), 2.5)

    def detect(self, **kwargs):
        return detect_free_space(self.depth, K, POSE, grid=GRID, **kwargs)

    def test_first_surface_hides_everything_behind_it(self):
        self.depth[24:36, 34:39] = 0.9975
        visible = self.detect()
        self.assertTrue(visible.free[63, 69])      # in front of the panel
        self.assertTrue(visible.unknown[24, 69])   # behind it
        self.assertTrue(visible.free[24, 30])      # unobstructed at the same depth

        hidden = np.full_like(self.depth, 2.5)
        hidden[25:31, 35:38] = 1.14
        self.depth = np.minimum(self.depth, hidden)
        combined = self.detect()
        for name in ("candidate", "free", "surface", "unknown"):
            np.testing.assert_array_equal(getattr(combined, name), getattr(visible, name))

    def test_high_hit_uses_pixel_center_and_overrides_low_band(self):
        # Pixel center (35.5, 21.5) projects to X=-0.9975, Y=+0.072734375.
        self.depth[21, 35] = 0.9975
        result = self.detect(margin_px=0)
        np.testing.assert_array_equal(np.argwhere(result.surface), [[40, 64]])
        self.assertFalse(result.candidate[40, 64])
        self.assertFalse(result.unknown[40, 64])

    def test_invalid_sample_cannot_certify_a_gap(self):
        self.assertTrue(self.detect().free[40, 69])
        for value in (0, -1, np.nan, np.inf, 2.6):
            with self.subTest(value=value):
                self.depth[31, 36] = value  # one of four rays sampling the 40 mm layer
                self.assertTrue(self.detect(margin_px=0).unknown[40, 69])

    def test_outside_view_stays_unknown(self):
        grid = ShelfGrid(x_range=(-1.2, -0.8), y_range=(-0.8, 0.8), top=0)
        result = detect_free_space(self.depth[..., None], K, POSE, grid=grid)
        self.assertTrue(result.unknown[:, [0, -1]].all())
        self.assertTrue(result.free[:, 160].all())

    def test_floor_clips_rays_even_with_explicit_far_depth(self):
        # One bracketing ray reaches the work plane before the 1 mm probe.
        self.assertTrue(self.detect(heights=(0.025,), margin_px=0).free[40, 50])
        self.assertTrue(self.detect(heights=(0.001, 0.025), margin_px=0).unknown[40, 50])
        self.depth[35, 32] = 1.0  # a return below the work plane
        self.assertFalse(self.detect().surface.any())

    def test_larger_pixel_margin_only_removes_candidates(self):
        self.depth[24:36, 34:39] = 0.9975
        raw, buffered = self.detect(margin_px=0), self.detect(margin_px=1)
        np.testing.assert_array_equal(raw.free, buffered.candidate)
        self.assertFalse((buffered.free & ~raw.free).any())
        self.assertLess(buffered.free.sum(), raw.free.sum())


class PartitionTests(unittest.TestCase):
    def test_area_filter_ties_and_metric_half_axes(self):
        mask = np.zeros((80, 100), dtype=bool)
        mask[0:20, 0:10] = True
        mask[0:20, 50:60] = True
        mask[30:50, 10:21] = True
        mask[60:65, 0:5] = True
        space = SpaceMap(mask, mask, ~mask, GRID)
        # The smaller square is filtered. Equal-area strips are ranked by
        # distance to the observed center, so the right strip precedes the left.
        result = select_space_nodes(space, (-1.15, .02), .005)
        np.testing.assert_allclose(result[:3], [
            [-1., -.1725, 0., 0., .0275, 0., .05, 0., 0.],
            [-1.15, .025, 0., 0., .025, 0., .05, 0., 0.],
            [-1.15, -.225, 0., 0., .025, 0., .05, 0., 0.],
        ])
        self.assertEqual(result.shape, (6, 9))
        self.assertFalse(result[3:].any())
        np.testing.assert_array_equal(result[:2], select_space_nodes(space, (-1.15, .02), .005, capacity=2))
        # Once full, an equally large component encountered later can still win
        # by distance, even with a single available slot.
        mask[30:50, 10:21] = False
        np.testing.assert_array_equal(result[1:2], select_space_nodes(space, (-1.15, .02), .005, capacity=1))
        self.assertFalse(select_space_nodes(space, (-1.15, .02), .01).any())

    def check_partition(self, mask, priority="area"):
        source = mask.copy()
        tiles = partition_free_space(mask, priority=priority)
        coverage = np.zeros(mask.shape, dtype=int)
        for back, left, front, right in tiles:
            self.assertTrue(0 <= back < front <= mask.shape[0])
            self.assertTrue(0 <= left < right <= mask.shape[1])
            coverage[back:front, left:right] += 1
        np.testing.assert_array_equal(mask, source)
        np.testing.assert_array_equal(coverage, source.astype(int))
        width = mask.shape[1]
        reflected = partition_free_space(mask[:, ::-1], priority=priority)
        self.assertEqual(tiles, sorted((b, width - r, f, width - l) for b, l, f, r in reflected))
        return tiles

    def test_ell_keeps_both_arms_without_duplicate_corner(self):
        mask = np.ones((5, 8), dtype=bool)
        mask[:2, 4:] = False
        self.assertEqual(self.check_partition(mask), [(0, 0, 2, 4), (2, 0, 5, 8)])

    def test_hole_and_thin_bridge(self):
        mask = np.ones((11, 19), dtype=bool)
        mask[2:8, 2:5] = False
        mask[:, 8:10] = False
        mask[7, 8:10] = True
        self.check_partition(mask)

    def test_all_small_masks_including_empty_disconnected_and_ties(self):
        for bits in range(1 << 9):
            mask = ((bits >> np.arange(9)) & 1).reshape(3, 3).astype(bool)
            self.check_partition(mask)
            self.check_partition(mask, "short_side")

    def test_short_side_separates_the_square_without_overlap(self):
        mask = np.zeros((40, 24), dtype=bool)
        mask[:, :16] = True
        mask[8:32] = True
        self.assertEqual(partition_free_space(mask), [(0, 0, 40, 16), (8, 16, 32, 24)])
        self.assertEqual(self.check_partition(mask, "short_side"),
                         [(0, 0, 8, 16), (8, 0, 32, 24), (32, 0, 40, 16)])

    def test_area_filter_keeps_large_strip_after_smaller_square(self):
        mask = np.zeros((80, 100), dtype=bool)
        mask[:10, :10] = True
        mask[:2, :] = True
        mask[20::2, ::2] = True  # disconnected fragments, each below threshold
        space = SpaceMap(mask, mask, ~mask, GRID)
        # Short-side partition first removes the 100-cell square. The remaining
        # 180-cell strip qualifies even at the exact area cutoff.
        nodes = select_space_nodes(space, (-1.1, .1), 180 * GRID.pitch**2)
        np.testing.assert_allclose(nodes[0], [-1.195, .025, 0., 0., .225, 0., .005, 0., 0.])
        self.assertFalse(nodes[1:].any())

    def test_invalid_priority(self):
        with self.assertRaises(ValueError):
            partition_free_space(np.ones((1, 1), dtype=bool), priority="width")

    def test_label_image_is_not_a_boolean_free_mask(self):
        with self.assertRaises(ValueError):
            partition_free_space(np.array([[0, 1, 2, 3]], dtype=np.uint8))


if __name__ == "__main__":
    unittest.main()
