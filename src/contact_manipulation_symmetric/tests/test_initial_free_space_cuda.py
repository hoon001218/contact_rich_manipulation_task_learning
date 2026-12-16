"""Regression tests for shelf masks, disjoint cuts and stable node selection."""
from pathlib import Path
import sys
import unittest

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from contact_manipulation_symmetric.initial_free_space import (
    ShelfGrid, SpaceMap, detect_free_space, select_space_nodes, space_nodes_from_views,
)
from contact_manipulation_symmetric.initial_free_space_cuda import (
    free_mask_cuda, select_nodes_cuda, space_nodes_cuda, supported,
)


class ShelfGridLimits(unittest.TestCase):
    def test_shared_memory_limits(self):
        self.assertTrue(supported(ShelfGrid(x_range=(-.89, -.51)), 6))
        self.assertFalse(supported(ShelfGrid(), 17))
        self.assertFalse(supported(ShelfGrid(x_range=(-.90, -.20)), 6))
        self.assertFalse(supported(ShelfGrid(y_range=(-.90, .90)), 6))


@unittest.skipUnless(torch.cuda.is_available(), "Requires CUDA")
class CudaSpaceTests(unittest.TestCase):
    def check_masks(self, masks, fit, grid, capacity):
        fitted = np.broadcast_to(np.asarray(fit, dtype=np.float32), (len(masks), 4))
        expected = np.stack([
            select_space_nodes(SpaceMap(mask, mask, ~mask, grid), row[:2],
                               float(row[2]) * float(row[3]), capacity=capacity)
            for mask, row in zip(masks, fitted)
        ])
        # Padded tensors check that the native kernel respects non-contiguous inputs.
        cuda_masks = torch.as_tensor(np.repeat(masks, 2, axis=-1), device="cuda")[..., ::2]
        cuda_fit = torch.as_tensor(np.repeat(fitted, 2, axis=-1), device="cuda")[..., ::2]
        actual = select_nodes_cuda(cuda_masks, cuda_fit, grid, capacity)
        np.testing.assert_array_equal(actual.cpu().numpy(), expected)

    def test_all_three_by_three_masks(self):
        masks = (np.arange(512)[:, None] & (1 << np.arange(9))) != 0
        grid = ShelfGrid((0., .015), (0., .015))
        for capacity in (1, 6):
            self.check_masks(masks.reshape(-1, 3, 3), [.0075, .0075, .004, .004], grid, capacity)

    def test_strip_after_square_and_equal_area_tie(self):
        grid = ShelfGrid((-1.2, -.8), (-.25, .25), 0.)
        masks = np.zeros((4, 80, 100), bool)
        # The first short-side winner is below the area cutoff. The next strip qualifies.
        masks[0, :10, :10] = masks[0, :2, :] = True
        masks[1, :20, :10] = masks[1, :20, 50:60] = True
        masks[2] = True
        for capacity in (1, 6, 16):
            self.check_masks(masks, [-1.15, .02, .05, .085], grid, capacity)

    def test_holes_bridges_and_disconnected_components(self):
        rng = np.random.default_rng(42)
        masks = np.zeros((80, 30, 40), bool)
        for mask in masks:
            for x, y, h, w in rng.integers([0, 0, 1, 1], [30, 40, 20, 20], (16, 4)):
                mask[x:x+h, y:y+w] ^= True
        grid = ShelfGrid((0., .15), (0., .20))
        for capacity in (1, 6):
            self.check_masks(masks, [.08, .07, .015, .017], grid, capacity)

    def test_surface_occlusion_invalid_depth_and_missing_blocker(self):
        grid = ShelfGrid(x_range=(-.89, -.51))
        images = np.full((10, 48, 64), 2.5, np.float32)
        images[1:, 24:36, 34:39] = .9975
        images[2:, 21, 35] = .9975
        images[3:8, 31, 36] = [0, -1, np.nan, np.inf, 2.6]
        k = np.array([[48, 0, 32], [0, 48, 24], [0, 0, 1]])
        poses = np.tile(np.array([.25, 0., 1.23, .5, -.5, -.5, .5], np.float32), (len(images), 1))
        poses[:, 1] = np.linspace(-.22, .22, len(images))
        fits = np.tile([-.74, 0., .056, .055], (len(images), 1))
        fits[-2:, 2] = [0., np.nan]
        packed = np.column_stack((fits, poses, np.tile(k.ravel(), (len(images), 1)),
                                  images.reshape(len(images), -1))).astype(np.float32)
        bounds = [((*grid.x_range, *grid.y_range), grid.top)] * len(images)
        expected = space_nodes_from_views(packed, bounds, 6, (48, 64))
        free = np.stack([detect_free_space(img, k, pose, grid=grid).free for img, pose in zip(images, poses)])
        with torch.cuda.stream(torch.cuda.Stream()):
            rows = torch.from_numpy(packed).cuda()
            np.testing.assert_array_equal(free_mask_cuda(rows, grid, (48, 64)).cpu().numpy(), free)
            np.testing.assert_array_equal(space_nodes_cuda(rows, grid, 6, (48, 64)).cpu().numpy(), expected)


if __name__ == "__main__":
    unittest.main()
