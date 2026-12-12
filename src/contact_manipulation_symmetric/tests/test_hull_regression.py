"""Check clearance geometry, including nearly coincident projected OBB corners."""

from itertools import product
import unittest
from unittest.mock import patch

import numpy as np
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation
import torch
import warp as wp

import test_mdp as fixtures


task, rewards = fixtures.task, fixtures.rewards

# Reconstructed YCB mustard bottle, seed 1273, scene 0010. A 1–2 ULP change
# in the reset quaternion yields this float32 projection. The old filter
# retained only two corners, yielding 0.0000152 mm² of apparent overlap.
MUSTARD = torch.tensor([
    [-.70464593, -.031780800, 1.051000],
    [-.70464593, -.031780800, 1.242301],
    [-.76045984, -.015114948, 1.051000],
    [-.76045984, -.015114941, 1.242301],
    [-.67717206,  .060229115, 1.051000],
    [-.67717206,  .060229123, 1.242301],
    [-.73298590,  .076894976, 1.051000],
    [-.73298590,  .076894980, 1.242301],
], dtype=torch.float32)
ACCESS = torch.tensor([-.9, -.515, .032892626, .12707172], dtype=torch.float32)


def reference(corners, access):
    """Use float64 Qhull and scalar clipping on the same rounded input."""
    xy = corners[:, :2].double().numpy()
    hull = ConvexHull(xy)
    overlap = fixtures._clip_oracle(xy[hull.vertices], access.double().numpy())
    return hull.volume, overlap


class BlockerHullTests(unittest.TestCase):
    def check_projected_areas(self, device, *, warp_cpu=False):
        rng = np.random.default_rng(1273)
        permutations = torch.tensor(np.stack([rng.permutation(8) for _ in range(32)]))
        copies = torch.cat((MUSTARD[None], MUSTARD[permutations]))
        # Clip partially even for boxes far from the origin. Include arbitrary
        # tilt, near-upright boxes and exactly coincident top/bottom points.
        angles = rng.uniform(-1, 1, (192, 3))
        angles[:64, :2] = 0.
        angles[64:128, :2] *= 1.e-7
        signs = np.array(list(product((-1., 1.), repeat=3)))
        rotation = Rotation.from_euler('xyz', angles).as_matrix()
        boxes = np.einsum('nij,kj->nki', rotation, signs * [.041, .032, .095])
        boxes += [-.73, .043, 1.15]
        corners = torch.cat((copies, torch.tensor(boxes, dtype=torch.float32)))
        expected = np.array([reference(box, ACCESS) for box in corners])
        self.assertAlmostEqual(expected[0, 1] * 1e6, 2168.35, delta=.01)
        active = torch.tensor([[True, False]]).repeat(len(corners), 1)
        inputs = corners[:, None].repeat(1, 2, 1, 1)
        regions = ACCESS.repeat(len(corners), 1)
        if warp_cpu:
            # Run the production kernel even on hosts without a CUDA device.
            wp.init()
            areas = torch.empty_like(active, dtype=torch.float32)
            overlaps = torch.empty_like(areas)
            wp.launch(task._projected_areas, dim=active.shape, device='cpu',
                      inputs=[wp.from_torch(x) for x in (inputs, active, regions, areas, overlaps)])
        else:
            areas, overlaps = task.projected_areas(inputs.to(device), active.to(device), regions.to(device))
        self.assertTrue((areas[:, 1] == 0).all() and (overlaps[:, 1] == 0).all())
        actual = torch.stack((areas[:, 0], overlaps[:, 0]), dim=-1).cpu().double().numpy()
        np.testing.assert_allclose(actual * 1.e6, expected * 1.e6, atol=.025, rtol=0.)

    def test_float32_hulls_match_qhull_even_when_corners_are_permuted(self):
        self.check_projected_areas('cpu')

    def test_warp_kernel_on_cpu_matches_qhull(self):
        self.check_projected_areas('cpu', warp_cpu=True)

    @unittest.skipUnless(torch.cuda.is_available(), 'Warp projection requires CUDA')
    def test_warp_hulls_match_qhull_even_when_corners_are_permuted(self):
        self.check_projected_areas('cuda')

    def test_disjoint_and_degenerate_projections_have_distinct_areas(self):
        # A collinear diagonal crossing both rectangle boundaries should
        # never acquire a sliver of area during polygon clipping.
        line = torch.tensor([[i, i, 0.] for i in range(8)], dtype=torch.float32)
        boxes = torch.stack((line, line * 0., MUSTARD))[:, None]
        regions = torch.tensor([[.3, 1.9, .5, 2.], [.3, 1.9, .5, 2.], [.1, .2, .1, .2]])
        areas, overlaps = task.projected_areas(boxes, torch.ones((3, 1), dtype=torch.bool), regions)
        self.assertTrue((overlaps == 0).all())
        self.assertTrue((areas[:2] == 0).all())
        self.assertGreater(areas[2].item(), 0.)

    def test_partial_reset_and_upright_step_do_not_invent_clearance(self):
        state, batch, reset = fixtures.fixture(2, dtype=torch.float32)
        previous = state.initial_blocker_overlap[0].clone()
        batch.corners[1, 1] = MUSTARD
        batch.corners[1, 1, :, 2] -= 1.051
        batch.center[1, 1] = batch.corners[1, 1].mean(0)
        reset['access_region'] = reset['access_region'].clone()
        reset['access_region'][1] = ACCESS
        state.reset(torch.tensor([1]), batch, **reset, step=0)
        self.assertEqual(state.initial_blocker_overlap[0].item(), previous.item())
        self.assertAlmostEqual(state.initial_blocker_overlap[1].item() * 1.e6, 2168.35, delta=.01)
        # A tiny pose change can round each vertical pair to exactly equal XY.
        upright = fixtures.clone_batch(batch)
        upright.corners[1, 1, 1::2, :2] = batch.corners[1, 1, ::2, :2]
        for step, sample in enumerate((upright, batch), start=1):
            state.advance(sample, step)
            self.assertFalse(state.raw_goal[1])
            self.assertAlmostEqual(state.clearance_quality[1].item(), 0., delta=1.e-5)

    def test_thin_overlap_on_either_side_of_success_threshold(self):
        state, batch, _ = fixtures.fixture(3, dtype=torch.float32)
        # A 100 mm edge clips to strips of 0, 0.099 and 0.101 mm.
        widths = torch.tensor([0., .099, .101]) / 1000.
        x = state.access_region[:, 1] + .05 - widths
        batch.corners[:, 1, :, 0] += (x - batch.center[:, 1, 0])[:, None]
        batch.center[:, 1, 0] = x
        state.advance(batch, 1)
        torch.testing.assert_close(state.blocker_overlap * 1.e6, torch.tensor([0., 9.9, 10.1]), atol=.005, rtol=0.)
        self.assertEqual(state.raw_goal.tolist(), [True, True, False])
        self.assertEqual(state.success.tolist(), [True, True, False])

    def test_collapsed_footprint_cannot_pay_or_count_as_success(self):
        state, batch, _ = fixtures.fixture(2, dtype=torch.float32)
        moved = fixtures.clone_batch(batch)
        moved.center[:, 1, 0] += .2
        moved.corners[:, 1, :, 0] += .2
        bad = fixtures.clone_batch(moved)
        bad.corners[0, 1, :, :2] = bad.center[0, 1, :2]
        with patch.object(task, 'get_task_state', return_value=state), \
             patch.object(rewards, '_current_blocker_contact_count', return_value=torch.ones(2)):
            state.advance(bad, 1)
            self.assertEqual(state.raw_goal.tolist(), [False, True])
            self.assertEqual(state.success.tolist(), [False, True])
            torch.testing.assert_close(rewards.clearance_contact_improvement(None), torch.tensor([0., 1.]))
            # No payment on the first valid sample after the invalid frame.
            state.advance(moved, 2)
            torch.testing.assert_close(rewards.clearance_contact_improvement(None), torch.zeros(2))

    def test_invalid_initial_footprint_recovers_only_after_valid_reset(self):
        state, batch, reset = fixtures.fixture(2, dtype=torch.float32)
        invalid = fixtures.clone_batch(batch)
        invalid.corners[0, 1, :, :2] = invalid.center[0, 1, :2]
        state.reset(torch.tensor([0]), invalid, **reset, step=0)
        clear = fixtures.clone_batch(batch)
        clear.center[:, 1, 0] += .2
        clear.corners[:, 1, :, 0] += .2
        with patch.object(task, 'get_task_state', return_value=state), \
             patch.object(rewards, '_current_blocker_contact_count', return_value=torch.ones(2)):
            state.advance(clear, 1)
            self.assertEqual(state.success.tolist(), [False, True])
            torch.testing.assert_close(rewards.clearance_contact_improvement(None), torch.tensor([0., 1.]))
            state.reset(torch.tensor([0]), batch, **reset, step=1)
            state.advance(clear, 2)
            self.assertEqual(state.success.tolist(), [True, True])
            torch.testing.assert_close(rewards.clearance_contact_improvement(None), torch.tensor([1., 0.]))


if __name__ == '__main__':
    unittest.main()
