"""Initial snapshot integration checks using synthetic first hits on CPU."""

import math
from types import SimpleNamespace
import unittest
from unittest.mock import Mock

import torch

import test_mdp as fixtures


class SpaceObservationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        fixtures.GeometricVisionTests.setUpClass()
        cls.addClassCleanup(fixtures.GeometricVisionTests.tearDownClass)
        cls.module = fixtures.GeometricVisionTests.module

    def setUp(self):
        sensor = self.module.InitialVisionSensor.__new__(self.module.InitialVisionSensor)
        sensor.cfg = self.module.InitialVisionCfg()
        sensor.object_count = 3
        sensor.capacity = 32

        class Scene(dict):
            env_origins = torch.tensor([[0., 0., 0.], [2.5, -2.5, 0.]])

        scene = Scene(robot=SimpleNamespace(data=None))
        sensor.env = SimpleNamespace(scene=scene, device="cpu",
                                     cfg=SimpleNamespace(mdp=SimpleNamespace(max_objects=10), max_spaces=6))
        self.requests = [dict(env_id=i, active_ids=(0, 1, 2), target_id=0, blocker_id=1,
                              workspace_bounds=(-.9, -.5, -.455, .455), shelf_top=1.05) for i in range(2)]
        self.cameras = torch.tensor([[.25, 0., 1.23, .5, -.5, -.5, .5]] * 2)
        self.cameras[:, :3] += scene.env_origins
        self.roots = torch.tensor([[0., 0., 0., 1., 0., 0., 0.],
                                   [.125, -.25, .875, math.sqrt(.5), 0., 0., math.sqrt(.5)]])
        self.roots[:, :3] += scene.env_origins
        self.poses = torch.zeros(2, 3, 7)
        self.poses[..., 3] = 1.
        depth = torch.full((2, 48, 64), 2.5)
        self.labels = torch.full((2, 48, 64), -1, dtype=torch.int32)
        # Sloped visible top gives a nondegenerate XY area and leaves padding.
        depth[:, 23:30, 30:35] = torch.linspace(.99, .9, 7)[:, None]
        self.labels[:, 23:30, 30:35] = 1
        sensor._trace = Mock(return_value=(depth.flatten(1), self.labels.flatten(1)))
        self.sensor = sensor

    def capture(self):
        return self.sensor.observe_at_viewpoint(
            self.requests, self.cameras, object_poses=self.poses, root_poses=self.roots)

    def test_space_backend_selection_and_explicit_errors(self):
        with self.assertRaisesRegex(ValueError, "space_backend"):
            self.module.InitialVisionCfg(space_backend="other")
        result = self.capture()
        self.sensor.cfg.space_backend = "cpu"
        for a, b in zip(result, self.capture()):
            torch.testing.assert_close(a.spaces_b, b.spaces_b, rtol=0, atol=0)
        self.sensor.cfg.space_backend = "cuda"
        with self.assertRaisesRegex(ValueError, "CUDA spaces"):
            self.capture()

    def test_same_rays_without_debug_images_and_translated_rotated_robot(self):
        a, b = self.capture()
        self.sensor._trace.assert_called_once()
        self.assertIsNone(a.depth)
        self.assertEqual(a.spaces_b.shape, (6, 9))
        valid = a.spaces_b[:, 4] > 0
        self.assertTrue(valid.any())
        self.assertFalse(valid.all())
        self.assertFalse(b.spaces_b[~valid].any())
        center, width, depth = a.spaces_b[valid].chunk(3, dim=-1)
        torch.testing.assert_close(center[:, 2], torch.full_like(center[:, 2], 1.05))
        expected = torch.stack((center - torch.tensor([.125, -.25, .875]), width, depth), dim=1)
        # Inverse of a +90 degree robot yaw.
        rotated = torch.stack((expected[..., 1], -expected[..., 0], expected[..., 2]), dim=-1)
        torch.testing.assert_close(b.spaces_b[valid], rotated.flatten(1))

    def test_missing_blocker_does_not_fall_back_to_true_extent(self):
        self.labels[0] = -1
        a, b = self.capture()
        self.assertFalse(a.spaces_b.any())
        self.assertTrue(b.spaces_b.any())
        self.sensor.env.cfg.max_spaces = 0
        self.assertTrue(all(s.spaces_b is None for s in self.capture()))

    def test_chunking_keeps_depth_camera_roles_and_initial_spaces_together(self):
        # Separate scenes can have different occlusions and valid node counts.
        self.labels[0] = -1
        depth, labels = self.sensor._trace.return_value
        depth[0, :] = 2.5
        self.requests[1]['active_ids'] = (1, 0)
        expected = self.capture()
        self.sensor.capacity = 1
        self.sensor._trace = Mock(side_effect=[(d, m) for d, m in zip(depth.split(1), labels.split(1))])
        actual = self.sensor.observe_at_viewpoint(
            self.requests, self.cameras, object_poses=self.poses, root_poses=self.roots, retain_images=True)
        self.assertEqual(self.sensor._trace.call_count, 2)
        self.assertEqual(len(actual), 2)
        for row, (before, after) in enumerate(zip(expected, actual)):
            for key in ('geometry_b', 'geometry_valid', 'observed_ids', 'spaces_b', 'camera_pose_w', 'intrinsics'):
                torch.testing.assert_close(getattr(before, key), getattr(after, key), rtol=0, atol=0)
            torch.testing.assert_close(after.depth.flatten(), depth[row])
            torch.testing.assert_close(after.role_masks[:, :, 1], self.labels[row] == 1)


if __name__ == "__main__":
    unittest.main()
