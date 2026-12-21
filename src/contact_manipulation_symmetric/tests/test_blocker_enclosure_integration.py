"""CPU integration checks for the independent geometric Blocker enclosure reward."""

import ast
from itertools import product
from pathlib import Path
from types import SimpleNamespace
import unittest

import torch

from test_mdp import native_reward_compute
from contact_manipulation_symmetric import mdp


def enclosure_scene():
    """Two clones, both with a partially enclosed box and no contact sensors."""
    origins = torch.tensor([[2., -4., 1.], [-6., 8., 2.]])
    hand = torch.zeros(17, 3)
    corners = torch.tensor(list(product((-1., 1.), repeat=3))) * torch.tensor([1/16, 1/32, 1/64])
    hand[:4] = corners[:4]
    # Only the fingertips span the side enclosing the Blocker. Its center
    # lies beyond those tips. None of the 17 pad points lie inside the box.
    hand[[7, 10, 13, 16]] = corners[4:]
    order = torch.arange(16, -1, -1)
    offsets = torch.tensor([1/128, 0., 0.]).expand(17, 3)
    links = origins[:, None] + (hand - offsets)[order]
    rotations = torch.tensor([1., 0., 0., 0.]).repeat(2, 17, 1)
    robot = SimpleNamespace(data=SimpleNamespace(body_link_pos_w=links, body_link_quat_w=rotations))

    # The native pose includes the asset's upright rotation (X, +90 deg).
    # Removing it leaves a Z quarter-turn which maps the local +X offset to +Y.
    q = 2 ** -.5
    lower = torch.tensor([3/64, -1/16, -1/128]).repeat(3, 1)
    upper = torch.tensor([5/64, 1/16, 1/128]).repeat(3, 1)
    ids = torch.tensor([2, 0])
    scene_data = SimpleNamespace(blocker_id=ids, lower=lower, upper=upper,
                                 upright=torch.tensor([q, q, 0., 0.]).repeat(3, 1))
    poses = torch.zeros(2, 3, 7)
    poses[..., 3] = 1.
    poses[torch.arange(2), ids, :3] = origins + torch.tensor([3/32, -1/16, 0.])
    poses[torch.arange(2), ids, 3:] = .5
    collection = SimpleNamespace(data=SimpleNamespace(object_link_pose_w=poses))
    return SimpleNamespace(scene={"robot": robot, "object_collection": collection},
                           device="cpu", num_envs=2, step_dt=.02, task_scene_data=scene_data,
                           _tactile_reward_geometry=(robot, order, offsets))


class BlockerEnclosureIntegrationTests(unittest.TestCase):
    def test_actual_collection_ids_upright_offset_and_live_world_poses(self):
        env = enclosure_scene()
        # Intersection spans 1/4, 1/2, 1/2 of the hand hull along X, Y, Z.
        expected = torch.full((2,), 1/16)
        torch.testing.assert_close(mdp.blocker_enclosure(env), expected, atol=1e-5, rtol=1e-5)
        poses = env.scene["object_collection"].data.object_link_pose_w
        poses[0, 2, 0] += .25
        env.scene["robot"].data.body_link_pos_w[1, :, 0] += 1/32
        torch.testing.assert_close(mdp.blocker_enclosure(env), torch.tensor([0., 1/8]),
                                   atol=1e-5, rtol=1e-5)

    def test_invalid_native_geometry_only_zeros_affected_environment(self):
        for invalid in ("obb", "pad_rotation"):
            with self.subTest(invalid=invalid):
                env = enclosure_scene()
                if invalid == "obb":
                    env.scene["object_collection"].data.object_link_pose_w[0, 2, 0] = torch.nan
                else:
                    env.scene["robot"].data.body_link_quat_w[0, 0] = 0.
                torch.testing.assert_close(mdp.blocker_enclosure(env), torch.tensor([0., 1/16]),
                                           atol=1e-5, rtol=1e-5)

    def test_independent_config_and_native_weight_dt_and_zero_weight_skip(self):
        path = Path(mdp.__file__).parents[1] / "shelf_manipulation_env_cfg.py"
        config = next(node for node in ast.parse(path.read_text()).body
                      if isinstance(node, ast.ClassDef) and node.name == "RewardsCfg")
        name = "blocker_enclosure"
        value = next(node.value for node in config.body
                     if isinstance(node, ast.Assign) and node.targets[0].id == name)
        fields = {kw.arg: kw.value for kw in value.keywords}
        self.assertEqual(ast.unparse(fields["func"]), "mdp.blocker_enclosure")
        self.assertGreaterEqual(ast.literal_eval(fields["weight"]), 0.)
        env = enclosure_scene()
        term = SimpleNamespace(func=mdp.blocker_enclosure, weight=2., params={})
        manager = SimpleNamespace(_env=env, _term_names=[name], _term_cfgs=[term],
                                  _reward_buf=torch.zeros(2), _step_reward=torch.zeros(2, 1),
                                  _episode_sums={name: torch.zeros(2)})
        compute = native_reward_compute()
        expected = torch.full((2,), 2/16 * env.step_dt)
        torch.testing.assert_close(compute(manager, env.step_dt), expected, atol=1e-6, rtol=1e-5)
        term.weight = 0.
        manager._env = None  # Any attempt to read scene geometry would now fail.
        torch.testing.assert_close(compute(manager, env.step_dt), torch.zeros(2))
        torch.testing.assert_close(manager._step_reward[:, 0], torch.zeros(2))
        torch.testing.assert_close(manager._episode_sums[name], expected, atol=1e-6, rtol=1e-5)


if __name__ == "__main__":
    unittest.main()
