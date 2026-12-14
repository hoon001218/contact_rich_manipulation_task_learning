"""CPU geometry and information-flow checks for the joint object/space GNN."""

import math
from pathlib import Path
import sys
import unittest

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from contact_manipulation_symmetric.config.ur5e.agents.model import ModelCfg
from contact_manipulation_symmetric.config.ur5e.agents.space_graph import SpaceGraphEncoder, _space_edges


def fixture():
    objects = torch.zeros(2, 10, 10)
    objects[0, :3] = torch.tensor([
        [.15, .25, .03, math.sqrt(.5), 0, 0, math.sqrt(.5), .20, .08, .12],
        [.10, -.25, .04, 1, 0, 0, 0, .08, .11, .14],
        [.08, .27, .02, 1, 0, 0, 0, .04, .07, .10],
    ])
    spaces = torch.zeros(2, 6, 9)
    spaces[0, :3] = torch.tensor([
        [0, 0, 0, 0, .20, 0, .10, 0, 0],
        [.15, .10, 0, 0, .10, 0, .05, 0, 0],
        [.15, .30, 0, 0, .10, 0, .05, 0, 0],
    ])
    roles = torch.zeros(2, 10, 2, dtype=torch.bool)
    roles[0, 0, 0] = roles[0, 1, 1] = True
    return objects, objects[..., 7] > 0, roles, spaces, spaces[..., 4] > 0


class SpaceGraphTests(unittest.TestCase):
    def test_projection_gap_overlap_and_shared_edges(self):
        objects, _, _, spaces, _ = fixture()
        cross, pair = _space_edges(objects, spaces)
        # 90 degree yaw puts the object's 0.20 m dimension along shelf width.
        torch.testing.assert_close(cross[0, 0, 0], torch.tensor([
            -.15, -.25, -.03, -.05, -.05, -.03, .25, .15, -.05, .01, .05, 0., .20, .12,
        ]))
        torch.testing.assert_close(pair[0, 0, 1, -2:], torch.tensor([1., .20]))
        torch.testing.assert_close(pair[0, 1, 0, -2:], torch.tensor([1., .20]))
        torch.testing.assert_close(pair[0, 0, 2, -2:], torch.zeros(2))  # only a corner
        objects[..., 3:7].neg_()
        torch.testing.assert_close(_space_edges(objects, spaces)[0], cross)

    def test_rotating_the_wrist_preserves_shelf_geometry(self):
        objects, _, _, spaces, _ = fixture()
        objects = objects[:1, :1].clone()
        spaces = spaces[:1, :3].clone()
        previous, pair = _space_edges(objects, spaces)
        # Rotate the entire view 90 degrees around X and translate the origin.
        rotation = torch.tensor([[1., 0, 0], [0, 0, -1], [0, 1, 0]])
        shift = torch.tensor([.3, -.2, .1])
        objects[..., :3] = objects[..., :3] @ rotation.T + shift
        objects[..., 3:7] = torch.tensor([.5, .5, -.5, .5])
        spaces = (spaces.reshape(1, 3, 3, 3) @ rotation.T).flatten(-2)
        spaces[..., :3] += shift
        current, rotated_pair = _space_edges(objects, spaces)
        torch.testing.assert_close(current[..., :6].reshape(-1, 3), previous[..., :6].reshape(-1, 3) @ rotation.T)
        torch.testing.assert_close(current[..., 6:], previous[..., 6:])
        torch.testing.assert_close(rotated_pair[..., 3:], pair[..., 3:])

    def test_joint_readout_masking_and_permutation(self):
        objects, valid, roles, spaces, space_valid = fixture()
        for readout in ("attention", "space_attention", "full"):
            cfg = ModelCfg(max_spaces=6, scene_readout=readout)
            graph = SpaceGraphEncoder(cfg)
            output = graph(objects, valid, roles, spaces, space_valid)
            self.assertEqual(output.shape, (2, cfg.scene_dim))
            torch.testing.assert_close(output[1], torch.zeros_like(output[1]))
            oi = torch.tensor([1, 3, 0, 5, 7, 2, 6, 8, 9, 4])
            si = torch.tensor([3, 1, 0, 5, 2, 4])
            padded_objects = objects.masked_fill(~valid[..., None], float('nan'))
            padded_spaces = spaces.masked_fill(~space_valid[..., None], float('inf'))
            result = graph(padded_objects[:, oi], valid[:, oi], roles[:, oi], padded_spaces[:, si], space_valid[:, si])
            torch.testing.assert_close(output, result)
            absent = torch.zeros_like(space_valid)
            torch.testing.assert_close(graph(objects, valid, roles, spaces, absent),
                                       graph(objects, valid, roles, torch.zeros_like(spaces), absent))

    def test_space_readout_preserves_context_and_only_reads_updated_valid_spaces(self):
        with self.assertRaisesRegex(ValueError, "max_spaces=6"):
            ModelCfg(scene_readout="space_attention")
        torch.manual_seed(41)
        baseline = SpaceGraphEncoder(ModelCfg(max_spaces=6, scene_readout="attention"))
        graph = SpaceGraphEncoder(ModelCfg(max_spaces=6, scene_readout="space_attention"))
        missing, unexpected = graph.load_state_dict(baseline.state_dict(), strict=False)
        self.assertFalse(unexpected)
        self.assertTrue(missing and all(k.startswith("space_attention.") for k in missing))
        objects, valid, roles, spaces, space_valid = fixture()
        # Multiple valid objects, but only one rectangle. Its value has weight 1.
        space_valid[:, 1:] = False
        states = []
        hook = graph.layers[-1].register_forward_hook(lambda module, inputs, result: states.append(result))
        out = graph(objects, valid, roles, spaces, space_valid)
        hook.remove()
        self.assertEqual(out.shape, (2, 192))
        torch.testing.assert_close(out[:, :128], baseline(objects, valid, roles, spaces, space_valid))
        torch.testing.assert_close(out[0, 128:], graph.space_attention.values(states[0][1][0, 0]))
        # Objects remain visible when the last rectangle disappears.
        empty = graph(objects, valid, roles, spaces, torch.zeros_like(space_valid))
        self.assertGreater(empty[0, :128].abs().sum().item(), 0.)
        self.assertEqual(torch.count_nonzero(empty[:, 128:]).item(), 0)

    def test_space_query_learns_from_both_roles_and_excludes_padding(self):
        torch.manual_seed(42)
        graph = SpaceGraphEncoder(ModelCfg(max_spaces=6, scene_readout="space_attention"))
        objects, valid, roles, spaces, space_valid = fixture()
        spaces.requires_grad_()
        output = graph(objects, valid, roles, spaces, space_valid)
        output[:, 128:].square().sum().backward()
        branch = graph.space_attention
        for gradient in (*branch.query.weight.grad.chunk(2, -1), branch.keys.weight.grad, branch.values.weight.grad):
            self.assertTrue(torch.isfinite(gradient).all())
            self.assertGreater(gradient.abs().sum().item(), 0.)
        self.assertGreater(spaces.grad[space_valid].abs().sum().item(), 0.)
        self.assertEqual(torch.count_nonzero(spaces.grad[~space_valid]).item(), 0)

    def test_first_layer_communicates_in_both_directions(self):
        torch.manual_seed(15)
        graph = SpaceGraphEncoder(ModelCfg(max_spaces=6, scene_readout="attention"))
        objects, valid, roles, spaces, space_valid = fixture()
        objects.requires_grad_()
        spaces.requires_grad_()
        outputs = []
        hook = graph.layers[0].register_forward_hook(lambda module, inputs, result: outputs.append(result))
        readout = graph(objects, valid, roles, spaces, space_valid)
        hook.remove()
        first_objects, first_spaces = outputs[0]
        space_to_blocker = torch.autograd.grad(first_objects[0, 1, 0], spaces, retain_graph=True)[0]
        neighbor_to_space = torch.autograd.grad(first_spaces[0, 0, 0], objects, retain_graph=True)[0]
        self.assertGreater(space_to_blocker[0, 0].abs().sum().item(), 0.)
        self.assertGreater(neighbor_to_space[0, 2].abs().sum().item(), 0.)
        readout.square().sum().backward()
        for x, mask in ((objects, valid), (spaces, space_valid)):
            self.assertTrue(torch.isfinite(x.grad).all())
            self.assertEqual(torch.count_nonzero(x.grad[~mask]).item(), 0)
        for parameter in graph.parameters():
            self.assertTrue(torch.isfinite(parameter.grad).all())


if __name__ == "__main__":
    unittest.main()
