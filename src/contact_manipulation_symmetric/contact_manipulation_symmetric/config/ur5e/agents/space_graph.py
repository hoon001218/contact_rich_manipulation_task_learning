"""One graph of visible OBBs and free floor rectangles in a shared base or EEF frame."""

from __future__ import annotations

import math

import torch
from torch import Tensor, nn
import torch.nn.functional as F

from .model import ModelCfg, _masked_softmax, _object_messages, _scene_readout


_CROSS_DIM = 14
_SPACE_DIM = 9


def _box_half_axes(objects: Tensor) -> Tensor:
    """Three scene-frame vectors from the OBB center to its positive faces."""
    w, x, y, z = F.normalize(objects[..., 3:7], dim=-1, eps=1e-8).unbind(-1)
    # Rows are columns of the quaternion rotation matrix. Camera OBB sizes
    # contain full lengths, whereas the free rectangles store half vectors.
    axes = torch.stack((
        1 - 2 * (y*y + z*z), 2 * (x*y + w*z), 2 * (x*z - w*y),
        2 * (x*y - w*z), 1 - 2 * (x*x + z*z), 2 * (y*z + w*x),
        2 * (x*z + w*y), 2 * (y*z - w*x), 1 - 2 * (x*x + y*y),
    ), -1).unflatten(-1, (3, 3))
    return axes * (0.5 * objects[..., 7:10, None])


def _space_edges(objects: Tensor, spaces: Tensor) -> tuple[Tensor, Tensor]:
    """Return [B,O,S,14] and [B,S,S,9] geometry, shared by every graph layer.

    Distances use metres. Each rectangle has width and depth axes aligned
    with the shelf, so their orientation stays meaningful as the wrist turns.
    """
    half_vectors = spaces[..., 3:9].unflatten(-1, (2, 3))
    half = half_vectors.norm(dim=-1)
    axes = half_vectors / half.clamp_min(1e-8)[..., None]
    centers = spaces[..., :3]
    # OBB support radius on each of the two rectangle axes. Include all
    # three OBB axes to handle rotations out of the wrist's XY plane.
    batch, count = objects.shape[:2]
    support = _box_half_axes(objects).flatten(1, 2) @ axes.flatten(1, 2).transpose(1, 2)
    radius = support.reshape(batch, count, 3, spaces.shape[1], 2).abs().sum(2)

    delta = centers[:, None] - objects[:, :, None, :3]
    offset = -(delta[..., None, :] * axes[:, None]).sum(-1)
    span = half[:, None]
    nearest = delta + (offset.clamp(-span, span)[..., None] * axes[:, None]).sum(-2)
    gap = offset.abs() - span - radius
    overlap = (torch.minimum(span, offset + radius) - torch.maximum(-span, offset - radius)).clamp_min(0)
    # Both directions use the same object-relative convention. Negative gap
    # indicates overlap on that axis. A negative margin indicates poor fit.
    cross = torch.cat((delta, nearest, offset, gap, overlap, 2 * (span - radius)), -1)

    relative = centers[:, None] - centers[:, :, None]
    local = (relative[..., None, :] * axes[:, :, None]).sum(-1)
    own, other = half[:, :, None], half[:, None]
    # Record shared boundary on each axis, excluding corner contact. Keep
    # non-adjacent pairs too. An internal partition edge is not a wall.
    interval = torch.minimum(own, local + other) - torch.maximum(-own, local - other)
    touches = interval.abs() < 1e-4  # 0.1 mm tolerance on a 5 mm grid
    shared = torch.where(touches.flip(-1) & (interval > 1e-4), interval, 0.)
    adjacent = (shared > 0).any(-1, keepdim=True).to(relative.dtype)
    pair = torch.cat((relative, local, 2 * (other - own), adjacent, shared.sum(-1, keepdim=True)), -1)
    return cross, pair


class _Relation(nn.Module):
    """Aggregate sender features and the associated geometry for one relation."""

    def __init__(self, width: int, edge_dim: int):
        super().__init__()
        self.query = nn.Linear(width, width, bias=False)
        self.score = nn.Linear(edge_dim, 1, bias=False)
        self.scale = 1 / math.sqrt(width)

    def forward(self, receiver: Tensor, sender: Tensor, edge: Tensor, mask: Tensor) -> Tensor:
        scores = (self.query(receiver) @ sender.transpose(-1, -2)) * self.scale
        weights = _masked_softmax(scores + self.score(edge).squeeze(-1), mask)
        # The update MLP projects the pooled geometry directly, even when
        # there is only one sender and its attention weight must equal one.
        geometry = (weights[..., None] * edge).sum(-2)
        return torch.cat((weights @ sender, geometry), -1)


def _mlp(in_features: int, width: int) -> nn.Sequential:
    return nn.Sequential(nn.Linear(in_features, width), nn.ReLU(), nn.Linear(width, width), nn.LayerNorm(width))


class _GraphLayer(nn.Module):
    """Synchronous object and space updates from the same incoming node states."""

    def __init__(self, width: int):
        super().__init__()
        self.object_message = nn.Sequential(nn.Linear(2 * width + 6, width), nn.ReLU(), nn.Linear(width, width))
        self.space_to_object = _Relation(width, _CROSS_DIM)
        self.object_to_space = _Relation(width, _CROSS_DIM)
        self.space_to_space = _Relation(width, _SPACE_DIM)
        self.update_object = _mlp(3 * width + _CROSS_DIM, width)
        self.update_space = _mlp(3 * width + _CROSS_DIM + _SPACE_DIM, width)

    def forward(self, objects, spaces, spatial, cross, pair, oo, degree, os, ss):
        neighbors = _object_messages(self.object_message, objects, spatial, oo, degree)
        regions = self.space_to_object(objects, spaces, cross, os)
        obstacles = self.object_to_space(spaces, objects, cross.transpose(1, 2), os.transpose(1, 2))
        nearby = self.space_to_space(spaces, spaces, pair, ss)
        return (objects + self.update_object(torch.cat((objects, neighbors, regions), -1)),
                spaces + self.update_space(torch.cat((spaces, obstacles, nearby), -1)))


class _SpaceAttention(nn.Module):
    """Read the updated rectangles without competing with objects for attention."""

    def __init__(self, width: int):
        super().__init__()
        self.query = nn.Linear(2 * width, width)
        self.keys = nn.Linear(width, width, bias=False)
        self.values = nn.Linear(width, width, bias=False)
        self.scale = 1 / math.sqrt(width)

    def forward(self, condition: Tensor, spaces: Tensor, valid: Tensor) -> Tensor:
        query = self.query(condition).unsqueeze(-2)
        scores = (query @ self.keys(spaces).transpose(-2, -1)) * self.scale
        weights = _masked_softmax(scores, valid.unsqueeze(-2))
        # No output bias, so a scene without visible space contributes exactly zero.
        return (weights @ self.values(spaces)).squeeze(-2)


class SpaceGraphEncoder(nn.Module):
    """Joint message passing followed by the configured scene readout."""

    def __init__(self, cfg: ModelCfg):
        super().__init__()
        self.width = width = cfg.node_dim
        self.scene_readout = cfg.scene_readout
        self.node_encoder = _mlp(cfg.node_features, width)
        self.space_encoder = _mlp(9, width)
        self.layers = nn.ModuleList(_GraphLayer(width) for _ in range(cfg.graph_layers))
        self.role_queries = nn.Linear(2 * width, 2 * width)
        self.keys = nn.Linear(width, width, bias=False)
        self.values = nn.Linear(width, width, bias=False)
        if cfg.scene_readout == "space_attention":
            self.space_attention = _SpaceAttention(width)
        self.register_buffer("object_edges", ~torch.eye(cfg.max_objects, dtype=torch.bool), persistent=False)
        self.register_buffer("space_edges", ~torch.eye(cfg.max_spaces, dtype=torch.bool), persistent=False)

    def forward(self, geometry: Tensor, valid: Tensor, roles: Tensor, spaces: Tensor, space_valid: Tensor) -> Tensor:
        geometry = torch.where(valid[..., None], geometry, 0.)
        spaces = torch.where(space_valid[..., None], spaces, 0.)
        spatial = torch.cat((geometry[..., :3], geometry[..., 7:10]), -1)
        cross, pair = _space_edges(geometry, spaces)
        oo = valid[:, :, None] & valid[:, None, :] & self.object_edges
        degree = oo.sum(-1, keepdim=True)
        os = valid[:, :, None] & space_valid[:, None, :]
        ss = space_valid[:, :, None] & space_valid[:, None, :] & self.space_edges

        obj = self.node_encoder(geometry) * valid[..., None]
        reg = self.space_encoder(spaces) * space_valid[..., None]
        for layer in self.layers:
            obj, reg = layer(obj, reg, spatial, cross, pair, oo, degree, os, ss)
            obj = obj * valid[..., None]
            reg = reg * space_valid[..., None]
        hidden = torch.cat((obj, reg), 1)
        all_valid = torch.cat((valid, space_valid), 1)
        roles = F.pad(roles & valid[..., None], (0, 0, 0, spaces.shape[1]))
        return _scene_readout(self, hidden, all_valid, roles, spaces=reg, space_valid=space_valid)
