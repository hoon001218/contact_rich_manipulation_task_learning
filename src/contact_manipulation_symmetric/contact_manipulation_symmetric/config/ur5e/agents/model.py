"""Independent scene graph or flat MLP models with optional robot history.

This module deliberately has no Isaac Sim imports. Both models receive the same
cached camera geometry, without privileged current ground-truth object inputs.
Both reserve target/blocker slots 0/1 and receive the same robot measurements
and last applied action. Numbered setups also use the previous sample. Each forward
derives masks from its own current observation before passing observation and
masks separately to the model; scene embeddings are not cached between calls.
Masks control padding, sensor filtering, and role selection; they are not learned features.
Actor and critic have independent weights. The flat MLP omits graph and attention.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from copy import deepcopy
from dataclasses import asdict, dataclass

import torch
from torch import Tensor, nn
import torch.nn.functional as F
from rsl_rl.models import MLPModel
import triton
import triton.language as tl

from ....sensor_masks import mask_sensor_history


ACTION_CONTRACT = "isaaclab_ur5e_sensor_osc_wrench_compensated_ft_v5"
CRITIC_OBSERVATION_CONTRACT = "actor_observation_v1"


@triton.jit
def _edge_mean_forward(receiver, sender, edges, degree, output,
                       M: tl.constexpr, D: tl.constexpr, K: tl.constexpr, C: tl.constexpr):
    node = tl.program_id(0)
    batch, i = node // M, node % M
    j, d = tl.arange(0, K), tl.arange(0, C)
    r = tl.load(receiver + node * D + d, d < D, other=0)
    s = tl.load(sender + (batch * M + j[:, None]) * D + d[None, :],
                (j[:, None] < M) & (d[None, :] < D), other=0)
    valid = tl.load(edges + node * M + j, j < M, other=0)
    count = tl.maximum(tl.load(degree + node), 1)
    value = tl.sum(tl.where(valid[:, None], tl.maximum(r[None, :] + s, 0.), 0.), axis=0) / count
    tl.store(output + node * D + d, value, d < D)


@triton.jit
def _edge_mean_backward(receiver, sender, edges, degree, gradient, grad_r, grad_s,
                        M: tl.constexpr, D: tl.constexpr, K: tl.constexpr, C: tl.constexpr):
    node = tl.program_id(0)
    batch, i = node // M, node % M
    j, d = tl.arange(0, K), tl.arange(0, C)
    mask = (j[:, None] < M) & (d[None, :] < D)
    address = (batch * M + j[:, None]) * D + d[None, :]
    r = tl.load(receiver + node * D + d, d < D, other=0)
    s = tl.load(sender + address, mask, other=0)
    valid = tl.load(edges + node * M + j, j < M, other=0)
    own_g = tl.load(gradient + node * D + d, d < D, other=0)
    own_count = tl.maximum(tl.load(degree + node), 1)
    dr = tl.sum(((r[None, :] + s > 0.) & valid[:, None]).to(tl.float32), axis=0) * own_g / own_count
    r = tl.load(receiver + address, mask, other=0)
    s = tl.load(sender + node * D + d, d < D, other=0)
    valid = tl.load(edges + (batch * M + j) * M + i, j < M, other=0)
    g = tl.load(gradient + address, mask, other=0)
    count = tl.maximum(tl.load(degree + batch * M + j, j < M, other=1), 1)
    ds = tl.sum(tl.where((r + s[None, :] > 0.) & valid[:, None], g / count[:, None], 0.), axis=0)
    tl.store(grad_r + node * D + d, dr, d < D)
    tl.store(grad_s + node * D + d, ds, d < D)


class _EdgeMean(torch.autograd.Function):
    """Fuse edge ReLU/masking/reduction; recompute signs in backward, never save pairs."""

    @staticmethod
    def forward(ctx, receiver, sender, edges, degree):
        receiver, sender, edges, degree = (t.contiguous() for t in (receiver, sender, edges, degree))
        b, m, d = receiver.shape
        output = torch.empty_like(receiver)
        _edge_mean_forward[(b * m,)](receiver, sender, edges, degree, output,
                                     m, d, triton.next_power_of_2(m), triton.next_power_of_2(d))
        ctx.save_for_backward(receiver, sender, edges, degree)
        return output

    @staticmethod
    def backward(ctx, gradient):
        receiver, sender, edges, degree = ctx.saved_tensors
        b, m, d = receiver.shape
        grad_r, grad_s = torch.empty_like(receiver), torch.empty_like(sender)
        _edge_mean_backward[(b * m,)](receiver, sender, edges, degree, gradient.contiguous(), grad_r, grad_s,
                                      m, d, triton.next_power_of_2(m), triton.next_power_of_2(d))
        return grad_r, grad_s, None, None


def _edge_mean(receiver, sender, edges, degree):
    if receiver.is_cuda and receiver.dtype == torch.float32:
        return _EdgeMean.apply(receiver, sender, edges, degree)
    return (F.relu(receiver[:, :, None, :] + sender[:, None, :, :]) * edges[..., None]).sum(-2) / degree.clamp_min(1)

@dataclass
class ModelCfg:
    # Serialized checkpoint contract: target slot 0, blocker slot 1, no role-ID channels.
    observation_layout: str = "fixed_roles_v1"
    activation: str = "relu"  # Checkpoint metadata includes parameter-free activations.
    max_objects: int = 10  # Policy capacity stays fixed when physical scene count changes.
    # Current and previous samples each include their last applied command.
    history_steps: int = 2
    action_dim: int = 12  # Sensor-frame arm wrench(6), hand joint position(6).
    node_features: int = 10
    # Legacy checkpoints default to robot/sensors (54) + action (12).
    # The current preset appends five base-frame fingertip poses (5 x 7).
    step_features: int = 66
    node_dim: int = 64
    graph_layers: int = 2
    latent_dim: int = 128
    # Legacy checkpoints omitted this field and used the full 320D readout.
    # The training runner explicitly selects attention-only for the new trial.
    scene_readout: str = "full"
    # Absent in object-only checkpoints. The A preset supplies six 9D spaces.
    max_spaces: int = 0
    # Checkpoints written before the frame experiment always used EEF inputs.
    # Both frames have the same tensor shape, so persist the choice explicitly.
    scene_frame: str = "eef"
    # Legacy checkpoints predate the numbered experiment presets.
    setup: int | None = None

    def __post_init__(self):
        if self.setup is not None and (type(self.setup) is not int or self.setup not in range(1, 7)):
            raise ValueError("setup must be an integer from 1 to 6 or None.")
        if self.scene_frame not in ("base", "eef"):
            raise ValueError("scene_frame must be 'base' or 'eef'.")
        if self.activation != "relu":
            raise ValueError("This baseline uses relu activation.")
        if self.scene_readout not in ("full", "attention", "space_attention", "flat_mlp"):
            raise ValueError("scene_readout must be 'full', 'attention', 'space_attention' or 'flat_mlp'.")
        dimensions = (
            self.max_objects, self.history_steps, self.action_dim, self.node_features,
            self.step_features, self.node_dim, self.graph_layers, self.latent_dim,
        )
        if any(type(value) is not int or value <= 0 for value in dimensions):
            raise ValueError("All model dimensions must be positive integers.")
        if self.history_steps not in (1, 2) or self.action_dim != 12:
            raise ValueError("The MDP contract requires one or two robot samples and 12 action channels.")
        if self.max_objects < 2:
            raise ValueError("At least two object slots are required for target and blocker.")
        if type(self.max_spaces) is not int or self.max_spaces not in (0, 6):
            raise ValueError("max_spaces must be 0 (objects only) or 6 (object-space graph).")
        if self.scene_readout == "space_attention" and not self.max_spaces:
            raise ValueError("space_attention requires env.max_spaces=6.")
        if self.observation_layout != "fixed_roles_v1":
            raise ValueError("observation_layout must use fixed_roles_v1 with target/blocker slots 0/1.")
        if self.node_features != 10:
            raise ValueError("Initial geometry must contain position(3), quaternion(4), and size(3).")
        if self.step_features not in (66, 101):
            raise ValueError("A history sample must contain 66 physical observation values or 101 with fingertip poses.")

    @property
    def observation_dim(self) -> int:
        return self.max_objects * self.node_features + self.max_spaces * 9 + self.history_steps * self.step_features

    @property
    def scene_dim(self) -> int:
        if self.scene_readout == "flat_mlp":
            return self.max_objects * self.node_features + self.max_spaces * 9
        return {"attention": 2, "space_attention": 3, "full": 5}[self.scene_readout] * self.node_dim


@dataclass(frozen=True)
class PolicyMasks:
    """Boolean selectors derived from the public observation, outside the model."""

    object_valid: Tensor
    roles: Tensor
    history_valid: Tensor
    tactile_valid: Tensor
    space_valid: Tensor | None = None


def _split_observation(observation: Tensor, cfg: ModelCfg) -> tuple[Tensor, Tensor, Tensor]:
    if observation.ndim < 1 or observation.shape[-1] != cfg.observation_dim:
        width = observation.shape[-1] if observation.ndim else 0
        raise ValueError(f"Expected observation width {cfg.observation_dim}, got {width}.")
    geometry, spaces, history = observation.split(
        (cfg.max_objects * 10, cfg.max_spaces * 9, cfg.history_steps * cfg.step_features), dim=-1,
    )
    leading = observation.shape[:-1]
    return (
        geometry.reshape(*leading, cfg.max_objects, 10),
        spaces.reshape(*leading, cfg.max_spaces, 9),
        history.reshape(*leading, cfg.history_steps, cfg.step_features),
    )


def build_policy_masks(observation: Tensor, cfg: ModelCfg) -> PolicyMasks:
    """Derive every selector from observation values without simulator metadata.

    An observed OBB has positive extents and a nonzero quaternion. A history
    sample has a finite robot/force/action state and a nonzero TCP quaternion;
    all-zero reset padding fails that check. Tactile 0/1 are measured values,
    while -1 (or nonfinite input) means unavailable. Slots 0 and 1 always
    represent target and blocker; their selectors remain false if the reserved
    slots are unobserved. Later slots represent ordinary observed objects.
    """
    geometry, spaces, history = _split_observation(observation, cfg)
    object_valid = (
        torch.isfinite(geometry).all(-1)
        & (geometry[..., 7:10] > 0).all(-1)
        & (geometry[..., 3:7].square().sum(-1) > 1e-12)
    )
    roles = torch.zeros((*object_valid.shape, 2), dtype=torch.bool, device=observation.device)
    roles[..., 0, 0] = object_valid[..., 0]
    roles[..., 1, 1] = object_valid[..., 1]
    # Never let an excluded measurement change validity of a robot sample.
    end = 31 if cfg.setup in (4, 6) else 37
    history_valid = (
        torch.isfinite(history[..., :end]).all(-1)
        & torch.isfinite(history[..., 54:]).all(-1)
        & (history[..., 27:31].square().sum(-1) > 1e-12)
    )
    tactile = history[..., 37:54]
    if cfg.setup in (5, 6):
        tactile_valid = torch.zeros_like(tactile, dtype=torch.bool)
    else:
        tactile_valid = history_valid[..., None] & ((tactile == 0) | (tactile == 1))
    space_valid = None
    if cfg.max_spaces:
        space_valid = (
            torch.isfinite(spaces).all(-1)
            & (spaces[..., 3:6].square().sum(-1) > 1e-12)
            & (spaces[..., 6:9].square().sum(-1) > 1e-12)
        )
    return PolicyMasks(object_valid, roles, history_valid, tactile_valid, space_valid)


def _masked_mean(values: Tensor, mask: Tensor) -> Tensor:
    weights = mask.to(values.dtype).unsqueeze(-1)
    return (values * weights).sum(-2) / weights.sum(-2).clamp_min(1.0)


def _masked_softmax(scores: Tensor, mask: Tensor) -> Tensor:
    """Normalize valid entries and return zeros for a completely empty set."""
    scores = scores.masked_fill(~mask, torch.finfo(scores.dtype).min)
    weights = torch.softmax(scores, dim=-1) * mask.to(scores.dtype)
    return weights / weights.sum(-1, keepdim=True).clamp_min(torch.finfo(scores.dtype).eps)


def _object_messages(message, hidden, spatial, edges, degree):
    """Apply the original edge MLP to object pairs, sharing the optimized reduction."""
    width = hidden.shape[-1]
    weight, bias = message[0].weight, message[0].bias
    relation = F.linear(spatial, weight[:, 2 * width:])
    receivers = F.linear(hidden, weight[:, :width], bias) - relation
    senders = F.linear(hidden, weight[:, width:2 * width]) + relation
    aggregated = _edge_mean(receivers, senders, edges, degree)
    # Linear(mean(messages)) == mean(Linear(messages)): apply the
    # second affine map once per node, instead of once per edge.
    # Empty neighborhoods must not acquire the affine bias.
    aggregated = message[2](aggregated) * (degree > 0)
    return aggregated


def _scene_readout(module, hidden, valid, roles, *, spaces=None, space_valid=None):
    """Read all valid nodes with two queries, optionally adding a space-only query."""
    target = _masked_mean(hidden, valid & roles[..., 0])
    blocker = _masked_mean(hidden, valid & roles[..., 1])
    condition = torch.cat((target, blocker), dim=-1)
    queries = module.role_queries(condition).reshape(*target.shape[:-1], 2, module.width)
    scores = torch.matmul(queries, module.keys(hidden).transpose(-2, -1)) / math.sqrt(module.width)
    attention = _masked_softmax(scores, valid[..., None, :].expand_as(scores))
    contextual = torch.matmul(attention, module.values(hidden)).flatten(-2)
    if module.scene_readout == "space_attention":
        space_context = module.space_attention(condition, spaces, space_valid)
        return torch.cat((contextual, space_context), dim=-1)
    if module.scene_readout == "attention":
        # Both role queries still use Target/Blocker features. Only the
        # direct readout paths are omitted; GNN and attention are unchanged.
        return contextual
    # Preserved baseline: Target64 + Blocker64 + context128 + global64.
    return torch.cat((target, blocker, contextual, _masked_mean(hidden, valid)), dim=-1)


class SceneGraphEncoder(nn.Module):
    """Dense geometric message passing with target/blocker-conditioned readouts."""

    def __init__(self, cfg: ModelCfg):
        super().__init__()
        width = cfg.node_dim
        self.node_encoder = nn.Sequential(nn.Linear(cfg.node_features, width), nn.ReLU(), nn.Linear(width, width), nn.LayerNorm(width))
        self.messages = nn.ModuleList([
            nn.Sequential(nn.Linear(2 * width + 6, width), nn.ReLU(), nn.Linear(width, width))
            for _ in range(cfg.graph_layers)
        ])
        self.updates = nn.ModuleList([
            nn.Sequential(nn.Linear(2 * width, width), nn.ReLU(), nn.Linear(width, width), nn.LayerNorm(width))
            for _ in range(cfg.graph_layers)
        ])
        self.role_queries = nn.Linear(2 * width, 2 * width)
        self.keys = nn.Linear(width, width, bias=False)
        self.values = nn.Linear(width, width, bias=False)
        self.width = width
        self.scene_readout = cfg.scene_readout
        self.register_buffer("nonself_edges", ~torch.eye(cfg.max_objects, dtype=torch.bool), persistent=False)

    def forward(self, geometry: Tensor, valid: Tensor, roles: Tensor) -> Tensor:
        geometry = torch.where(valid[..., None], geometry, torch.zeros_like(geometry))
        roles = torch.where(valid[..., None], roles, torch.zeros_like(roles))
        hidden = self.node_encoder(geometry) * valid[..., None]
        edges = valid[..., :, None] & valid[..., None, :] & self.nonself_edges
        degree = edges.sum(-1, keepdim=True)
        # The edge MLP is exactly Linear([h_i, h_j, p_j-p_i, size_j-size_i]).
        # Distribute its first affine map before broadcasting: this avoids a
        # [B, M, M, 2D+6] concatenation and repeating node projections M times.
        # Native rollout/PPO split B into bounded chunks outside this encoder.
        spatial = torch.cat((geometry[..., :3], geometry[..., 7:10]), dim=-1)
        for message, update in zip(self.messages, self.updates):
            aggregated = _object_messages(message, hidden, spatial, edges, degree)
            hidden = (hidden + update(torch.cat((hidden, aggregated), dim=-1))) * valid[..., None]
        return _scene_readout(self, hidden, valid, roles)


class ContactManipulationEncoder(nn.Module):
    """Scene features concatenated with the configured robot samples."""

    def __init__(self, cfg: ModelCfg | None = None):
        super().__init__()
        self.cfg = cfg or ModelCfg()
        if self.cfg.scene_readout == "flat_mlp":
            self.scene_encoder = None
        elif self.cfg.max_spaces:
            from .space_graph import SpaceGraphEncoder

            self.scene_encoder = SpaceGraphEncoder(self.cfg)
        else:
            self.scene_encoder = SceneGraphEncoder(self.cfg)

    def _split(self, observation: Tensor) -> tuple[Tensor, Tensor]:
        geometry, _, history = _split_observation(observation, self.cfg)
        return (
            geometry.reshape(-1, self.cfg.max_objects, 10),
            history.reshape(-1, self.cfg.history_steps, self.cfg.step_features),
        )

    def history_input(
        self, observation: Tensor, *, masks: PolicyMasks, history: Tensor | None = None,
    ) -> Tensor:
        """Mask raw history before statistics, and mask normalized padding again."""
        leading = observation.shape[:-1]
        _, values = self._split(observation)
        if history is not None:
            if history.shape != (*leading, self.cfg.history_steps * self.cfg.step_features):
                raise ValueError(
                    f"Normalized history must preserve {self.cfg.history_steps} x {self.cfg.step_features} values."
                )
            values = history.reshape(-1, self.cfg.history_steps, self.cfg.step_features)
        tactile_valid = masks.tactile_valid.reshape(-1, self.cfg.history_steps, 17)
        values = torch.cat((values[..., :37],
                            torch.where(tactile_valid, values[..., 37:54], 0),
                            values[..., 54:]), dim=-1)
        values = torch.where(masks.history_valid.reshape(-1, self.cfg.history_steps, 1), values, 0)
        values = mask_sensor_history(values, self.cfg.setup)
        return values.reshape(*leading, self.cfg.history_steps * self.cfg.step_features)

    def forward(
        self, observation: Tensor, *, masks: PolicyMasks, history: Tensor | None = None,
    ) -> Tensor:
        leading = observation.shape[:-1]
        geometry, spaces, _ = _split_observation(observation, self.cfg)
        expected_shapes = (
            (*leading, self.cfg.max_objects), (*leading, self.cfg.max_objects, 2),
            (*leading, self.cfg.history_steps), (*leading, self.cfg.history_steps, 17),
        )
        values = (masks.object_valid, masks.roles, masks.history_valid, masks.tactile_valid)
        for value, shape in zip(values, expected_shapes):
            if value.dtype != torch.bool or tuple(value.shape) != shape or value.device != observation.device:
                raise ValueError(f"Policy masks must be Boolean tensors on the observation device with shape {shape}.")
        if self.cfg.max_spaces:
            if (masks.space_valid is None or masks.space_valid.dtype != torch.bool
                    or masks.space_valid.shape != spaces.shape[:-1] or masks.space_valid.device != observation.device):
                raise ValueError("Space masks must match the space observations.")
        if self.scene_encoder is None:
            # Preserve slot order and join raw geometry with history before the
            # first learned layer. No scene projection, pooling, or role bits.
            objects = torch.where(masks.object_valid[..., None], geometry, 0)
            if self.cfg.max_spaces:
                spaces = torch.where(masks.space_valid[..., None], spaces, 0)
            samples = self.history_input(observation, masks=masks, history=history)
            return torch.cat((objects.flatten(-2), spaces.flatten(-2), samples), dim=-1)
        graph_inputs = (
            geometry.reshape(-1, self.cfg.max_objects, 10),
            masks.object_valid.reshape(-1, self.cfg.max_objects),
            masks.roles.reshape(-1, self.cfg.max_objects, 2),
        )
        if self.cfg.max_spaces:
            scene = self.scene_encoder(*graph_inputs, spaces.reshape(-1, self.cfg.max_spaces, 9),
                                       masks.space_valid.reshape(-1, self.cfg.max_spaces))
        else:
            scene = self.scene_encoder(*graph_inputs)
        # Flatten the observed samples in newest-first order.
        values = self.history_input(observation, masks=masks, history=history).reshape(scene.shape[0], -1)
        return torch.cat((scene, values), dim=-1).reshape(*leading, self.cfg.scene_dim + values.shape[-1])


class _NativeContactModel(MLPModel):
    """Extend the native feature extractor; inherit the MLP head and PPO interface.

    As in RSL-RL's CNNModel, geometry is encoded separately from normalized 1D
    features. Masks use the raw public observation. Optional native running
    normalization applies only to the robot history, never to graph geometry
    or role/padding selection. The default keeps normalization disabled.
    """

    _role: str
    _architecture: str

    def __init__(
        self, obs: Mapping[str, Tensor], obs_groups: dict[str, list[str]], obs_set: str,
        output_dim: int, model_cfg: dict | ModelCfg | None = None,
        max_forward_batch_size: int = 512, compile_model: bool = False,
        obs_normalization: bool = False, distribution_cfg: dict | None = None,
        stochastic: bool = False, hidden_dims: list[int] | tuple[int, ...] | None = None,
        activation: str | None = None, observation_contract: str | None = None,
    ):
        self._observation_group = "policy"
        self._observation_contract = None
        if self._role == "Critic":
            self._observation_contract = observation_contract or CRITIC_OBSERVATION_CONTRACT
            if self._observation_contract == CRITIC_OBSERVATION_CONTRACT:
                self._observation_group = "critic"
            elif self._observation_contract == "initial_vision_v1":
                # Restore the previous graph critic only for checkpoint playback.
                self._architecture = "native_graph_critic_v1"
            else:
                raise ValueError("Unsupported Critic observation contract.")
        elif observation_contract is not None:
            raise ValueError("Actor observation contract is fixed to initial policy vision.")
        self.cfg = model_cfg if isinstance(model_cfg, ModelCfg) else ModelCfg(**(model_cfg or {}))
        expected_output = self.cfg.action_dim if self._role == "Actor" else 1
        if output_dim != expected_output:
            raise ValueError(f"{self._role} output must contain {expected_output} values.")
        if not isinstance(max_forward_batch_size, int) or isinstance(max_forward_batch_size, bool) or max_forward_batch_size <= 0:
            raise ValueError("max_forward_batch_size must be a positive integer.")
        if type(compile_model) is not bool:
            raise ValueError("compile_model must be a Boolean.")
        self.max_forward_batch_size = max_forward_batch_size
        self.compile_model = compile_model
        hidden_dims = list(hidden_dims) if hidden_dims is not None else [2 * self.cfg.latent_dim, self.cfg.latent_dim]
        activation = activation or self.cfg.activation
        if self._role == "Actor":
            distribution_cfg = deepcopy(distribution_cfg) if distribution_cfg is not None else {
                "class_name": "GaussianDistribution", "std_type": "scalar", "init_std": 1.0,
            }
        elif distribution_cfg is not None or stochastic:
            raise ValueError("Critic must be deterministic, without an output distribution.")
        self.native_model_cfg = {
            "hidden_dims": hidden_dims, "activation": activation,
            "obs_normalization": obs_normalization, "distribution_cfg": deepcopy(distribution_cfg),
        }
        # Follow CNNModel: construct encoders locally, then register after the
        # native MLPModel initializes its modules and default head weights.
        encoder = ContactManipulationEncoder(self.cfg)
        super().__init__(
            obs, obs_groups, obs_set, output_dim, hidden_dims=hidden_dims,
            activation=activation, obs_normalization=obs_normalization,
            distribution_cfg=distribution_cfg,
        )
        self.encoder = encoder
        self._compiled_features = None

    def get_extra_state(self):
        """Store the research input/action contract through native state_dict."""
        state = {
            "architecture": self._architecture, "action_contract": ACTION_CONTRACT,
            "model_cfg": asdict(self.cfg), f"{self._role.lower()}_model": deepcopy(self.native_model_cfg),
        }
        if self._role == "Critic" and self._observation_contract == CRITIC_OBSERVATION_CONTRACT:
            state["observation_contract"] = self._observation_contract
        return state

    def set_extra_state(self, state):
        # Native runner.load passes the original state_dict extra state. Older
        # checkpoints have no readout field; ModelCfg's default restores full.
        saved = deepcopy(state)
        if isinstance(saved, Mapping) and isinstance(saved.get("model_cfg"), Mapping):
            saved = dict(saved)
            saved["model_cfg"] = asdict(ModelCfg(**saved["model_cfg"]))
        if saved != self.get_extra_state():
            raise ValueError(f"Checkpoint {self._role} input/action/model configuration differs from this model.")

    def extra_repr(self) -> str:
        # nn.Module lists children in registration order, not execution order.
        # Keep that order (and native optimizer parameter ordering) unchanged.
        if self.cfg.scene_readout == "flat_mlp":
            features = f"masked slots + robot history ({self.cfg.observation_dim}D)"
        else:
            features = (f"scene encoder (GNN + role attention, {self.cfg.scene_readout}, {self.cfg.scene_dim}D) -> "
                        "concat(current, previous)")
        return f"forward: {features} -> mlp" + (" -> Gaussian distribution" if self.distribution is not None else " -> value")

    def _get_obs_dim(self, obs, obs_groups, obs_set):
        groups, width = super()._get_obs_dim(obs, obs_groups, obs_set)
        if groups != [self._observation_group] or width != self.cfg.observation_dim:
            raise ValueError(f"Expected the single {self._observation_group} observation "
                             f"with width {self.cfg.observation_dim}.")
        return groups, self.cfg.history_steps * self.cfg.step_features

    def _get_latent_dim(self) -> int:
        return self.cfg.scene_dim + self.cfg.history_steps * self.cfg.step_features

    def get_policy_observation(self, obs: Mapping[str, Tensor]) -> Tensor:
        value = obs[self._observation_group]
        if value.ndim < 1 or value.shape[-1] != self.cfg.observation_dim:
            raise ValueError(f"Expected a {self._observation_group} observation "
                             f"with width {self.cfg.observation_dim}.")
        return value

    def _feature_chunk(self, observation: Tensor, history: Tensor) -> Tensor:
        return self.encoder(observation, masks=build_policy_masks(observation, self.cfg), history=history)

    def get_latent(self, obs, masks=None, hidden_state=None):
        """Encode this observation afresh; compilation caches only the callable."""
        observation = self.get_policy_observation(obs)
        selectors = build_policy_masks(observation, self.cfg)
        history = self.encoder.history_input(observation, masks=selectors)
        history = super().get_latent({self._observation_group: history})
        leading = observation.shape[:-1]
        raw = observation.reshape(-1, self.cfg.observation_dim)
        values = history.reshape(-1, self.cfg.history_steps * self.cfg.step_features)
        if not raw.shape[0]:
            raise ValueError("The research model requires a nonempty observation batch.")
        forward = self._feature_chunk
        if self.compile_model and raw.is_cuda:
            if self._compiled_features is None:
                # Keep CUDA graphs disabled across inference rollout/PPO modes.
                self._compiled_features = torch.compile(
                    self._feature_chunk, fullgraph=True, dynamic=False,
                    options={"triton.cudagraphs": False},
                )
            forward = self._compiled_features
        if raw.shape[0] <= self.max_forward_batch_size:
            return forward(raw, values).reshape(*leading, self._get_latent_dim())
        features = [forward(part, samples) for part, samples in zip(
            raw.split(self.max_forward_batch_size), values.split(self.max_forward_batch_size),
        )]
        return torch.cat(features).reshape(*leading, self._get_latent_dim())

    def update_normalization(self, obs) -> None:
        if self.obs_normalization:
            raw = self.get_policy_observation(obs)
            history = self.encoder.history_input(raw, masks=build_policy_masks(raw, self.cfg))
            super().update_normalization({self._observation_group: history})

    def as_jit(self):
        raise NotImplementedError("Graph/history policy export is not implemented.")

    def as_onnx(self, verbose: bool = False):
        raise NotImplementedError("Graph/history policy export is not implemented.")


class NativeContactActor(_NativeContactModel):
    """Current observed graph/attention features and the native Gaussian head."""

    _role = "Actor"
    _architecture = "native_graph_actor_v3"


class NativeContactCritic(_NativeContactModel):
    """Independent value model using the same observed geometry/history as the Actor."""

    _role = "Critic"
    _architecture = "native_graph_critic_v2"

