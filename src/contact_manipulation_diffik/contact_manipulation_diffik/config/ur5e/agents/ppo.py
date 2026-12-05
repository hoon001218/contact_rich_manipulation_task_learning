"""Validate DiffIK checkpoints before native RSL-RL loading."""

from collections.abc import Mapping
from copy import deepcopy
from dataclasses import asdict

import torch

from .model import (
    CRITIC_OBSERVATION_CONTRACT,
    DIFF_IK_ACTION_CONTRACT,
    ModelCfg,
    NativeContactActor,
    NativeContactCritic,
)


_MODEL_SETTINGS = ("hidden_dims", "activation", "obs_normalization", "distribution_cfg")


def _read_model_contract(checkpoint, role, model_type):
    """Read native DiffIK model metadata, independent of the old source package."""
    weights = checkpoint.get(f"{role}_state_dict")
    if not isinstance(weights, Mapping) or not weights:
        raise ValueError(f"Checkpoint {role} weights are missing.")
    contract = weights.get("_extra_state")
    if (not isinstance(contract, Mapping)
            or contract.get("architecture") != model_type._architecture
            or contract.get("action_contract") != DIFF_IK_ACTION_CONTRACT):
        raise ValueError(f"Checkpoint {role} architecture or action contract differs from the DiffIK task.")
    if role == "critic" and contract.get("observation_contract") != CRITIC_OBSERVATION_CONTRACT:
        raise ValueError("Checkpoint critic observation contract differs from the DiffIK task.")
    settings, model_cfg = contract.get(f"{role}_model"), contract.get("model_cfg")
    if not isinstance(settings, Mapping) or not isinstance(model_cfg, Mapping):
        raise ValueError(f"Checkpoint {role} model configuration is missing.")
    if any(name not in settings for name in _MODEL_SETTINGS):
        raise ValueError(f"Checkpoint {role} settings are incomplete.")
    if role == "critic" and settings["distribution_cfg"] is not None:
        raise ValueError("The value critic must not contain an action distribution.")
    contract = deepcopy(dict(contract))
    contract["model_cfg"] = asdict(ModelCfg(**model_cfg))
    return weights, contract


def prepare_inference_checkpoint(agent_cfg, path):
    """Read the saved model settings before building the local playback runner."""
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    _, actor = _read_model_contract(checkpoint, "actor", NativeContactActor)
    _, critic = _read_model_contract(checkpoint, "critic", NativeContactCritic)
    for role, model_type, contract in (("actor", NativeContactActor, actor), ("critic", NativeContactCritic, critic)):
        role_cfg = getattr(agent_cfg, role)
        role_cfg.class_name = f"{model_type.__module__}:{model_type.__name__}"
        role_cfg.action_contract = DIFF_IK_ACTION_CONTRACT
        role_cfg.model_cfg = contract["model_cfg"]
        for name in _MODEL_SETTINGS:
            setattr(role_cfg, name, contract[f"{role}_model"][name])
    agent_cfg.critic.observation_contract = CRITIC_OBSERVATION_CONTRACT
    agent_cfg.obs_groups = {"actor": ["policy"], "critic": ["critic"]}
    return checkpoint


def load_checkpoint(runner, path, *, inference=False, checkpoint=None):
    """Load local models and restore the optimizer only when resuming learning."""
    if checkpoint is None:
        checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    for role, model_type in (("actor", NativeContactActor), ("critic", NativeContactCritic)):
        weights, contract = _read_model_contract(checkpoint, role, model_type)
        model = getattr(runner.alg, role)
        if contract != model.get_extra_state():
            raise ValueError(f"Checkpoint {role} model configuration differs from the current DiffIK model.")
        expected = model.state_dict()
        if (weights.keys() != expected.keys()
                or any(not isinstance(weights[name], torch.Tensor) or weights[name].shape != value.shape
                       for name, value in expected.items() if isinstance(value, torch.Tensor))):
            raise ValueError(f"Checkpoint {role} weight layout differs from the current DiffIK model.")
    load_cfg = None
    if inference:
        load_cfg = {"actor": True, "critic": True, "iteration": True, "optimizer": False, "rnd": False}
    return runner.load(str(path), load_cfg=load_cfg, map_location=str(runner.device))
