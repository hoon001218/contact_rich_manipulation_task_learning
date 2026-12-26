"""Checkpoint compatibility only; training uses the native RSL-RL PPO class.

Older checkpoints keep their original actor/distribution semantics for playback.
Their custom optimizer state is deliberately not resumed under the new baseline.
"""

from __future__ import annotations

from collections.abc import Mapping
from copy import deepcopy
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from ....mdp.observations import ROBOT_SAMPLE_DIM, SI_200_8_RANGES, SI_200_8_RESOLUTION
from ....setups import configure_setup, resolve_setup
# Keep old actor import paths usable without retaining a custom PPO algorithm.
from .model import ACTION_CONTRACT, CRITIC_OBSERVATION_CONTRACT, ModelCfg, NativeContactActor


_MODEL_SETTINGS = ("hidden_dims", "activation", "obs_normalization", "distribution_cfg")
_GRAPH_CRITIC = "contact_manipulation_symmetric.config.ur5e.agents.model:NativeContactCritic"


def _model_contract(settings):
    """Missing readout metadata belongs to the original full 320D encoder."""
    if not isinstance(settings, Mapping):
        raise ValueError("Checkpoint scene model configuration is missing.")
    settings = deepcopy(dict(settings))
    # Do not infer an old checkpoint's architecture from the training preset.
    settings.setdefault("scene_readout", "full")
    settings.setdefault("max_spaces", 0)
    return asdict(ModelCfg(**settings))


def _actor_contract(checkpoint):
    """Read a native actor contract or translate the two supported legacy layouts."""
    actor = checkpoint.get("actor_state_dict", {})
    contract = actor.get("_extra_state")
    if contract is not None:
        if (not isinstance(contract, Mapping)
                or contract.get("architecture") != "native_graph_actor_v3"
                or contract.get("action_contract") != ACTION_CONTRACT):
            raise ValueError("Checkpoint actor architecture or action contract differs from this task.")
        contract = deepcopy(dict(contract))
        contract["model_cfg"] = _model_contract(contract.get("model_cfg"))
        return contract
    metadata = checkpoint.get("research_metadata")
    if (not isinstance(metadata, Mapping) or metadata.get("action_contract") != ACTION_CONTRACT):
        raise ValueError("Checkpoint action contract is missing or differs from this task.")
    architecture = metadata.get("actor_critic_architecture")
    if architecture not in ("separate_actor_mlp_critic_v1", "separate_native_graph_actor_mlp_critic_v2"):
        raise ValueError("Unsupported legacy actor/critic architecture.")
    sensor = {"name": "ATI Axia80 SI-200-8", "ranges": SI_200_8_RANGES, "resolution": SI_200_8_RESOLUTION}
    if metadata.get("force_torque") != sensor:
        raise ValueError("Checkpoint F/T sensor profile differs from this task.")
    model = deepcopy(metadata.get("model_cfg", {}))
    initial_std = model.pop("initial_std", 0.3)
    model = _model_contract(model)
    if architecture == "separate_actor_mlp_critic_v1":
        actor_model = {
            "hidden_dims": [2 * model["latent_dim"], model["latent_dim"]],
            "activation": "relu", "obs_normalization": False,
            "distribution_cfg": {"class_name": "GaussianDistribution", "std_type": "log", "init_std": initial_std},
        }
    else:
        actor_model = deepcopy(metadata.get("actor_model"))
    if (not isinstance(actor_model, Mapping)
            or actor_model.get("distribution_cfg") != metadata.get("output_distribution")):
        raise ValueError("Checkpoint output distribution is missing or inconsistent with its actor.")
    return {"architecture": "native_graph_actor_v3", "action_contract": ACTION_CONTRACT,
            "model_cfg": model, "actor_model": dict(actor_model)}


def _critic_contract(checkpoint):
    """Older independent MLP critics have no extra state; graph critics do."""
    state = checkpoint.get("critic_state_dict")
    if not isinstance(state, Mapping) or not state:
        raise ValueError("Checkpoint critic weights are missing.")
    contract = state.get("_extra_state")
    if contract is None:
        return None
    if (not isinstance(contract, Mapping)
            or contract.get("architecture") not in ("native_graph_critic_v1", "native_graph_critic_v2")
            or contract.get("action_contract") != ACTION_CONTRACT):
        raise ValueError("Checkpoint critic architecture or action contract differs from this task.")
    if (contract["architecture"] == "native_graph_critic_v2"
            and contract.get("observation_contract") != CRITIC_OBSERVATION_CONTRACT):
        raise ValueError("Checkpoint critic Actor-observation contract differs from this task.")
    contract = deepcopy(dict(contract))
    contract["model_cfg"] = _model_contract(contract.get("model_cfg"))
    return contract


def _critic_settings(checkpoint):
    contract = _critic_contract(checkpoint)
    if contract is not None:
        settings = contract.get("critic_model")
        if not isinstance(settings, Mapping) or not isinstance(contract.get("model_cfg"), Mapping):
            raise ValueError("Checkpoint graph critic configuration is missing.")
        settings = dict(settings)
        settings.update(class_name=_GRAPH_CRITIC, model_cfg=deepcopy(contract["model_cfg"]))
        settings["observation_contract"] = (
            CRITIC_OBSERVATION_CONTRACT if contract["architecture"] == "native_graph_critic_v2"
            else "initial_vision_v1")
    else:
        metadata = checkpoint.get("research_metadata")
        settings = metadata.get("critic_model") if isinstance(metadata, Mapping) else None
        if settings is None:
            # Native Actor v3 predates graph critics and used this fixed native MLP.
            settings = dict(class_name="MLPModel", hidden_dims=[256, 128, 64], activation="elu",
                            obs_normalization=False, distribution_cfg=None)
        if not isinstance(settings, Mapping) or settings.get("class_name") != "MLPModel":
            raise ValueError("Legacy playback requires an independent native MLP critic.")
        settings = dict(settings)
    for name in _MODEL_SETTINGS:
        if name not in settings:
            raise ValueError(f"Checkpoint critic setting is missing: {name}.")
    if settings["distribution_cfg"] is not None:
        raise ValueError("The value critic must not contain an action distribution.")
    return deepcopy(settings)


def _check_critic_before_load(checkpoint, critic, *, inference):
    """Reject incompatible critics before native PPO loads any actor weights."""
    saved_contract = _critic_contract(checkpoint)
    expected = critic.state_dict()
    if saved_contract != expected.get("_extra_state"):
        suffix = ("Prepare playback with prepare_inference_checkpoint first." if inference
                  else "The critic architecture changed; start a new training run.")
        raise ValueError(f"Checkpoint critic model configuration differs from this critic. {suffix}")
    saved = checkpoint["critic_state_dict"]
    if (saved.keys() != expected.keys()
            or any(not isinstance(saved[name], torch.Tensor) or saved[name].shape != value.shape
                   for name, value in expected.items() if isinstance(value, torch.Tensor))):
        raise ValueError("Checkpoint critic weight layout differs from this critic; start a new training run.")


def validate_resume_spaces(checkpoint, max_spaces, *, scene_readout=None, scene_frame=None,
                           observe_fingertip_poses=None, robot_history_steps=None):
    """Check scene settings and history width before constructing the environment."""
    saved = _actor_contract(checkpoint)["model_cfg"]
    if saved["max_spaces"] != max_spaces:
        raise ValueError(
            f"Resume checkpoint requires env.max_spaces={saved['max_spaces']}, configured {max_spaces}. "
            "Use the saved setting to resume or start a new run to change the graph."
        )
    if scene_readout is not None and saved["scene_readout"] != scene_readout:
        raise ValueError(
            f"Resume checkpoint requires scene_readout={saved['scene_readout']}, configured {scene_readout}. "
            "Use --space_attention only for a space_attention checkpoint, or start a new run."
        )
    if scene_frame is not None and saved["scene_frame"] != scene_frame:
        raise ValueError(
            f"Resume checkpoint requires env.scene_frame={saved['scene_frame']}, configured {scene_frame}. "
            "Use the saved setting to resume or start a new run to change coordinates."
        )
    if robot_history_steps is not None and saved["history_steps"] != robot_history_steps:
        raise ValueError(
            f"Resume checkpoint requires env.robot_history_steps={saved['history_steps']}, "
            f"configured {robot_history_steps}. Use the saved setting to resume or start a new run."
        )
    saved_fingertips = saved["step_features"] != ROBOT_SAMPLE_DIM
    if observe_fingertip_poses is not None and saved_fingertips != observe_fingertip_poses:
        raise ValueError(
            f"Resume checkpoint requires env.observe_fingertip_poses={saved_fingertips}, "
            f"configured {observe_fingertip_poses}. Use the saved setting to resume or start a new run "
            "to change the observation width."
        )


def prepare_inference_checkpoint(agent_cfg, path, *, env_cfg=None, setup=None):
    """Restore checkpoint model settings before constructing the playback runner.

    PPO hyperparameters stay at the current baseline: only the actor and critic
    architectures are restored. In particular, a log-Gaussian checkpoint
    must never be interpreted as a scalar-Gaussian policy.
    """
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    contract = _actor_contract(checkpoint)
    critic = _critic_settings(checkpoint)
    setup = resolve_setup(setup, checkpoint)
    max_spaces = contract["model_cfg"]["max_spaces"]
    if critic.get("model_cfg", {}).get("max_spaces", 0) != max_spaces:
        raise ValueError("Checkpoint actor and critic use different space observation widths.")
    scene_frame = contract["model_cfg"]["scene_frame"]
    if critic.get("model_cfg", {}).get("scene_frame", "eef") != scene_frame:
        raise ValueError("Checkpoint actor and critic use different scene frames.")
    step_features = contract["model_cfg"]["step_features"]
    if critic.get("model_cfg", {}).get("step_features", ROBOT_SAMPLE_DIM) != step_features:
        raise ValueError("Checkpoint actor and critic use different robot history widths.")
    history_steps = contract["model_cfg"]["history_steps"]
    if critic.get("model_cfg", {}).get("history_steps", 2) != history_steps:
        raise ValueError("Checkpoint actor and critic use different robot history lengths.")
    agent_cfg.actor.model_cfg = deepcopy(contract["model_cfg"])
    for name in _MODEL_SETTINGS:
        if name not in contract["actor_model"]:
            raise ValueError(f"Checkpoint actor setting is missing: {name}.")
        setattr(agent_cfg.actor, name, deepcopy(contract["actor_model"][name]))
    if env_cfg is not None:
        env_cfg.setup = setup
        if setup is not None:
            # The delay is relative to the actual training budget, including
            # --max_iterations overrides. A standalone .pt uses the local budget.
            params = Path(path).parent / "params" / "agent.yaml"
            budget = None
            if setup == 1 and params.is_file():
                import yaml
                budget = yaml.safe_load(params.read_text()).get("max_iterations")
            configure_setup(env_cfg, agent_cfg, setup, playback_iteration=checkpoint["iter"], playback_budget=budget)
        env_cfg.max_spaces = max_spaces
        env_cfg.scene_frame = scene_frame
        env_cfg.observe_fingertip_poses = step_features != ROBOT_SAMPLE_DIM
        env_cfg.robot_history_steps = history_steps
    if critic["class_name"] == "MLPModel":
        # Configclass serialization uses instance fields. Remove graph-specific
        # kwargs rather than passing them into the old native MLP constructor.
        for name in tuple(vars(agent_cfg.critic)):
            if name not in critic:
                delattr(agent_cfg.critic, name)
    for name, value in critic.items():
        setattr(agent_cfg.critic, name, deepcopy(value))
    agent_cfg.obs_groups = {
        "actor": ["policy"],
        "critic": ["critic"] if critic.get("observation_contract") == CRITIC_OBSERVATION_CONTRACT else ["policy"],
    }
    return checkpoint


def load_checkpoint(runner, path, *, inference=False, checkpoint=None):
    """Use native loading and preserve strict checks for both policy heads."""
    checkpoint = (torch.load(path, map_location="cpu", weights_only=False)
                  if checkpoint is None else checkpoint)
    actor = checkpoint.get("actor_state_dict", {})
    legacy = "_extra_state" not in actor
    if legacy and not inference:
        raise ValueError("Legacy optimizer resume is unsupported by the native PPO baseline; start a new training run.")
    # A pre-preset Base resume can explicitly select a Full time schedule. Only
    # add the missing metadata, without touching the original file or tensors.
    expected = runner.alg.actor.get_extra_state()
    requested = expected["model_cfg"]["setup"]
    contract = _actor_contract(checkpoint)
    add_tag = not inference and requested in (1, 2) and contract["model_cfg"]["setup"] is None
    if add_tag:
        resolve_setup(requested, checkpoint)
        checkpoint = dict(checkpoint)
        for name in ("actor_state_dict", "critic_state_dict"):
            state = checkpoint[name] = dict(checkpoint[name])
            state["_extra_state"] = deepcopy(state["_extra_state"])
            state["_extra_state"]["model_cfg"]["setup"] = requested
        contract = _actor_contract(checkpoint)
    if contract != expected:
        raise ValueError("Checkpoint observation/model configuration or action distribution differs from this actor.")
    _check_critic_before_load(checkpoint, runner.alg.critic, inference=inference)
    load_cfg = ({"actor": True, "critic": True, "iteration": True, "optimizer": False, "rnd": False}
                if inference else None)
    device = str(runner.device)
    if not legacy and not add_tag:
        return runner.load(str(path), load_cfg=load_cfg, map_location=device)
    if legacy:
        checkpoint = dict(checkpoint)
        checkpoint["actor_state_dict"] = _convert_legacy_actor(checkpoint, expected)
    with TemporaryDirectory(prefix="contact-policy-") as directory:
        native_path = Path(directory) / "checkpoint.pt"
        torch.save(checkpoint, native_path)
        return runner.load(str(native_path), load_cfg=load_cfg, map_location=device)


def _convert_legacy_actor(checkpoint, expected):
    converted_actor = {}
    prefixes = (("policy.scene_encoder.", "encoder.scene_encoder."),
                ("policy.fusion.0.", "mlp.0."), ("policy.fusion.2.", "mlp.2."),
                ("policy.actor.", "mlp.4."), ("policy.distribution.", "distribution."))
    v1 = checkpoint["research_metadata"]["actor_critic_architecture"] == "separate_actor_mlp_critic_v1"
    for name, value in checkpoint["actor_state_dict"].items():
        mapped = name
        if v1:
            for previous, current in prefixes:
                if name.startswith(previous):
                    mapped = current + name[len(previous):]
                    break
            else:
                raise ValueError(f"Unexpected legacy actor parameter: {name}.")
        converted_actor[mapped] = value
    converted_actor["_extra_state"] = expected
    return converted_actor
