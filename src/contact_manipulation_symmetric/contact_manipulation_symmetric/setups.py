"""Numbered comparisons for the Base thumb-gated record reward."""

import math


SETUP_NAMES = {
    1: "Full / delayed time cost",
    2: "Full / early time cost",
    3: "All-observation MLP / early time cost",
    4: "Without F/T / early time cost",
    5: "Without tactile / early time cost",
    6: "Without F/T and tactile / early time cost",
}


def resolve_setup(requested, checkpoint=None):
    """Restore a saved experiment, refusing even shape-compatible mismatches."""
    if requested is not None and (type(requested) is not int or requested not in SETUP_NAMES):
        raise ValueError("--setup must be an integer from 1 to 6.")
    if checkpoint is None:
        return requested
    models = [checkpoint.get(f"{role}_state_dict", {}).get("_extra_state", {}).get("model_cfg", {})
              for role in ("actor", "critic")]
    actor, critic = (model.get("setup") for model in models)
    if actor != critic:
        raise ValueError("Checkpoint actor and critic use different setup numbers.")
    if actor is not None:
        if type(actor) is not int or actor not in SETUP_NAMES:
            raise ValueError(f"Invalid checkpoint setup {actor!r}.")
        if requested is not None and requested != actor:
            raise ValueError(f"Checkpoint was trained with --setup {actor}, requested --setup {requested}.")
        requested = actor
    elif requested is None:
        return None  # Preserve legacy models, including the old 66D and object-only layouts.
    elif requested not in (1, 2):
        raise ValueError("An unnumbered checkpoint cannot be used as a trained ablation (setups 3–6).")
    for model in models:
        if (model.get("scene_readout") != ("flat_mlp" if requested == 3 else "attention")
                or model.get("max_spaces") != 6 or model.get("scene_frame") != "base"
                or model.get("history_steps") != 2 or model.get("step_features") != 101
                or model.get("max_objects") != 10):
            raise ValueError(f"Checkpoint observation layout is incompatible with --setup {requested}.")
    return requested


def configure_setup(env_cfg, agent_cfg, setup, *, playback_iteration=None, playback_budget=None, preview=False):
    """Configure before Gym construction. Playback keeps the checkpoint's model settings."""
    if playback_iteration is None:
        tags = (env_cfg.setup, agent_cfg.actor.model_cfg.get("setup"), agent_cfg.critic.model_cfg.get("setup"))
        if any(value is not None and value != setup for value in tags):
            raise ValueError("Choose the experiment with --setup instead of separate Hydra setup overrides.")
    if setup is None:
        return
    mdp = env_cfg.mdp
    if not (mdp.wrap_progress_records and mdp.wrap_progress_requires_thumb and not mdp.wrap_progress_thumb_or_palm):
        raise ValueError("Numbered setups require the thumb_record or thumb_record_early reward configuration.")
    env_cfg.setup = setup
    delayed = setup == 1
    env_cfg.time_penalty_start_fraction = 0.5 if delayed else 0.0
    env_cfg.rewards.time_penalty.weight = -0.3 if delayed else -0.05
    if playback_iteration is None:
        env_cfg.max_spaces = 6
        env_cfg.scene_frame = "base"
        env_cfg.observe_fingertip_poses = True
        env_cfg.robot_history_steps = 2
        for model in (agent_cfg.actor, agent_cfg.critic):
            model.model_cfg.update(setup=setup, scene_readout="flat_mlp" if setup == 3 else "attention",
                                   max_spaces=6, scene_frame="base", step_features=101, history_steps=2)
            model.hidden_dims = [392, 256, 128] if setup == 3 else [256, 128]
            model.activation = "elu"
    # Playback has no training curriculum. Native checkpoint labels are zero-based.
    if delayed and (preview or playback_iteration is not None):
        budget = agent_cfg.max_iterations if playback_budget is None else playback_budget
        if preview or playback_iteration + 1 < math.ceil(budget * env_cfg.time_penalty_start_fraction):
            env_cfg.rewards.time_penalty.weight = 0.0
    print(f"[INFO] Setup {setup} | {SETUP_NAMES[setup]}", flush=True)
