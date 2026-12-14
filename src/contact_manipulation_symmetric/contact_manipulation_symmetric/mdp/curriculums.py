"""Native curricula for shared routes or the original object-count schedule."""

from dataclasses import replace
import math
import random


SCENE_LAYOUTS_BY_DIFFICULTY = (
    (("direct", "direct"), ("direct", "front"), ("direct", "blocked")),
    (("front", "direct"), ("front", "front"), ("front", "blocked"), ("blocked", "direct")),
    (("blocked", "front"),),
)
LEGACY_LAYOUT_WEIGHTS = (.85, .10, .05)
EQUAL_LAYOUT_WEIGHTS = (1.0 / 3.0,) * 3


def _nonnegative_integer(value, name):
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{name} must be a nonnegative integer.")
    return value


def layout_difficulty(near_status, far_status):
    """Count the fewest extra requirements across the layout's available routes."""
    for difficulty, layouts in enumerate(SCENE_LAYOUTS_BY_DIFFICULTY):
        if (near_status, far_status) in layouts:
            return difficulty
    raise ValueError(f"Invalid or unsolvable scene layout: {(near_status, far_status)!r}.")


def scene_layout_probabilities(step, *, start_step, end_step,
                               start_weights=EQUAL_LAYOUT_WEIGHTS, end_weights=EQUAL_LAYOUT_WEIGHTS):
    """Interpolate the easy, medium, and hard probabilities on the training clock."""
    step = _nonnegative_integer(step, "step")
    start_step = _nonnegative_integer(start_step, "start_step")
    end_step = _nonnegative_integer(end_step, "end_step")
    if end_step <= start_step:
        raise ValueError("Layout curriculum end_step must exceed start_step.")
    for weights in (start_weights, end_weights):
        if (len(weights) != 3 or any(not math.isfinite(weight) or weight < 0 for weight in weights)
                or not math.isclose(math.fsum(weights), 1.0, rel_tol=0., abs_tol=1.e-9)):
            raise ValueError("Layout curriculum needs three nonnegative weights summing to one.")
    if step <= start_step:
        return tuple(start_weights)
    if step >= end_step:
        return tuple(end_weights)
    fraction = (step - start_step) / (end_step - start_step)
    return tuple(start + fraction * (end - start) for start, end in zip(start_weights, end_weights))


def object_count_range(step, *, start_step, end_step, final_min, final_max):
    """Interpolate from Target/Blocker only to the configured full count range.

    Counts advance by integer floors. ``step`` counts policy steps rather than
    individual environments or physics substeps, keeping the schedule independent
    of the number of parallel environments.
    """
    step = _nonnegative_integer(step, "step")
    start_step = _nonnegative_integer(start_step, "start_step")
    end_step = _nonnegative_integer(end_step, "end_step")
    final_min = _nonnegative_integer(final_min, "final_min")
    final_max = _nonnegative_integer(final_max, "final_max")
    if end_step <= start_step:
        raise ValueError("end_step must be greater than start_step.")
    if not 2 <= final_min <= final_max:
        raise ValueError("Final object limits must satisfy 2 <= min <= max.")
    duration = end_step - start_step
    elapsed = min(max(step - start_step, 0), duration)
    return (2 + (final_min - 2) * elapsed // duration,
            2 + (final_max - 2) * elapsed // duration)


def scene_object_count_curriculum(
    env, env_ids, *, start_step, end_step, final_min, final_max, resume_steps=0,
):
    """Set the count range used by the next shared scene, without resetting it.

    Native curriculum evaluation precedes reset events. Partial resets still
    reuse the current shared scene; its active bodies change only when the
    existing scene-refresh event constructs a replacement layout.
    """
    del env_ids
    resume_steps = _nonnegative_integer(resume_steps, "resume_steps")
    step = _nonnegative_integer(env.common_step_counter, "common_step_counter") + resume_steps
    bounds = object_count_range(step, start_step=start_step, end_step=end_step,
                                final_min=final_min, final_max=final_max)
    env.cfg.spawn_object_count_range = bounds
    progress = min(max((step - start_step) / (end_step - start_step), 0.0), 1.0)
    return {"min_objects": bounds[0], "max_objects": bounds[1], "progress": progress}


def curriculum_spawn_rules(env):
    """Return temporary sampling rules while preserving physical pool capacity.

    ``env.spawn_rules.max_objects`` also defines tensor capacity and captured
    graph shapes, so it must remain unchanged throughout training. Playback
    leaves the independent count override unset and receives the original rules.
    """
    rules = env.spawn_rules
    bounds = getattr(env.cfg, "spawn_object_count_range", None)
    if bounds is None:
        return rules
    if getattr(rules, "generation_mode", None) != "sequential":
        raise ValueError("Object-count curriculum requires the sequential scene generator.")
    if not isinstance(bounds, (tuple, list)) or len(bounds) != 2:
        raise ValueError("spawn_object_count_range must contain two integer count bounds.")
    low = _nonnegative_integer(bounds[0], "spawn_object_count_range minimum")
    high = _nonnegative_integer(bounds[1], "spawn_object_count_range maximum")
    if not 2 <= low <= high <= rules.max_objects:
        raise ValueError("Object-count curriculum must satisfy 2 <= min <= max <= pool capacity.")
    return replace(rules, min_objects=low, max_objects=high)


def background_object_count(fixed_count, full_target, progress, initial_neighbors=0):
    """Include route obstacles in the initial draw and keep all required obstacles."""
    if progress is None:
        return max(fixed_count, full_target)
    if not 0.0 <= progress <= 1.0:
        raise ValueError("Background progress must be in [0, 1].")
    start = max(fixed_count, min(2 + initial_neighbors, full_target))
    return start + math.floor(progress * max(0, full_target - start))


def _update_layout_phase(cfg, step, *, start_step, end_step, warmup_steps):
    """Publish parameters for the next shared layout. No scene or RNG is touched."""
    weights = scene_layout_probabilities(
        step, start_step=start_step, end_step=end_step,
        start_weights=cfg.layout_curriculum_start_weights, end_weights=cfg.layout_curriculum_end_weights,
    )
    progress = min(1.0, max(0.0, (step - start_step) / (end_step - start_step)))
    cfg.layout_warmup = step < warmup_steps
    cfg.layout_probabilities = weights
    # A sparse start can use all route types even with no two-object warm-up.
    ramp = warmup_steps > 0 or getattr(cfg, "layout_initial_neighbor_range", None) is not None
    cfg.layout_background_progress = 0.0 if cfg.layout_warmup else (progress if ramp else 1.0)
    easy, medium, hard = (1.0, 0.0, 0.0) if cfg.layout_warmup else weights
    return dict(progress=progress, warmup=float(cfg.layout_warmup),
                easy_probability=easy, medium_probability=medium, hard_probability=hard,
                background_progress=cfg.layout_background_progress)


def scene_layout_curriculum(env, env_ids, *, start_step, end_step, warmup_steps, resume_steps):
    """Called by CurriculumManager before reset events, including partial resets."""
    del env_ids
    return _update_layout_phase(env.cfg, resume_steps + env.common_step_counter,
                                start_step=start_step, end_step=end_step, warmup_steps=warmup_steps)


def prepare_scene_layout(env_cfg, agent_cfg, *, completed_iterations, training):
    """Resolve the branch switch and seed the phase before the very first reset."""
    mode = env_cfg.scene_layout_mode
    env_cfg.curriculum.scene_layout = None
    env_cfg.curriculum.scene_object_count = None
    env_cfg.spawn_object_count_range = None
    env_cfg.layout_probabilities = None
    env_cfg.layout_warmup = False
    env_cfg.layout_background_progress = 1.0
    if mode == "rollback":
        # train.py installs the original count term; play uses full clutter.
        return
    if mode != "main":
        raise ValueError("scene_layout_mode must be 'main' or 'rollback'.")
    if env_cfg.spawn_rules.generation_mode != "sequential":
        raise ValueError("The main layout curriculum requires sequential generation.")
    bounds = getattr(env_cfg, "layout_initial_neighbor_range", None)
    if bounds is not None:
        if not isinstance(bounds, (tuple, list)) or len(bounds) != 2:
            raise ValueError("layout_initial_neighbor_range must contain two integers.")
        low = _nonnegative_integer(bounds[0], "initial neighbor minimum")
        high = _nonnegative_integer(bounds[1], "initial neighbor maximum")
        if low > high:
            raise ValueError("Initial neighbor minimum must not exceed maximum.")
    rollout = _nonnegative_integer(agent_cfg.num_steps_per_env, "num_steps_per_env")
    if rollout == 0:
        raise ValueError("num_steps_per_env must be positive.")
    resume_steps = _nonnegative_integer(completed_iterations, "completed_iterations") * rollout
    params = dict(
        start_step=_nonnegative_integer(env_cfg.layout_curriculum_start_iteration, "layout start") * rollout,
        end_step=_nonnegative_integer(env_cfg.layout_curriculum_end_iteration, "layout end") * rollout,
        warmup_steps=_nonnegative_integer(env_cfg.layout_two_object_warmup_iterations, "warm-up") * rollout,
    )
    _update_layout_phase(env_cfg, resume_steps, **params)
    env_cfg.spawn_rules = replace(env_cfg.spawn_rules, spawn_height_offset=env_cfg.layout_spawn_height_offset)
    if training:
        from isaaclab.managers import CurriculumTermCfg

        env_cfg.curriculum.scene_layout = CurriculumTermCfg(
            func=scene_layout_curriculum, params={**params, "resume_steps": resume_steps},
        )


def prepare_playback_layout(env_cfg, agent_cfg, checkpoint):
    """Freeze checkpoint progress during playback, still drawing each new scene."""
    completed = 0
    if env_cfg.scene_layout_mode == "main":
        completed = _nonnegative_integer(checkpoint.get("iter"), "checkpoint 'iter'") + 1
    prepare_scene_layout(env_cfg, agent_cfg, completed_iterations=completed, training=False)


def scene_sampling_parameters(env, scene_generation):
    """Draw exactly once during common scene generation, independent of partial resets."""
    if env.spawn_rules.generation_mode != "sequential":
        return env.spawn_rules, {}
    rules = curriculum_spawn_rules(env)
    cfg = env.cfg
    weights = getattr(cfg, "layout_probabilities", None)
    if weights is None:
        return rules, {}
    generation = 0 if scene_generation is None else scene_generation
    rng = random.Random(f"scene-layout/{int(cfg.seed)}/{generation}")
    # Preserve main's draw order for a given seed, even during two-object warm-up.
    # The warm-up near-side draw also depends on the sampled difficulty's pool size.
    difficulty = rng.choices(range(len(SCENE_LAYOUTS_BY_DIFFICULTY)), weights=weights, k=1)[0]
    near_status, far_status = rng.choice(SCENE_LAYOUTS_BY_DIFFICULTY[difficulty])
    near = rng.choice((-1, 1))
    if cfg.layout_warmup:
        return replace(rules, min_objects=2, max_objects=2), {"layout": (near, "direct", "direct")}
    progress = cfg.layout_background_progress
    kwargs = {"layout": (near, near_status, far_status),
              "background_progress": progress if progress < 1.0 else None}
    bounds = getattr(cfg, "layout_initial_neighbor_range", None)
    if progress < 1.0 and bounds is not None:
        # Separate RNG preserves the route and placement draws for a given seed and scene.
        count_rng = random.Random(f"neighbor-count/{int(cfg.seed)}/{generation}")
        kwargs["initial_neighbors"] = count_rng.randint(*bounds)
    return rules, kwargs
