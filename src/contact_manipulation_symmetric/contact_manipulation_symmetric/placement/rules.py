"""Placement constraints used by the sampler and curriculum."""
import math

SCENE_LAYOUTS_BY_DIFFICULTY = (
    (("direct", "direct"), ("direct", "front"), ("direct", "blocked")),
    (("front", "direct"), ("front", "front"), ("front", "blocked"), ("blocked", "direct")),
    (("blocked", "front"),),
)


def layout_difficulty(near_status, far_status):
    """Count the fewest extra requirements across the layout's available routes."""
    for difficulty, layouts in enumerate(SCENE_LAYOUTS_BY_DIFFICULTY):
        if (near_status, far_status) in layouts:
            return difficulty
    raise ValueError(f"Invalid or unsolvable scene layout: {(near_status, far_status)!r}.")


def background_object_count(fixed_count, full_target, progress, initial_neighbors=0):
    """Include route obstacles in the initial draw and keep all required obstacles."""
    if progress is None:
        return max(fixed_count, full_target)
    if not 0.0 <= progress <= 1.0:
        raise ValueError("Background progress must be in [0, 1].")
    start = max(fixed_count, min(2 + initial_neighbors, full_target))
    return start + math.floor(progress * max(0, full_target - start))
