"""Screen recorded manipulation episodes for trace and shelf-support faults."""

from collections import Counter, defaultdict

import numpy as np


def _shelf_distances(corners, shelf, shelf_top):
    valid = np.isfinite(shelf).all(axis=-1)
    quaternion = np.where(valid[:, None], shelf[:, 3:7], [1.0, 0.0, 0.0, 0.0])
    quaternion /= np.maximum(np.linalg.norm(quaternion, axis=1, keepdims=True), 1e-9)
    w, x, y, z = quaternion.T
    normal = np.stack((2 * (x * z + w * y), 2 * (y * z - w * x), 1 - 2 * (x * x + y * y)), axis=-1)
    position = np.where(valid[:, None], shelf[:, :3], 0.0)
    offset = shelf_top - position[np.flatnonzero(valid)[0], 2] if valid.any() else shelf_top
    return np.einsum("toic,tc->toi", corners - position[:, None, None, :], normal) - offset


def _robot_origin_distance(corners, robot_positions):
    """Closest distance to an OBB from a recorded robot link origin, in metres."""
    center = corners.mean(axis=1)
    axes = corners[:, (4, 2, 1)] - corners[:, :1]
    widths = np.linalg.norm(axes, axis=-1)
    axes /= np.maximum(widths[..., None], 1e-9)
    components = np.einsum("trc,tac->tra", robot_positions - center[:, None], axes)
    outside = np.maximum(np.abs(components) - widths[:, None] / 2.0, 0.0)
    distances = np.linalg.norm(outside, axis=-1)
    return float(distances.min()) if np.isfinite(distances).all() else None


def audit_trace(h5, scene, manifest):
    """Return confirmed issues and review cues for one recorded Scene.

    Frame numbers are local to the Scene and episode identifiers match the HDF5
    dataset. A repeated stationary pre-contact shelf drop is a scene fault. A
    single such drop or a nonfinite rigid state invalidates its episode. A tilted
    OBB corner under the shelf and a rapid motion are review cues, as neither
    establishes collider penetration or a solver failure by itself.
    """
    first = int(scene["first_frame"])
    frames = slice(first, first + int(scene["frame_count"]))
    active = h5["object_active"][frames]
    episode = h5["episode_index"][frames]
    steps = h5["episode_step"][frames]
    local_frames = h5["scene_frame_index"][frames]
    metadata = manifest["telemetry"]
    volume = manifest["cameras"]["top_working_volume"]
    bounds = np.asarray([volume["x_range"], volume["y_range"]])
    scene_issues = []
    episode_issues = defaultdict(set)
    evidence = []
    cues = []
    repeats = Counter()

    if not len(episode):
        raise ValueError("Physical trace audit requires a recorded Scene with at least one frame.")
    if not np.array_equal(local_frames, np.arange(len(episode))):
        scene_issues.append("invalid_scene_frame_sequence")
    ids = np.flatnonzero(active[0])
    names = [metadata["object_names"][index] for index in ids]
    if not len(ids):
        scene_issues.append("missing_active_object_trace")
        return dict(scene_issues=scene_issues, episode_issues={}, evidence=evidence, cues=cues)

    corners = h5["object_obb_corners_w"][frames][:, ids].astype(float)
    centers = h5["object_obb_center_w"][frames][:, ids].astype(float)
    reset = h5["object_initial_obb_center_w"][frames][:, ids].astype(float)
    reset += h5["env_origin_w"][frames][:, None, :]
    link = h5["object_link_pose_w"][frames][:, ids]
    rotation = h5["object_obb_rotation_w"][frames][:, ids].astype(float)
    velocity = h5["object_com_velocity_w"][frames][:, ids]
    shelf = h5["shelf_pose_w"][frames].astype(float)
    valid = h5["object_obb_valid"][frames][:, ids]
    tactile = h5["tactile_contact"][frames].any(axis=1)
    native_reasons = h5["task_failure_reasons"][frames]
    reason_names = metadata["failure_reason_names"]
    drop = native_reasons[:, reason_names.index("object_drop")]
    native_invalid = native_reasons[:, reason_names.index("invalid_state")]
    delta_t = h5["control_dt_s"][frames]

    rotation_norm = np.linalg.norm(rotation, axis=-1)
    shelf_norm = np.linalg.norm(shelf[:, 3:7], axis=-1)
    robot_valid = np.isfinite(h5["robot_joint_position"][frames]).all(axis=1) & np.isfinite(
        h5["robot_joint_velocity"][frames]
    ).all(axis=1)
    shelf_valid = np.isfinite(shelf).all(axis=-1) & (np.abs(shelf_norm - 1.0) < 0.01)
    valid &= np.isfinite(corners).all(axis=(2, 3)) & np.isfinite(centers).all(axis=-1)
    valid &= np.isfinite(reset).all(axis=-1) & np.isfinite(link).all(axis=-1) & np.isfinite(velocity).all(axis=-1)
    valid &= np.isfinite(rotation).all(axis=-1) & (np.abs(rotation_norm - 1.0) < 0.01)
    valid &= np.linalg.norm(corners.mean(axis=2) - centers, axis=-1) < 0.001
    finite_rigids = valid.all(axis=1) & robot_valid & shelf_valid
    integrity = finite_rigids & (active == active[0]).all(axis=1)

    xy_lower = corners[..., :2].min(axis=2)
    xy_upper = corners[..., :2].max(axis=2)
    contained = ((xy_lower > bounds[:, 0] + 0.001) & (xy_upper < bounds[:, 1] - 0.001)).all(axis=-1)
    floor_distance = _shelf_distances(corners, shelf, volume["shelf_top"])
    bottom = floor_distance.min(axis=-1)
    top = floor_distance.max(axis=-1)
    horizontal_drift = np.linalg.norm(centers[..., :2] - reset[..., :2], axis=-1)
    nearly_upright = 1 - 2 * np.square(rotation[..., 1:3]).sum(axis=-1) / np.maximum(rotation_norm, 1e-9) ** 2
    low = contained & valid & (bottom < -0.020) & shelf_valid[:, None]
    step_distance = np.linalg.norm(np.diff(centers, axis=0), axis=-1)
    speed = np.linalg.norm(velocity[..., :3], axis=-1)
    spin = np.linalg.norm(velocity[..., 3:], axis=-1)
    radius = np.linalg.norm(corners[:, :, 0] - centers, axis=-1)

    boundaries = np.r_[0, np.flatnonzero(episode[1:] != episode[:-1]) + 1, len(episode)]
    if len({int(episode[i]) for i in boundaries[:-1]}) != len(boundaries) - 1:
        scene_issues.append("reused_episode_identifier")
    for begin, end in zip(boundaries[:-1], boundaries[1:]):
        ep = int(episode[begin])
        interval = slice(begin, end)
        if not np.array_equal(steps[interval], np.arange(1, end - begin + 1)):
            episode_issues[ep].add("invalid_episode_frame_sequence")
        bad_trace = np.flatnonzero(~integrity[interval])
        if len(bad_trace):
            bad_frame = int(begin + bad_trace[0])
            episode_issues[ep].add("invalid_rigid_state")
            evidence.append(dict(kind="invalid_rigid_state", episode=ep, frame=bad_frame,
                                 object_names=[names[k] for k in np.flatnonzero(~valid[bad_frame])]))
        unexplained_invalid = np.flatnonzero(native_invalid[interval] & integrity[interval])
        if len(unexplained_invalid):
            cues.append(dict(kind="native_invalid_state", episode=ep, frame=int(begin + unexplained_invalid[0])))

        for obj in np.flatnonzero(low[interval].any(axis=0)):
            below = np.flatnonzero(low[interval, obj]) + begin
            fully_below = below[top[below, obj] < -0.005]
            if len(fully_below):
                frame = int(fully_below[0])
                if contained[begin:frame + 1, obj].all() and integrity[begin:frame + 1].all():
                    episode_issues[ep].add("shelf_throughfall")
                    evidence.append(dict(kind="shelf_throughfall", episode=ep, frame=frame, object=names[obj],
                                         top_below_shelf_mm=float(-top[frame, obj] * 1000)))

            frame = int(below[np.argmin(bottom[below, obj])])
            prefix = slice(begin, frame + 1)
            no_contact = not tactile[prefix].any()
            nearest = _robot_origin_distance(
                corners[prefix, obj], h5["robot_body_pose_w"][first + begin:first + frame + 1, :, :3],
            )
            cue = dict(episode=ep, frame=frame, object=names[obj], episode_step=int(steps[frame]),
                       bottom_below_shelf_mm=float(-bottom[frame, obj] * 1000),
                       top_above_shelf_mm=float(top[frame, obj] * 1000),
                       xy_drift_mm=float(horizontal_drift[prefix, obj].max() * 1000),
                       low_frames=len(below), robot_origin_distance_mm=1000 * nearest if nearest is not None else None,
                       tactile_contact=not no_contact)
            if (
                steps[frame] <= 8 and drop[frame] and link[frame, obj, 2] < 1.04
                and cue["xy_drift_mm"] <= 2.0 and nearly_upright[frame, obj] > 0.95
                and contained[prefix, obj].all() and integrity[prefix].all()
                and no_contact and nearest is not None and nearest > 0.10
            ):
                repeats[names[obj]] += 1
                episode_issues[ep].add("precontact_shelf_drop")
                evidence.append(dict(kind="precontact_shelf_drop", **cue))
            else:
                cues.append(dict(kind="contained_low_obb", **cue))

        if end - begin > 1:
            transitions = slice(begin, end - 1)
            bound = np.maximum(speed[transitions], speed[begin + 1:end])
            bound += radius[transitions] * np.maximum(spin[transitions], spin[begin + 1:end])
            distance = step_distance[transitions]
            implied = distance / np.maximum(delta_t[begin + 1:end, None], 1e-9)
            jump = (distance > 0.04) & ((distance > 0.07) | (implied > 2.0 * bound + 1.0))
            jump &= valid[transitions] & valid[begin + 1:end]
            for frame, obj in np.argwhere(jump):
                cues.append(dict(kind="large_pose_step", episode=ep, frame=int(begin + frame + 1),
                                 object=names[obj], displacement_mm=float(distance[frame, obj] * 1000),
                                 implied_speed_mps=float(implied[frame, obj])))

    if any(count >= 2 for count in repeats.values()):
        scene_issues.append("repeated_precontact_shelf_drop")
    return dict(scene_issues=scene_issues, episode_issues={key: sorted(value) for key, value in episode_issues.items()},
                evidence=evidence, cues=cues)
