"""Replay the two saved seed-42 layout sets through the Symmetric CPU vision kernels.

Run from the repository root with Isaac Lab Python and its USD bindings. For
the local Isaac Sim 5.1 extension cache, after activating env_isaaclab::

    usd=(~/.local/share/ov/data/exts/v2/omni.usd.libs-*)
    kit="$CONDA_PREFIX/lib/python3.11/site-packages/isaacsim/kit"
    export PYTHONPATH="${usd[0]}" LD_LIBRARY_PATH="${usd[0]}/bin:$kit:$kit/kernel/plugins"
    export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PXR_WORK_THREAD_LIMIT=1
    python src/contact_manipulation_symmetric/tests/capture_initial_space_views.py

Only the first-hit camera-Z image, intrinsics and camera pose are passed to
the detector. Generation number and role mask (0 miss, 1 Target, 2 Blocker,
3 neighbor) are retained separately in the archive for checking the capture.
"""

import argparse
import json
import math
import os
from pathlib import Path

import numpy as np
import torch
import warp as wp

from test_mdp import GeometricVisionTests as Rays, NativeGeometrySharingTests as Geometry


BASE = Path(__file__).resolve().parents[3] / "outputs/contact_manipulation_symmetric"
SOURCES = {
    "sparse": "balanced_layout_seed42_20261214",
    "dense": "balanced_layout_max15_seed42_20261214",
}


def asset_path(name):
    override = os.getenv(f"CONTACT_MANIPULATION_{name.upper()}_USD_PATH")
    if override:
        return Path(override)
    # Same local USD copies used for the archived top-view renders.
    if name.startswith("ycb_"):
        prefix = {"003": "8b2404", "004": "a25818", "005": "c8508e", "006": "189434"}[name[4:7]]
        files = list((Path.home() / ".cache/ov/client/omniverse").glob(prefix + "*.usd"))
        if len(files) != 1:
            raise FileNotFoundError(f"Set CONTACT_MANIPULATION_{name.upper()}_USD_PATH to a local USD.")
        return files[0]
    path = {
        "cup_1": "Collected_Cup_1/Cup_1.usd", "cup_2": "Collected_Cup_4/Cup_4.usd",
        "mug_1": "Collected_Mug_2/Mug_2.usd", "mug_2": "Collected_Mug_3/Mug_3.usd",
        "can_1": "Can_6/Can_6.usd", "bottle_1": "Bottle_6/Bottle_6.usd",
    }[name]
    return Path.home() / "Downloads/Shelf_USD/Objects" / path


def visual_mesh(name):
    stage = Geometry.Usd.Stage.Open(str(asset_path(name)))
    root = stage.GetDefaultPrim()
    # The saved root already replaces the asset's authored root transformation.
    vertices, faces = Geometry.visual_triangles(root, np.eye(4), reference_frame=root)
    mesh = wp.Mesh(points=wp.array(vertices, dtype=wp.vec3, device="cpu"),
                   indices=wp.array(faces.flatten(), dtype=wp.int32, device="cpu"))
    return mesh, np.stack((vertices.min(0), vertices.max(0)))


def root_pose(obj):
    # Rz(layout yaw) @ Rx(-90 degrees) for YCB, Rz alone for the shelf assets.
    c, s = math.cos(obj["yaw"] / 2), math.sin(obj["yaw"] / 2)
    quat = (np.array([c, -c, -s, s]) * math.sqrt(.5) if obj["asset"].startswith("ycb_")
            else (c, 0., 0., s))
    return [*obj["root"], *quat]


def capture(layout, meshes, path):
    scenes = layout["scenes"]
    pool = {obj["id"]: obj["asset"] for scene in scenes for obj in scene["objects"]}
    ids = sorted(pool)
    index = {asset_id: slot for slot, asset_id in enumerate(ids)}
    for name in sorted(set(pool.values()) - meshes.keys()):
        meshes[name] = visual_mesh(name)
    sensor = Rays.module.InitialVisionSensor.__new__(Rays.module.InitialVisionSensor)
    sensor.cfg = Rays.module.InitialVisionCfg()
    sensor.mesh_ids = wp.array([meshes[pool[i]][0].id for i in ids], dtype=wp.uint64, device="cpu")
    sensor.mesh_bounds = wp.array(np.stack([meshes[pool[i]][1] for i in ids]), dtype=wp.vec3, device="cpu")
    n, slots = len(scenes), max(len(s["objects"]) for s in scenes)
    poses = torch.zeros(n, len(ids), 7, dtype=torch.float32)
    active = torch.full((n, slots), -1, dtype=torch.int32)
    roles = torch.full((n, 2), -1, dtype=torch.int32)
    camera = torch.empty(n, 7, dtype=torch.float32)
    # layout_generator.py places this camera 0.75 m beyond the 15 mm inset,
    # facing the Target at its sampled lateral offset dy, 180 mm above the shelf.
    eye_x = layout["bounds"][1] - .015 + .75
    for row, scene in enumerate(scenes):
        for slot, obj in enumerate(sorted(scene["objects"], key=lambda obj: obj["id"])):
            i = index[obj["id"]]
            if pool[obj["id"]] != obj["asset"]:
                raise ValueError("Inconsistent visual mesh for a saved pool ID.")
            active[row, slot] = i
            poses[row, i] = torch.tensor(root_pose(obj), dtype=poses.dtype)
            if obj["role"] == "target":
                roles[row, 0] = i
                camera[row] = torch.tensor([eye_x, obj["center_xy"][1], layout["top"] + .18,
                                            .5, -.5, -.5, .5])
            elif obj["role"] == "blocker":
                roles[row, 1] = i
    if (roles < 0).any():
        raise ValueError("Each view needs a Target and Blocker.")
    depth, labels = sensor._trace(poses, active, camera[:, :3], camera[:, 3:], roles, observation_only=True)
    role = torch.where(labels < 0, 0, 3).to(torch.uint8)
    role[labels == roles[:, :1]] = 1
    role[labels == roles[:, 1:]] = 2
    if not torch.isfinite(depth).all() or not torch.equal(depth == 2.5, role == 0):
        raise ValueError("Invalid depth or miss label.")
    shape = (n, sensor.cfg.observation_ray_height, sensor.cfg.observation_ray_width)
    intrinsics = sensor._observation_grid("cpu")[2]
    np.savez_compressed(path, scene=np.asarray([s["generation"] for s in scenes], dtype=np.int32),
                        camera_pose=camera.numpy(), intrinsics=intrinsics.numpy(),
                        depth=depth.numpy().reshape(shape), role_mask=role.numpy().reshape(shape))
    print(path, shape, "minimum visible pixels per role", [(role == k).sum(1).min().item() for k in (1, 2)])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=BASE)
    parser.add_argument("--output", type=Path, default=BASE / "initial_free_space_20261214")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    Geometry.setUpClass()
    Rays.setUpClass()
    try:
        meshes = {}
        for name, archive in SOURCES.items():
            capture(json.loads((args.source / archive / "scenes.json").read_text()), meshes,
                    args.output / f"{name}_vision.npz")
    finally:
        Rays.tearDownClass()


if __name__ == "__main__":
    main()
