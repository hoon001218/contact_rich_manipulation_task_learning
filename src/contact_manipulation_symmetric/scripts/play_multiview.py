"""Record five synchronized videos per shared scene and one frame-aligned telemetry file."""

import argparse
from collections.abc import Callable
from importlib.metadata import version
import json
import os
from pathlib import Path
import sys
import time
import traceback

PACKAGE_ROOT = Path(__file__).resolve().parents[1]
ISAACLAB_ROOT = Path(os.environ.get("ISAACLAB_PATH", PACKAGE_ROOT.parents[1] / "IsaacLab")).expanduser().resolve()
sys.path[:0] = [str(PACKAGE_ROOT), *(str(ISAACLAB_ROOT / "source" / name)
                  for name in ("isaaclab", "isaaclab_tasks", "isaaclab_rl")),
               str(ISAACLAB_ROOT / "scripts/reinforcement_learning/rsl_rl")]
if not (ISAACLAB_ROOT / "scripts/reinforcement_learning/rsl_rl/cli_args.py").is_file():
    raise FileNotFoundError(f"Isaac Lab checkout not found: {ISAACLAB_ROOT}. Set ISAACLAB_PATH.")

from isaaclab.app import AppLauncher
import cli_args

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--task", default="Isaac-Contact-Manipulation-Symmetric-UR5e-v0")
parser.add_argument("--agent", default="rsl_rl_cfg_entry_point")
parser.add_argument("--setup", type=int, choices=range(1, 7),
                    help="1 delayed time cost, 2 early, 3 plain MLP, 4 no F/T, 5 no tactile, 6 neither sensor. "
                         "Restore the saved setup automatically when omitted on a numbered checkpoint.")
parser.add_argument("--local_asset", action="store_true", help="Load scene assets from the repository's USD directory.")
parser.add_argument("--armature", action=argparse.BooleanOptionalAction, default=True,
                    help="Use UR5e armature without hand_velocity termination (default). "
                         "--no-armature restores zero armature and speed termination.")
parser.add_argument("--seed", type=int, default=None)
parser.add_argument("--start-scene", type=int, help="First zero-based shared layout index to record for the seed.")
length = parser.add_mutually_exclusive_group()
length.add_argument("--num-scenes", type=int, default=1, help="Number of shared scenes to save in separate folders.")
length.add_argument("--max-steps", type=int, help="Stop after this many policy steps.")
parser.add_argument("--output-dir", type=Path, help="Destination for the five videos and telemetry.")
parser.add_argument("--resolution", type=int, nargs=2, metavar=("WIDTH", "HEIGHT"),
                    help="Video resolution per camera (default: viewer resolution).")
parser.add_argument("--zoom", type=float, default=1.7, help="Focal-length multiplier for the close-up views.")
cli_args.add_rsl_rl_args(parser)
AppLauncher.add_app_launcher_args(parser)
args_cli, hydra_args = parser.parse_known_args()
if args_cli.num_scenes <= 0 or (args_cli.max_steps is not None and args_cli.max_steps <= 0):
    parser.error("Scene and step counts must be positive.")
if args_cli.start_scene is not None and args_cli.start_scene < 0:
    parser.error("Start scene must be nonnegative.")
if args_cli.resolution is not None and any(value <= 0 or value % 2 for value in args_cli.resolution):
    parser.error("Video width and height must be positive even integers.")
if not 1.0 < args_cli.zoom < float("inf"):
    parser.error("Zoom must be a finite multiplier greater than 1.")
installed_version = version("rsl-rl-lib")
if int(installed_version.split(".")[0]) < 5:
    parser.error("This project's separate graph actor/critic requires RSL-RL >= 5.0.")

args_cli.enable_cameras = True
sys.argv = [sys.argv[0], *hydra_args]
simulation_app = AppLauncher(args_cli).app

import gymnasium as gym
import h5py
import numpy as np
import torch
from rsl_rl.runners import OnPolicyRunner
from isaaclab.managers import DatasetExportMode, RecorderManagerBaseCfg, RecorderTerm, RecorderTermCfg
from isaaclab.utils import configclass
from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper, handle_deprecated_rsl_rl_cfg
from isaaclab_tasks.utils import get_checkpoint_path
from isaaclab_tasks.utils.hydra import hydra_task_config

import contact_manipulation_symmetric  # Register the task after AppLauncher.
from contact_manipulation_symmetric.armature import configure_armature, verify_armature
from contact_manipulation_symmetric.config.ur5e.agents.ppo import load_checkpoint, prepare_inference_checkpoint
from contact_manipulation_symmetric.mdp.curriculums import prepare_playback_layout
from multiview_cameras import MultiViewCameras
from multiview_state import capture_state, state_metadata

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
torch.backends.cudnn.deterministic = False
torch.backends.cudnn.benchmark = False


class PreResetCapture(RecorderTerm):
    def record_post_step(self):
        # Isaac Lab calls this after reward and termination evaluation, before auto-reset.
        self.cfg.callback(self._env)
        return None, None


@configclass
class CaptureTermCfg(RecorderTermCfg):
    class_type: type = PreResetCapture
    callback: Callable | None = None


@configclass
class PlaybackRecordersCfg(RecorderManagerBaseCfg):
    capture: CaptureTermCfg = CaptureTermCfg()


class TelemetryWriter:
    """Write matching camera samples to resizable, chunked HDF5 datasets."""

    chunk_size = 32

    def __init__(self, handle):
        self.handle = handle
        self.datasets = {}
        self.frames = []
        self.count = 0

    def append(self, frame):
        if not self.datasets:
            for name, value in frame.items():
                shape = value.shape
                self.datasets[name] = self.handle.create_dataset(
                    name, shape=(0, *shape), maxshape=(None, *shape),
                    chunks=(self.chunk_size, *shape), dtype=value.dtype, compression="lzf",
                )
        self.frames.append(frame)
        if len(self.frames) == self.chunk_size:
            self.flush()

    def flush(self):
        if not self.frames:
            return
        end = self.count + len(self.frames)
        for name, dataset in self.datasets.items():
            dataset.resize(end, axis=0)
            dataset[self.count:end] = np.stack([frame[name] for frame in self.frames])
        self.handle.flush()
        self.count = end
        self.frames.clear()


@hydra_task_config(args_cli.task, args_cli.agent)
def main(env_cfg, agent_cfg):
    if args_cli.local_asset:
        from contact_manipulation_symmetric.config.ur5e.scene import use_local_assets
        use_local_assets(env_cfg.scene)
    agent_cfg = cli_args.update_rsl_rl_cfg(agent_cfg, args_cli)
    agent_cfg = handle_deprecated_rsl_rl_cfg(agent_cfg, installed_version)
    # Each recording keeps one layout across retries for the full scene window.
    env_cfg.independent_scene_resets = False
    env_cfg.record_task_diagnostics = True
    env_cfg.curriculum.scene_object_count = None
    env_cfg.spawn_object_count_range = None
    env_cfg.scene_object_curriculum_start_iteration = None
    env_cfg.scene.num_envs = 1
    env_cfg.seed = agent_cfg.seed
    if args_cli.start_scene is not None:
        env_cfg.initial_scene_index = args_cli.start_scene
    if args_cli.device is not None:
        env_cfg.sim.device = args_cli.device
    agent_cfg.device = env_cfg.sim.device
    log_root = Path("logs/rsl_rl", agent_cfg.experiment_name).resolve()
    if args_cli.checkpoint:
        checkpoint = Path(args_cli.checkpoint).expanduser().resolve()
    else:
        checkpoint = Path(get_checkpoint_path(str(log_root), agent_cfg.load_run, agent_cfg.load_checkpoint))
    if not checkpoint.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint}")
    saved_checkpoint = prepare_inference_checkpoint(agent_cfg, checkpoint, env_cfg=env_cfg, setup=args_cli.setup)
    prepare_playback_layout(env_cfg, agent_cfg, saved_checkpoint)
    if args_cli.armature:
        configure_armature(env_cfg)
    print(f"[INFO] Scene frame: {env_cfg.scene_frame}, fingertip poses: {env_cfg.observe_fingertip_poses}, "
          f"robot samples: {env_cfg.robot_history_steps}, "
          f"layout: {env_cfg.scene_layout_mode}, warm-up: {env_cfg.layout_warmup}, "
          f"count ramp progress: {env_cfg.layout_background_progress:.3f}", flush=True)

    out_dir = args_cli.output_dir or (checkpoint.parent / "videos/multiview" / f"{checkpoint.stem}-{time.time_ns()}")
    out_dir = out_dir.expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=False)
    env_cfg.log_dir = str(out_dir)

    frame_index = 0
    episode_index = 0
    action = None

    def save_metadata():
        temporary_path = metadata_path.with_suffix(".json.tmp")
        temporary_path.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
        temporary_path.replace(metadata_path)

    def capture_transition(raw_env):
        nonlocal frame_index, episode_index
        frame = capture_state(raw_env, action)
        scene_step = raw_env.common_step_counter - raw_env._episode_reset.scene_start_step
        frame["frame_index"] = np.asarray(frame_index, dtype=np.int64)
        frame["episode_index"] = np.asarray(episode_index, dtype=np.int64)
        frame["scene_step"] = np.asarray(scene_step, dtype=np.int64)
        frame["scene_frame_index"] = np.asarray(scene_step - 1, dtype=np.int64)
        boxes = {}
        for role in ("target", "blocker"):
            indices = np.flatnonzero(frame[f"object_{role}"] & frame["object_obb_valid"])
            if indices.size == 1:
                boxes[role] = frame["object_obb_corners_w"][indices[0]]
        if cameras.capture(int(frame["scene_generation"]), boxes) != frame_index:
            raise RuntimeError("Video and telemetry frame indices diverged.")
        telemetry.append(frame)
        frame_index += 1
        if bool(frame["terminated"] | frame["truncated"]):
            episode_index += 1
        if scene_step == raw_env.max_episode_length:
            telemetry.flush()
            cameras.finish_scene()
            metadata["recorded_frames"] = frame_index
            metadata["cameras"] = cameras.metadata
            save_metadata()

    env_cfg.recorders = PlaybackRecordersCfg(dataset_export_mode=DatasetExportMode.EXPORT_NONE)
    env_cfg.recorders.capture.callback = capture_transition
    env = gym.make(args_cli.task, cfg=env_cfg)
    try:
        if args_cli.armature:
            verify_armature(env.unwrapped)
        env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
        runner = OnPolicyRunner(env, agent_cfg.to_dict(), log_dir=None, device=agent_cfg.device)
        load_checkpoint(runner, checkpoint, inference=True, checkpoint=saved_checkpoint)
        policy = runner.get_inference_policy(device=env.unwrapped.device)
        obs = env.get_observations()
        raw_env = env.unwrapped
        # Keep the simulator's initialized render clock. Skip the automatic in-step
        # render so the recorder can render once at the pre-reset capture point.
        raw_env.cfg.sim.render_interval = 2**31 - 1
        dt = raw_env.step_dt
        start_scene = raw_env._episode_reset.scene_generation
        limit = args_cli.max_steps or args_cli.num_scenes * raw_env.max_episode_length
        resolution = tuple(args_cli.resolution or env_cfg.viewer.resolution)

        metadata = {
            "checkpoint": str(checkpoint), "iteration": runner.current_learning_iteration, "setup": env_cfg.setup,
            "armature": env_cfg.scene.robot.actuators["arm"].armature,
            "scene_frame": env_cfg.scene_frame,
            "observe_fingertip_poses": env_cfg.observe_fingertip_poses,
            "robot_history_steps": env_cfg.robot_history_steps,
            "scene_layout_mode": env_cfg.scene_layout_mode,
            "independent_scene_resets": env_cfg.independent_scene_resets,
            "dynamic_parking": env_cfg.dynamic_parking,
            "layout_warmup": env_cfg.layout_warmup,
            "layout_probabilities": env_cfg.layout_probabilities,
            "layout_initial_neighbor_range": env_cfg.layout_initial_neighbor_range if env_cfg.scene_layout_mode == "main" else None,
            "layout_background_progress": env_cfg.layout_background_progress,
            "seed": raw_env.cfg.seed, "start_scene": start_scene, "step_dt_s": dt, "video_fps": 1.0 / dt,
            "steps_per_scene": raw_env.max_episode_length, "requested_frames": limit,
            "frame_clock": "Recorded after each policy step, before any reset. frame_index is the global HDF5 row; "
                           "scene_frame_index is the zero-based video frame in the scene folder.",
            "telemetry": state_metadata(raw_env), "complete": False,
        }
        metadata_path = out_dir / "metadata.json"
        cameras = None
        print(f"[INFO] Recording {limit} policy steps starting at scene {start_scene:04d} in {out_dir}", flush=True)
        try:
            with (h5py.File(out_dir / "telemetry.h5", "w") as handle,
                  MultiViewCameras(raw_env, out_dir, 1.0 / dt, resolution, args_cli.zoom) as cameras):
                telemetry = TelemetryWriter(handle)
                metadata["cameras"] = cameras.metadata
                save_metadata()
                cameras.warmup()
                try:
                    while simulation_app.is_running() and frame_index < limit:
                        expected_frames = frame_index + 1
                        with torch.inference_mode():
                            action = policy(obs)
                            obs, _, dones, _ = env.step(action)
                            policy.reset(dones)
                        if frame_index != expected_frames:
                            raise RuntimeError("A policy step did not produce exactly one synchronized frame.")
                        if frame_index % raw_env.max_episode_length == 0:
                            print(f"[INFO] Recorded {frame_index}/{limit} frames", flush=True)
                finally:
                    telemetry.flush()
            metadata["complete"] = frame_index == limit
        finally:
            if cameras is not None:
                metadata["cameras"] = cameras.metadata
            metadata["recorded_frames"] = frame_index
            save_metadata()
        print(f"[INFO] Saved {frame_index} synchronized frames in {out_dir}", flush=True)
    finally:
        env.close()


if __name__ == "__main__":
    try:
        main()
    except Exception:
        traceback.print_exc()
        import omni.kit.app
        omni.kit.app.get_app().post_quit(1)
        raise
    finally:
        simulation_app.close()
