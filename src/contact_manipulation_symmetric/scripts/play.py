"""Follow Sweeping-Policy/min's native RSL-RL inference flow for the graph policy.

Use the example's checkpoint/runner/inference sequence. Keep this entry point
because stock play unconditionally exports JIT/ONNX, which the graph actor
adapter does not implement. Playback itself uses the native inference policy.
"""

import argparse
from importlib.metadata import version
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
parser.add_argument("--num_envs", type=int, default=None, help="Override the task's environment count (default: 1).")
parser.add_argument("--seed", type=int, default=-1)
parser.add_argument("--max_steps", type=int, default=None, help="Exit after this many control steps; otherwise play until closed.")
parser.add_argument("--real-time", action="store_true", help="Pace playback to simulation time when possible.")
preview = parser.add_mutually_exclusive_group()
preview.add_argument("--armature", action=argparse.BooleanOptionalAction, default=True,
                     help="Use UR5e armature without hand_velocity termination (default). "
                          "--no-armature restores zero armature and speed termination.")
preview.add_argument("--armature_preview", dest="armature_preview", action="store_const", const="proposed",
                     help="Monitor UR5e speeds with added armature and no speed termination. "
                          "Without --checkpoint or --load_run, sample a fresh policy without training.")
preview.add_argument("--zero_armature_preview", dest="armature_preview", action="store_const", const="zero",
                     help="Use the same velocity preview with zero added armature on all six UR5e joints.")
parser.add_argument("--video", action="store_true", help="Record one video and exit after --video_length steps.")
parser.add_argument("--video_length", type=int, default=300)
cli_args.add_rsl_rl_args(parser)
AppLauncher.add_app_launcher_args(parser)
args_cli, hydra_args = parser.parse_known_args()
if any(value is not None and value <= 0 for value in
       (args_cli.num_envs, args_cli.max_steps, args_cli.video_length)):
    parser.error("Environment, playback, and video step counts must be positive.")
installed_version = version("rsl-rl-lib")
if int(installed_version.split(".")[0]) < 5:
    parser.error("This project's separate graph actor/critic requires RSL-RL >= 5.0.")
if args_cli.video:
    args_cli.enable_cameras = True  # Recording only; policy perception does not render.
sys.argv = [sys.argv[0], *hydra_args]
simulation_app = AppLauncher(args_cli).app

import gymnasium as gym
import torch
from rsl_rl.runners import OnPolicyRunner
from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper, handle_deprecated_rsl_rl_cfg
from isaaclab_tasks.utils import get_checkpoint_path
from isaaclab_tasks.utils.hydra import hydra_task_config

import contact_manipulation_symmetric  # Register the local task after AppLauncher.
from contact_manipulation_symmetric.armature import configure_armature, verify_armature
from contact_manipulation_symmetric.config.ur5e.agents.ppo import load_checkpoint, prepare_inference_checkpoint
from contact_manipulation_symmetric.mdp.curriculums import prepare_playback_layout
from contact_manipulation_symmetric.setups import configure_setup

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
torch.backends.cudnn.deterministic = False
torch.backends.cudnn.benchmark = False


@hydra_task_config(args_cli.task, args_cli.agent)
def main(env_cfg, agent_cfg):
    """Load trained weights, infer deterministic actions, and let the env auto-reset."""
    if args_cli.local_asset:
        from contact_manipulation_symmetric.config.ur5e.scene import use_local_assets
        use_local_assets(env_cfg.scene)
    agent_cfg = cli_args.update_rsl_rl_cfg(agent_cfg, args_cli)
    agent_cfg = handle_deprecated_rsl_rl_cfg(agent_cfg, installed_version)
    # Playback freezes the phase at the saved iteration. Rollback uses full clutter.
    env_cfg.curriculum.scene_object_count = None
    env_cfg.spawn_object_count_range = None
    env_cfg.scene_object_curriculum_start_iteration = None
    if args_cli.num_envs is not None:
        env_cfg.scene.num_envs = args_cli.num_envs
    env_cfg.seed = agent_cfg.seed
    if args_cli.device is not None:
        env_cfg.sim.device = args_cli.device
    agent_cfg.device = env_cfg.sim.device
    if args_cli.headless and not args_cli.video:
        env_cfg.sim.render_interval = 2**31 - 1

    fresh = args_cli.armature_preview is not None and not (args_cli.checkpoint or args_cli.load_run)
    if fresh:
        from contact_manipulation_symmetric.armature_preview import prepare_exploration
        configure_setup(env_cfg, agent_cfg, args_cli.setup, preview=True)
        prepare_exploration(env_cfg, agent_cfg)
        checkpoint = None
    else:
        log_root = Path("logs/rsl_rl", agent_cfg.experiment_name).resolve()
        if args_cli.checkpoint:
            checkpoint = Path(args_cli.checkpoint).expanduser().resolve()
        else:
            checkpoint = Path(get_checkpoint_path(str(log_root), agent_cfg.load_run, agent_cfg.load_checkpoint))
        if not checkpoint.is_file():
            raise FileNotFoundError(f"Checkpoint not found: {checkpoint}")
        saved_checkpoint = prepare_inference_checkpoint(agent_cfg, checkpoint, env_cfg=env_cfg, setup=args_cli.setup)
        prepare_playback_layout(env_cfg, agent_cfg, saved_checkpoint)
        print(f"[INFO] Loading model checkpoint from: {checkpoint}", flush=True)
        env_cfg.log_dir = str(checkpoint.parent)
    monitor = None
    # Each preview configures and verifies its own armature, including the zero-inertia case.
    regular_armature = args_cli.armature and args_cli.armature_preview is None
    if regular_armature:
        configure_armature(env_cfg)
    elif args_cli.armature_preview:
        from contact_manipulation_symmetric.armature_preview import JointVelocityMonitor, configure_preview
        use_armature = args_cli.armature_preview == "proposed"
        threshold = configure_preview(env_cfg, agent_cfg, use_armature=use_armature)
    print(f"[INFO] Scene frame: {env_cfg.scene_frame}, fingertip poses: {env_cfg.observe_fingertip_poses}, "
          f"robot samples: {env_cfg.robot_history_steps}, "
          f"layout: {env_cfg.scene_layout_mode}, warm-up: {env_cfg.layout_warmup}, "
          f"count ramp progress: {env_cfg.layout_background_progress:.3f}", flush=True)

    env = gym.make(args_cli.task, cfg=env_cfg, render_mode="rgb_array" if args_cli.video else None)
    try:
        if regular_armature:
            verify_armature(env.unwrapped)
        if args_cli.video:
            env = gym.wrappers.RecordVideo(
                env, video_folder=str(checkpoint.parent / "videos/play") if checkpoint else "videos/armature_preview",
                name_prefix=f"{checkpoint.stem if checkpoint else 'initial'}-{time.time_ns()}",
                step_trigger=lambda step: step == 0,
                video_length=args_cli.video_length, disable_logger=True,
            )
        env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
        runner = OnPolicyRunner(env, agent_cfg.to_dict(), log_dir=None, device=agent_cfg.device)
        # Preserve strict model/F/T checks, but inference needs no optimizer state.
        if checkpoint is not None:
            load_checkpoint(runner, checkpoint, inference=True, checkpoint=saved_checkpoint)
        policy = runner.get_inference_policy(device=env.unwrapped.device)
        obs = env.get_observations()
        if args_cli.armature_preview:
            monitor = JointVelocityMonitor(env.unwrapped, threshold, checkpoint, use_armature=use_armature)
        if args_cli.video:
            # Initialize the RGB annotator before RecordVideo captures its first
            # frame. Render only: do not advance physics or the episode clock.
            for _ in range(3):
                env.unwrapped.render()
        dt = env.unwrapped.step_dt
        limit = args_cli.max_steps
        if args_cli.video:
            limit = args_cli.video_length if limit is None else min(limit, args_cli.video_length)
        steps = 0
        source = "initial policy with exploration" if fresh else f"iteration {runner.current_learning_iteration}"
        print(f"[INFO] Playing {source} in {env.num_envs} environments.", flush=True)
        while simulation_app.is_running() and (limit is None or steps < limit):
            if monitor is not None and not monitor.ready():
                env.unwrapped.sim.render()
                time.sleep(0.01)
                continue
            started = time.perf_counter()
            with torch.inference_mode():
                actions = policy(obs, stochastic_output=True) if fresh else policy(obs)
                obs, _, dones, extras = env.step(actions)
                policy.reset(dones)
                if monitor is not None:
                    monitor.update(extras, dones)
            steps += 1
            if args_cli.real_time or (monitor is not None and monitor.window is not None):
                period = dt / monitor.speed if monitor is not None else dt
                time.sleep(max(0.0, period - (time.perf_counter() - started)))
        print(f"[INFO] Played {steps} control steps.", flush=True)
    finally:
        if monitor is not None:
            monitor.close()
        from contact_manipulation_symmetric.placement.workers import close_reset_workers
        close_reset_workers(env)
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
