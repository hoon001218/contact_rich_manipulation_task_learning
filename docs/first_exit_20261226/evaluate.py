"""Evaluate the Base policies on frozen v1 layouts without rendering or PPO updates."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys
import time
import traceback
from importlib.metadata import version

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
PLAN = ROOT / "docs/ablation_scene_plan_20261224"
ASSETS = PLAN / "v1"
LAB = ROOT / "IsaacLab"
CKPT = ROOT / "test_logs/base_computer/contact_manipulation_symmetric/2026-12-23_03-23-51/model_17600.pt"
sys.path[:0] = [str(ROOT / "src/contact_manipulation_symmetric"), str(PLAN),
                *(str(LAB / "source" / n) for n in ("isaaclab","isaaclab_rl","isaaclab_tasks"))]
from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--base-8700", action="store_true",
                    help="Dec 25 armature policy with record progress and no velocity termination.")
parser.add_argument("--num_envs", type=int, default=1080)
parser.add_argument("--output", type=Path, default=ROOT / "outputs/first_exit_20261226")
parser.add_argument("--smoke", action="store_true", help="Short dev-only pilot")
parser.add_argument("--rounds", type=int, help="Number of 8 s windows including saved ones (Base 8700 defaults to 1, Base 17600 to 3)")
parser.add_argument("--monitor-after", type=int, help="Check consecutive non-overlapping blocks starting after this round")
parser.add_argument("--monitor-block-size", type=int, default=5, help="Rounds in each block for the low gain check")
parser.add_argument("--monitor-min-pp", type=float, default=0.5, help="Stop after two successive blocks each gaining less than this many percentage points of the full benchmark")
parser.add_argument("--baseline-csv", type=Path, help="Freeze the group for a first-exit target using an earlier per_scene.csv")
parser.add_argument("--min-clearance", type=float, default=0.0, help="Minimum baseline clearance percentage for the monitored group")
parser.add_argument("--new-exits", type=int, help="Stop after the first full round reaching this many new exits in the monitored group")
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
if args.base_8700:
    CKPT = CKPT.parents[1] / "2026-12-25_22-03-57" / "model_8700.pt"
    if args.output.resolve() == (ROOT / "outputs/first_exit_20261226").resolve():
        parser.error("Use a separate --output directory for Base 8700")
if args.rounds is None:
    args.rounds = 1 if args.base_8700 else 3
if args.rounds < 1:
    parser.error("--rounds must be positive")
if args.monitor_after is not None and not 0 <= args.monitor_after < args.rounds:
    parser.error("--monitor-after must be nonnegative and smaller than --rounds")
if (args.baseline_csv is None) != (args.new_exits is None):
    parser.error("--baseline-csv and --new-exits must be used together")
if args.new_exits is not None and args.new_exits <= 0:
    parser.error("--new-exits must be positive")
if args.monitor_block_size < 1 or not 0 < args.monitor_min_pp <= 100:
    parser.error("Use a positive block size and a threshold in (0,100]")
if not 0 <= args.min_clearance < 100 or (args.min_clearance and args.baseline_csv is None):
    parser.error("--min-clearance requires a baseline and must be in [0, 100)")
args.output = args.output.resolve()
args.output.mkdir(parents=True, exist_ok=True)
app = AppLauncher(args).app

import h5py
import numpy as np
import torch
import gymnasium as gym
from isaaclab.utils.math import quat_apply, quat_conjugate
from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper, handle_deprecated_rsl_rl_cfg
from isaaclab_tasks.utils.parse_cfg import load_cfg_from_registry
from rsl_rl.runners import OnPolicyRunner
import contact_manipulation_symmetric
from contact_manipulation_symmetric.armature import ARMATURE, configure_armature, verify_armature
from contact_manipulation_symmetric.config.ur5e.agents.ppo import load_checkpoint, prepare_inference_checkpoint
from contact_manipulation_symmetric.config.ur5e.scene import use_local_assets
from contact_manipulation_symmetric.mdp import events
from contact_manipulation_symmetric.mdp.rewards import _current_blocker_contacts
from contact_manipulation_symmetric.mdp.materials import SceneFrictionRandomization
from contact_manipulation_symmetric.mdp.curriculums import prepare_playback_layout
from build_scenes import read_layout

TASK = "Isaac-Contact-Manipulation-Symmetric-UR5e-v0"
SEED = 2886
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
torch.backends.cudnn.deterministic = False
torch.backends.cudnn.benchmark = False


def array(t):
    return t.detach().cpu().numpy().copy()


def log(*args):
    print(time.strftime("%H:%M:%S"), *args, flush=True)


class Frozen:
    """Evaluation-only adapters. Preserve the native camera, IK, placement commit and sensors."""
    def __init__(self):
        with h5py.File(ASSETS / "layouts.h5", "r") as f:
            self.data = {k: v[:] for k,v in f.items()}
        self.names = self.data["scene_id"].astype(str)
        with (ASSETS / "manifest.csv").open() as f:
            self.rows = list(csv.DictReader(f))
        assert all(row["scene_id"] == self.names[i] and int(row["row_index"]) == i
                   for i, row in enumerate(self.rows))
        self.original = events._build_episode_batch
        events._build_episode_batch = self.build
        events._sample_independent_layouts = self.layouts
        owner = self
        def friction(term, env, env_ids):
            owner.friction(term, env, env_ids)
        SceneFrictionRandomization._randomize_active = friction
        self.select(np.arange(args.num_envs) % 540 + 3240, 1)

    def select(self, rows, period):
        self.rows_idx = np.resize(np.asarray(rows), args.num_envs)
        self.samples = [read_layout(self.data, int(i)) for i in self.rows_idx]
        self.period = period
        self.counters = np.zeros(args.num_envs, dtype=np.int64)
        self.initialized = False
        self.starts = []
        self.frame = 0

    def build(self, env, runtime, ids, **kw):
        self.selected = array(ids)
        result = self.original(env, runtime, ids, **kw)
        self.counters[self.selected] += 1
        return result

    def layouts(self, env, runtime, seeds, roles):
        # Each layout/round/retry has an independent, deterministic IK seed.
        seeds[:] = [events._episode_seed(SEED, int(self.rows_idx[i]),
                    400 * (self.period - 1) + int(self.counters[i])) for i in self.selected]
        return [self.samples[i] for i in self.selected]

    def friction(self, term, env, ids):
        # No new material draws on retries. Each row always restores the same rigid bodies.
        selected = self.selected
        joint = env.scene["robot"].data.joint_pos[ids]
        self.starts.append((self.frame, selected.copy(), array(env._episode_reset.episode_seeds[ids]), array(joint)))
        if self.initialized:
            return
        assert np.array_equal(selected, np.arange(env.num_envs))
        obj = env.task_scene_data.object_ids.cpu()
        assert np.array_equal(obj.numpy(), self.data["pool_ids"][self.rows_idx])
        r, s = torch.where(obj >= 0)
        vid = obj[r,s] * env.num_envs + r
        coeff = torch.from_numpy(self.data["material"][self.rows_idx])[r,s]
        view = term.asset.root_physx_view
        buf = view.get_material_properties()
        buf[vid] = coeff[:,None,:]
        view.set_material_properties(buf, vid)
        self.vid, self.coeff, self.view = vid, coeff, view
        self.initialized = True

    def verify_material(self):
        props = self.view.get_material_properties()[self.vid]
        exists = props[:,:,:2].abs().sum(-1) > 0
        assert exists[:,0].all()
        torch.testing.assert_close(props[exists], self.coeff[:,None,:].expand_as(props)[exists], atol=1e-6, rtol=0)

    def verify(self, raw):
        st = raw._contact_mdp
        ids = self.rows_idx
        self.verify_material()
        active = array(st.active)
        np.testing.assert_array_equal(active, self.data["pool_ids"][ids] >= 0)
        assert st.target[:,0].all() and st.blocker[:,1].all()
        origin = array(raw.scene.env_origins)
        region = array(st.access_region)
        np.testing.assert_allclose(region, self.data["access_region"][ids], atol=2e-6, rtol=0)
        obj = st.bindings.objects
        names = obj.object_names
        for j,i in enumerate(ids):
            for slot,key in enumerate(("target","blocker")):
                assert names[self.data['pool_ids'][i,slot]].split('_copy')[0] == self.rows[i][key]
        xy = array(st.initial_center)[:,:,:2]
        np.testing.assert_allclose(xy[active], self.data["pose_xy_zroot_yaw"][ids,:,:2][active], atol=1e-5, rtol=0)
        r, s = np.where(active)
        pose = array(obj.data.object_link_pose_w)[r, self.data["pool_ids"][ids][r,s]]
        pose[:,:3] -= origin[r]
        camera = array(raw._episode_reset.camera_pose)
        camera[:,:3] -= origin
        diff = []
        for measured, target in ((pose,self.data["root_state"][ids][r,s,:7]),(camera,self.data["camera_pose"][ids])):
            diff.append(float(np.max(abs(measured[:,:3]-target[:,:3]))))
            np.testing.assert_allclose(measured[:,:3], target[:,:3], atol=1e-5, rtol=0)
            np.testing.assert_allclose(np.abs((measured[:,3:]*target[:,3:]).sum(1)), 1., atol=2e-6, rtol=0)
        assert torch.isfinite(st.initial_blocker_overlap).all() and (st.initial_blocker_overlap>0).all()
        log("Matched layout, roles, materials, camera, access. Max position error m", diff)
        return dict(region=region, active=active, initial=array(st.initial_center),
                    initial_overlap=array(st.initial_blocker_overlap), camera=camera, pose_error_m=diff,
                    ids=self.data["pool_ids"][ids], joints=array(raw.scene["robot"].data.joint_pos))

    def reset(self, env, rows, period):
        self.select(rows, period)
        obs, _ = env.reset()
        return obs


class Recorder:
    def __init__(self, raw):
        raw._tensorboard_sensor_monitor = self
        self.raw = raw
        self.original = raw.reward_manager.compute
        raw.reward_manager.compute = self.capture
        self.terms = list(raw.termination_manager.active_terms)
        self.frames = []
        self.last = None

    def record(self, batch):
        self.last = batch

    def capture(self, *a, **kw):
        reward = self.original(*a, **kw)
        env = self.raw
        st = env._contact_mdp
        b = self.last
        self.last = None
        corners = b.corners[:,1]
        low = corners[:,:,:2].amin(1)
        high = corners[:,:,:2].amax(1)
        origin = b.shelf_pose[:,:3] - env.scene.env_origins
        rel = quat_apply(quat_conjugate(b.shelf_pose[:,None,3:]).expand(-1,8,-1), corners-origin[:,None])
        height = rel[:,:,2].amin(1) - st.shelf_top
        touch,_ = _current_blocker_contacts(env,st.cfg.tactile_threshold)
        terms = torch.stack([env.termination_manager.get_term(k) for k in self.terms], 1)
        record = dict(centers=b.center, corners=corners, height=height,
                      bounds=torch.stack((low[:,0], high[:,0], low[:,1], high[:,1]),1),
                      pads=touch.sum(-1).byte(), thumb=touch[:,1:5].sum(-1).byte(), gate=st.wrap_factor>0,
                      overlap=st.blocker_overlap, enclosure=st.enclosure_value, done=env.reset_buf.bool(),
                      term=terms.bool(), goal=st.success, valid=b.state_valid)
        self.frames.append({k:v.clone() for k,v in record.items()})
        return reward

    def flush(self):
        out = {k:array(torch.stack([x[k] for x in self.frames])) for k in self.frames[0]}
        self.frames.clear()
        assert np.isfinite(out["centers"]).all() and np.isfinite(out["overlap"]).all()
        assert np.array_equal(out["term"].any(2), out["done"])
        return out


def evaluate(env, policy, frozen, rec, rows, period, path):
    raw = env.unwrapped
    start = time.monotonic()
    log("BEGIN",path, "scenes",len(rows))
    # Separate 200ms zero-command stability check. Restore the original state and seed afterwards.
    if period == 1:
        obs = frozen.reset(env,rows,period)
        checks = frozen.verify(raw)
        zeros = torch.zeros((raw.num_envs, env.num_actions),device=raw.device)
        for k in range(10):
            frozen.frame = k + 1
            env.step(zeros)
        qc = rec.flush()
        active = checks["active"]
        dist = np.linalg.norm(qc["centers"] - checks["initial"][None],axis=-1)
        displacement = np.where(active[None],dist,0).max((0,2))
        log("QC", "max mm",displacement.max()*1000, "done",qc["done"].any(0).sum(),
            "touch", (qc["pads"]>0).any(0).sum())
    obs = frozen.reset(env,rows,period)
    initial = frozen.verify(raw)
    n = len(rows)
    data = {k:v[:n] for k,v in initial.items() if k!="pose_error_m"}
    data.update(scene_id=frozen.names[rows],term_names=np.asarray(rec.terms),max_errors_m=initial["pose_error_m"],
                observation=array(obs["policy"])[:n], dt=raw.step_dt)
    if period == 1:
        data.update(qc_displacement=displacement[:n], qc_done=qc["done"].any(0)[:n],qc_pads=qc["pads"].max(0)[:n],
                    qc_same_start=np.max(abs(checks["joints"]-initial["joints"]),axis=1)[:n])
    policy.reset()
    for k in range(50 if args.smoke else 400):
        frozen.frame = k + 1
        actions=policy(obs)
        obs,_,dones,_=env.step(actions)
        policy.reset(dones)
        if (k+1)%100==0:
            log(path.name, "step", k+1, "elapsed",round(time.monotonic()-start,1))
    frozen.verify_material()
    assert np.array_equal(array(raw.task_scene_data.object_ids),frozen.data["pool_ids"][frozen.rows_idx])
    for k,v in rec.flush().items():
        data[k]=v[:,:n]
    assert (data["overlap"]>=0).all()
    assert np.all(data["valid"])
    # Save exact IK start and seed for every reset for subsequent pairing.
    starts = frozen.starts
    a = np.concatenate([np.column_stack((s[1],np.full(len(s[1]),s[0]),s[2])) for s in starts])
    keep = (a[:,0]<n) & (a[:,1]<len(data["done"]))
    data.update(start_row_step_seed=a[keep],start_positions=np.concatenate([s[3] for s in starts])[keep])
    tmp = path.with_suffix(".tmp")
    with tmp.open("wb") as f:
        np.savez(f,**data)
    tmp.replace(path)
    log("SAVED",path,"success", (data["overlap"]==0).any(0).sum(),"/",n, "elapsed",round(time.monotonic()-start,2))


def main(capture_only=None):
    cfg = load_cfg_from_registry(TASK,"env_cfg_entry_point")
    agent = load_cfg_from_registry(TASK,"rsl_rl_cfg_entry_point")
    agent = handle_deprecated_rsl_rl_cfg(agent,version("rsl-rl-lib"))
    use_local_assets(cfg.scene)
    cfg.scene.num_envs = args.num_envs
    cfg.seed=agent.seed=SEED
    cfg.log_dir=str(args.output)
    cfg.sim.render_interval=2**31-1
    cfg.sim.physx.enable_external_forces_every_iteration = not args.base_8700
    cfg.transition_cuda_graph = cfg.support_cuda_graph = cfg.robot_start_cuda_graph = not args.base_8700
    cfg.mdp.wrap_progress_records=args.base_8700
    cfg.rewards.time_penalty.weight=0.
    cfg.time_penalty_start_fraction=.5
    cfg.layout_workers=0
    agent.actor.compile_model=agent.critic.compile_model=False
    checkpoint=prepare_inference_checkpoint(agent,CKPT,env_cfg=cfg)
    assert checkpoint["iter"] == (8700 if args.base_8700 else 17600)
    assert cfg.mdp.wrap_progress_requires_thumb and not cfg.mdp.wrap_progress_thumb_or_palm
    assert cfg.robot_history_steps == 2
    if args.base_8700:
        configure_armature(cfg)
        assert cfg.scene_frame=="base" and cfg.observe_fingertip_poses
    else:
        assert cfg.terminations.hand_velocity is not None
    prepare_playback_layout(cfg,agent,checkpoint)
    cfg.layout_background_progress=1.
    frozen=Frozen()
    env=gym.make(TASK,cfg=cfg)
    try:
        env=RslRlVecEnvWrapper(env,clip_actions=agent.clip_actions)
        raw=env.unwrapped
        if args.base_8700:
            verify_armature(raw)
        assert raw.step_dt==.02 and raw.max_episode_length==400
        runner=OnPolicyRunner(env,agent.to_dict(),log_dir=None,device=agent.device)
        load_checkpoint(runner,CKPT,inference=True,checkpoint=checkpoint)
        policy=runner.get_inference_policy(device=raw.device)
        recorder=Recorder(raw)
        meta=dict(checkpoint=str(CKPT.relative_to(ROOT)),sha256=hashlib.sha256(CKPT.read_bytes()).hexdigest(),
                  layouts_sha256=hashlib.sha256((ASSETS/'layouts.h5').read_bytes()).hexdigest(),
                  num_envs=args.num_envs,dt=raw.step_dt,steps=400,seed=SEED,terms=recorder.terms,
                  torch=torch.__version__,gpu=torch.cuda.get_device_name(),
                  armature=ARMATURE if args.base_8700 else "zero",
                  external_forces=cfg.sim.physx.enable_external_forces_every_iteration)
        if args.base_8700:
            meta.update(wrap_progress_records=cfg.mdp.wrap_progress_records, history=cfg.robot_history_steps,
                        scene_frame=cfg.scene_frame, physics_dt=cfg.sim.dt, decimation=cfg.decimation,
                        time_penalty_weight=cfg.rewards.time_penalty.weight)
        log(meta)
        run_file = args.output / "run.json"
        if run_file.exists() and json.loads(run_file.read_text()) != meta:
            raise ValueError("Evaluation configuration changed. Use a different --output directory.")
        run_file.write_text(json.dumps(meta, indent=2) + "\n")
        with torch.no_grad():
            if capture_only is not None:
                capture_only(env, policy, frozen, recorder)
                return
            if args.smoke:
                evaluate(env,policy,frozen,recorder,np.arange(args.num_envs)+3240,1,args.output/"dev.npz")
                return
            candidates=np.arange(3240)
            total = len(candidates)
            if args.baseline_csv is not None:
                with args.baseline_csv.open(newline="", encoding="utf-8") as f:
                    baseline = list(csv.DictReader(f))
                if (len(baseline) != total or {r["scene_id"] for r in baseline} != set(frozen.names[candidates])
                        or any(r["success"] not in ("0", "1") for r in baseline)):
                    raise ValueError("Expected a complete baseline with matching test IDs")
                failed = [r for r in baseline if r["success"] == "0"]
                cutoffs = {int(r["rounds_observed"]) for r in failed}
                tracked = {r["scene_id"] for r in failed if float(r["best_clearance_pct"]) >= args.min_clearance}
                if len(cutoffs) != 1 or max(cutoffs) >= args.rounds or len(tracked) < args.new_exits:
                    raise ValueError("Invalid baseline cutoff or unreachable group count")
                cutoff = cutoffs.pop()
            small_blocks = 0
            for period in range(1,args.rounds+1):
                monitored = 0 if args.monitor_after is None else max(0, period - args.monitor_after)
                if monitored and (monitored - 1) % args.monitor_block_size == 0:
                    block_start = len(candidates)
                folder=args.output/f"round{period}"
                folder.mkdir(exist_ok=True)
                misses=[]
                for j in range(0,len(candidates),args.num_envs):
                    rows=candidates[j:j+args.num_envs]
                    path=folder/f"batch_{j:04d}.npz"
                    if not path.exists():
                        evaluate(env,policy,frozen,recorder,rows,period,path)
                    with np.load(path) as z:
                        assert np.array_equal(z["scene_id"],frozen.names[rows])
                        misses.extend(rows[~(z["overlap"]==0).any(0)])
                log("ROUND",period,"attempted",len(candidates),"new successes",len(candidates)-len(misses))
                candidates=np.asarray(misses,dtype=int)
                if args.baseline_csv is not None and period >= cutoff:
                    remaining = set(frozen.names[candidates])
                    if period == cutoff and remaining != {r["scene_id"] for r in failed}:
                        raise ValueError("Saved rollouts differ from baseline failures")
                    count = len(tracked - remaining)
                    log("COHORT", period, count, "of", len(tracked), "target", args.new_exits)
                    if count >= args.new_exits:
                        log("STOP new exits reached", period)
                        break
                if not len(candidates):
                    log("STOP all scenes exited", period)
                    break
                if monitored and monitored % args.monitor_block_size == 0:
                    gained = block_start - len(candidates)
                    small_blocks = small_blocks + 1 if gained * 100 < args.monitor_min_pp * total else 0
                    log("BLOCK", period - args.monitor_block_size + 1, period,
                        "gain", gained, "cumulative", total - len(candidates), "small_blocks", small_blocks)
                    if small_blocks >= 2:
                        log("STOP low marginal gains", period)
                        break
    finally:
        env.close()


if __name__=="__main__":
    try:
        main()
    except Exception:
        traceback.print_exc()
        raise
    finally:
        app.close()
