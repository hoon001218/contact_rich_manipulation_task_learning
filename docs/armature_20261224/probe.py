"""Run native train.py with pre-reset telemetry, without changing training defaults.

Run from the repository root. First argument is 'zero' or 'proposed'.
Use --seed, --local_asset, --headless, --num_envs and --max_iterations.
"""
from pathlib import Path
import sys
import os

root = Path(__file__).resolve().parent
mode = sys.argv.pop(1)
assert mode in ('zero', 'proposed')
armature = dict(shoulder_pan_joint=1.73119, shoulder_lift_joint=1.53147, elbow_joint=1.86773,
                wrist_1_joint=0.21349, wrist_2_joint=0.20968, wrist_3_joint=0.21081)
sys.path.insert(0, str(root.parents[1] / "src/contact_manipulation_symmetric/scripts"))
import train
import torch
import numpy as np
import json
from contact_manipulation_symmetric.mdp.rewards import _current_blocker_contacts

tag = f"{mode}_{train.args_cli.seed}_{train.args_cli.num_envs}"
log_root = Path(os.environ.get("ARMATURE_LOG_ROOT", "/tmp/contact_ur5e_armature_20261224")).resolve()
native_update = train.cli_args.update_rsl_rl_cfg
native_make = train.gym.make

def configure(agent, args):
    agent = native_update(agent, args)
    agent.experiment_name = str(log_root / tag)
    return agent

def make(task, *args, **kwargs):
    if task == train.args_cli.task:
        cfg = kwargs['cfg']
        assert cfg.scene.robot.actuators['arm'].armature is None
        if mode == 'proposed':
            cfg.scene.robot.actuators['arm'].armature = armature.copy()
    return native_make(task,*args,**kwargs)

class ProbeRunner(train.OnPolicyRunner):
    def learn(self, *args, **kwargs):
        raw = self.env.unwrapped
        robot = raw.scene['robot']
        assert list(robot.joint_names[:6]) == list(armature)
        expected = list(armature.values()) if mode == 'proposed' else [0.]*6
        def verify():
            a = robot.root_physx_view.get_dof_armatures().cpu().numpy()
            assert np.allclose(a[:,:6],expected) and np.allclose(a[:,6:],.0001)
            return a[0].tolist()
        n = self.cfg["num_steps_per_env"]
        terms = list(raw.termination_manager.active_terms)
        meta = dict(mode=mode,armature=verify(), seed=raw.cfg.seed, terms=terms, joints=list(armature),
                    dt=raw.step_dt, physics_dt=raw.physics_dt, rollout=n, num_envs=raw.num_envs,
                    history=raw.cfg.robot_history_steps, time_penalty=raw.cfg.curriculum.time_penalty.params,
                    contact_with_thumb=raw.cfg.mdp.wrap_progress_requires_thumb,
                    max_velocity=raw.cfg.terminations.hand_velocity.params['max_velocity'])
        print('AUDIT initial',meta,flush=True)
        (root/f'{tag}.json').write_text(json.dumps(meta,indent=2)+'\n')
        initial = dict(q=robot.data.joint_pos.clone(), dq=robot.data.joint_vel.clone(),
                       objects=raw.scene['object_collection'].data.object_link_pose_w.clone(),
                       obs=self.env.get_observations()['policy'].clone())
        original = raw.reward_manager.compute
        trace = []
        def record(*aa,**kk):
            reward = original(*aa,**kk)
            touch,_ = _current_blocker_contacts(raw, raw.cfg.mdp.tactile_threshold)
            trace.append(torch.cat([robot.data.joint_vel[:,:6],raw.action_manager.action,
                                    touch.sum(-1,keepdim=True), raw.episode_length_buf[:,None],
                                    raw.reset_buf[:,None],*(raw.termination_manager.get_term(t)[:,None] for t in terms)],-1))
            return reward
        raw.reward_manager.compute = record
        original_update = self.alg.update
        def update(*aa,**kk):
            k=len(trace)//n
            part=torch.stack(trace[-n:]).cpu().numpy()
            assert np.isfinite(part).all()
            vel=part[:,:,:6]
            hv=part[:,:,21+terms.index('hand_velocity')]
            assert np.array_equal(hv, np.max(np.abs(vel),-1)>meta['max_velocity'])
            if k==1:
                np.savez_compressed(log_root/f'{tag}_initial.npz',**{key:x.cpu().numpy() for key,x in initial.items()})
            np.savez_compressed(log_root/f'{tag}_{k:03}.npz',frames=part)
            print('AUDIT rollout', k, 'over',int(hv.sum()),'done',int(part[:,:,20].sum()),'steps',hv.size,
                  'first',int(hv[0].sum()),'touch',int((part[:,:,18]>0).sum()),flush=True)
            return original_update(*aa,**kk)
        self.alg.update = update
        result=super().learn(*args, **kwargs)
        verify()
        print("AUDIT complete",tag,len(trace),flush=True)
        return result

if __name__ == "__main__":
    train.cli_args.update_rsl_rl_cfg=configure
    train.gym.make=make
    train.OnPolicyRunner=ProbeRunner
    try:
        train.main()
    finally:
        train.simulation_app.close()
