"""Apply the baseline's exact first policy sample to the proposed armature."""
import csv

import probe
from probe import train, torch, np, root, log_root

assert probe.mode == 'proposed'
base = f"zero_{train.args_cli.seed}_{train.args_cli.num_envs}"

class Replay(train.OnPolicyRunner):
    def learn(self, *args, **kwargs):
        # train.py closes this writer even in the absence of a PPO update.
        self.logger.init_logging_writer()
        raw = self.env.unwrapped
        robot = raw.scene['robot']
        assert list(robot.joint_names[:6]) == list(probe.armature)
        a = robot.root_physx_view.get_dof_armatures().cpu().numpy()
        assert np.allclose(a[:,:6],list(probe.armature.values())) and np.allclose(a[:,6:],.0001)
        init = np.load(log_root/f'{base}_initial.npz')
        for key, value in [('q',robot.data.joint_pos),('dq',robot.data.joint_vel),
                           ('objects',raw.scene['object_collection'].data.object_link_pose_w)]:
            np.testing.assert_array_equal(init[key],value.cpu().numpy())
        ref = np.load(log_root/f'{base}_001.npz')['frames'][0]
        prior = raw.reward_manager.compute
        sample = {}
        def record(*aa,**kk):
            result = prior(*aa,**kk)
            sample['velocity'] = robot.data.joint_vel[:,:6].clone().cpu().numpy()
            sample['actions'] = raw.action_manager.action.clone().cpu().numpy()
            sample['speed'] = raw.termination_manager.get_term('hand_velocity').clone().cpu().numpy()
            return result
        raw.reward_manager.compute = record
        with torch.inference_mode():
            raw.episode_length_buf.copy_(torch.as_tensor(ref[:,19]-1,device=raw.device))
            self.env.step(torch.as_tensor(ref[:,6:18],device=raw.device))
        np.testing.assert_array_equal(ref[:,6:18],sample['actions'])
        assert np.array_equal(np.abs(sample['velocity']).max(axis=-1)>1.,sample['speed'])
        with (root/f'replay_{train.args_cli.seed}_{raw.num_envs}.csv').open('w',newline='') as fp:
            w=csv.writer(fp)
            w.writerow(['env_id',*[f'raw_{i}' for i in range(12)],
                         *[f'{prefix}_{j}_rad_s' for prefix in ('zero','proposed') for j in probe.armature]])
            for i in range(raw.num_envs):
                w.writerow([i,*ref[i,6:18],*ref[i,:6],*sample['velocity'][i]])
        print('REPLAY exact sample',raw.num_envs, int(ref[:,21].sum()),int(sample['speed'].sum()),
              np.median(np.abs(sample['velocity']),axis=0),np.abs(sample['velocity']).max(),flush=True)

def separate_log(agent,args):
    agent = probe.configure(agent,args)
    agent.experiment_name = str(log_root / ('replay_'+base))
    return agent

if __name__ == '__main__':
    train.cli_args.update_rsl_rl_cfg=separate_log
    train.gym.make=probe.make
    train.OnPolicyRunner=Replay
    try:
        train.main()
    finally:
        train.simulation_app.close()
