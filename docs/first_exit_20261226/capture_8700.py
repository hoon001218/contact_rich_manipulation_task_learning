"""Capture video poses for the first 1080-layout batch. Never extend the assessment."""
import evaluate as ev

import numpy as np
import torch


class Poses(ev.Recorder):
    def __init__(self, raw):
        super().__init__(raw)
        self.saving = False
        self.poses = []
        self.role_boxes = []

    def snapshot(self):
        raw = self.raw
        robot = raw.scene["robot"]
        states = [robot.data.joint_pos]
        for pose in (raw.scene["object_collection"].data.object_link_pose_w, robot.data.body_link_pose_w,
                     raw._contact_mdp.bindings.shelf.data.root_link_pose_w[:,None]):
            x = pose.clone()
            x[:, :, :3] -= raw.scene.env_origins[:, None]
            states.append(x.flatten(1))
        self.poses.append(torch.cat(states,1))

    def record(self, batch):
        self.boxes = batch.corners[:,:2]
        super().record(batch)

    def capture(self, *a, **kw):
        reward = super().capture(*a, **kw)
        if self.saving:
            self.snapshot()
            self.role_boxes.append(self.boxes.clone())
        return reward


def capture_batch(env, policy, frozen, rec):
    raw = env.unwrapped
    assert ev.args.num_envs == 1080 and ev.args.base_8700 and ev.args.rounds == 1
    ref = ev.ROOT / 'outputs/first_exit_8700_20261226'
    out = ev.args.output
    assert ref.resolve()!=out
    assert ev.json.loads((ref/'run.json').read_text())==ev.json.loads((out/'run.json').read_text())
    rows = np.arange(1080)
    frozen.reset(env,rows,1)
    frozen.verify(raw)
    zeros = torch.zeros((raw.num_envs, env.num_actions),device=raw.device)
    for k in range(10):
        frozen.frame=k+1
        env.step(zeros)
    rec.flush()
    obs=frozen.reset(env,rows,1)
    meta=frozen.verify(raw)
    rec.snapshot()
    rec.saving=True
    policy.reset()
    for k in range(400):
        frozen.frame=k+1
        obs,_,dones,_=env.step(policy(obs))
        policy.reset(dones)
        if (k+1)%50==0:
            ev.log('POSE',k+1)
    saved=rec.flush()
    robot=raw.scene['robot']
    with np.load(ref/'round1/batch_0000.npz') as src:
        np.testing.assert_array_equal(src['scene_id'], frozen.names[rows])
        np.testing.assert_allclose(src['joints'],meta['joints'],atol=1e-6,rtol=0)
        errors=np.linalg.norm(saved['centers']-src['centers'],axis=-1)
        objerr=np.where(meta['active'][None], errors, 0).max(-1)
        cornererr=np.linalg.norm(saved['corners']-src['corners'],axis=-1).max(-1)
        same_exit=(saved['overlap']==0)==(src['overlap']==0)
        same_done=saved['done']==src['done']
        same_pads=saved['pads']==src['pads']
        matches=(np.maximum(objerr,cornererr)<.001)&same_exit&same_done
        ev.log('matching to 50, 400 frames', matches[:50].all(0).sum(),matches.all(0).sum())
    video=dict(scene_id=frozen.names[rows], region=meta['region'], errors_m=objerr, corners_error_m=cornererr,
        same_exit=same_exit, same_done=same_done, same_pads=same_pads, boxes=ev.array(torch.stack(rec.role_boxes)),
        joint_names=robot.joint_names, body_names=robot.body_names, object_names=raw.scene['object_collection'].object_names)
    states=np.lib.format.open_memmap(out/'states.npy',mode='w+',dtype=np.float32,shape=(401,*rec.poses[0].shape))
    for k in range(0,401,25):
        states[k:k+25]=ev.array(torch.stack(rec.poses[k:k+25]))
    states.flush()
    np.savez(out/'poses.npz',**video)
    ev.log('POSES_READY',states.shape)


if __name__=='__main__':
    ev.Recorder=Poses
    try:
        ev.main(capture_only=capture_batch)
    finally:
        ev.app.close()
