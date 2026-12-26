"""One 8 s instrumentation replay per batch. Keep the original first-exit results intact."""
import evaluate as ev

import numpy as np
import torch

BASE = ev.ROOT / "outputs/first_exit_8700_20261226"
armature = ev.configure_armature
limits = [3.14] * 3 + [6.28] * 3


def original_limits(cfg):
    armature(cfg)
    cfg.scene.robot.actuators["arm"].velocity_limit_sim = dict(zip(ev.ARMATURE, limits))


class Velocity(ev.Recorder):
    def __init__(self, raw):
        super().__init__(raw)
        self.robot = raw.scene["robot"]
        assert self.robot.joint_names[:6] == list(ev.ARMATURE)
        self.link = self.robot.body_names.index("wrist_3_link")
        self.base = self.robot.body_names.index("base_link")
        measured = self.robot.root_physx_view.get_dof_max_velocities()[:, :6]
        torch.testing.assert_close(measured, measured.new_tensor(limits).expand_as(measured))
        ev.log("UR5e joint limits", measured[0].tolist(), "wrist_3_link", self.link)

    def capture(self, *a, **kw):
        reward = super().capture(*a, **kw)
        # The reward manager runs after the last substep, before automatic resets.
        data = self.robot.data
        self.frames[-1].update(
            qd=data.joint_vel[:, :6].clone(), q=data.joint_pos[:, :6].clone(),
            wrist_twist_w=data.body_link_vel_w[:, self.link].clone(),
            wrist_pose_w=data.body_link_pose_w[:, self.link].clone(),
            base_quat_w=data.body_link_quat_w[:, self.base].clone(),
        )
        return reward


def capture(env, policy, frozen, rec):
    assert ev.args.base_8700 and ev.args.rounds == 1 and ev.args.num_envs == 1080 and not ev.args.smoke
    out = ev.args.output
    assert out == BASE / "velocity"
    assert ev.json.loads((BASE/"run.json").read_text()) == ev.json.loads((out/"run.json").read_text())
    (out/"velocity.json").write_text(ev.json.dumps(dict(
        joint_names=list(ev.ARMATURE), limit_rad_s=limits, link="wrist_3_link", frame="world",
        units=["m/s"]*3+["rad/s"]*3, capture="end_of_control_step_before_reset"), indent=2)+"\n")
    for j in range(0, 3240, 1080):
        path = out / f"batch_{j:04d}.npz"
        ev.evaluate(env, policy, frozen, rec, np.arange(j, j+1080), 1, path)
        with np.load(BASE/"round1"/path.name) as ref, np.load(path) as cur:
            for key in ("scene_id","ids","active","region","initial","joints","camera"):
                np.testing.assert_array_equal(ref[key],cur[key])
            a, b = ref["overlap"] == 0, cur["overlap"] == 0
            ev.log("paired exits", (a.any(0) & b.any(0)).sum(), "of", a.any(0).sum())


if __name__ == "__main__":
    ev.configure_armature = original_limits
    ev.Recorder = Velocity
    try:
        ev.main(capture_only=capture)
    finally:
        ev.app.close()
