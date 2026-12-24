"""Opt-in playback tools. This module is never imported by the trainer."""

from collections import deque
import math

ARMATURE = {
    "shoulder_pan_joint": 1.73119,
    "shoulder_lift_joint": 1.53147,
    "elbow_joint": 1.86773,
    "wrist_1_joint": 0.21349,
    "wrist_2_joint": 0.20968,
    "wrist_3_joint": 0.21081,
}


def prepare_exploration(env_cfg, agent_cfg):
    """Match training inputs and the initial scene distribution without PPO updates."""
    from .mdp.curriculums import prepare_scene_layout
    from .mdp.observations import FINGERTIP_POSE_DIM, ROBOT_SAMPLE_DIM

    width = ROBOT_SAMPLE_DIM + (FINGERTIP_POSE_DIM if env_cfg.observe_fingertip_poses else 0)
    for model in (agent_cfg.actor, agent_cfg.critic):
        model.model_cfg.update(max_spaces=env_cfg.max_spaces, scene_frame=env_cfg.scene_frame,
                               step_features=width, history_steps=env_cfg.robot_history_steps)
    prepare_scene_layout(env_cfg, agent_cfg, completed_iterations=0, training=False)


def configure_preview(env_cfg, agent_cfg, *, use_armature=True):
    """Change only this play instance, before PhysX and the managers are created."""
    if list(env_cfg.actions.arm_action.joint_names) != list(ARMATURE):
        raise ValueError("Armature preview expects the six UR5e arm joints in observation order.")
    term = env_cfg.terminations.hand_velocity
    threshold = float(term.params["max_velocity"]) if term is not None else 1.0
    env_cfg.terminations.hand_velocity = None
    # None inherits the USD. Pin the comparison to zero even on other asset versions.
    env_cfg.scene.robot.actuators["arm"].armature = ARMATURE.copy() if use_armature else 0.0
    # Avoid a large compilation delay for an interactive single environment.
    for model in (agent_cfg.actor, agent_cfg.critic):
        if hasattr(model, "compile_model"):
            model.compile_model = False
    return threshold


class JointVelocityMonitor:
    """Read completed 50 Hz samples, including the final sample before auto-reset."""

    def __init__(self, env, threshold, checkpoint, *, use_armature=True):
        self.env = env
        self.dt = env.step_dt
        self.index = env.cfg.viewer.env_index
        self.threshold = threshold
        self.window = None
        self.speed = 1.0
        self.paused = self.single_step = False
        self.steps = self.over_steps = self.resets = self.episode_steps = 0
        self.peak = 0.0
        self.peaks = [0.] * 6
        self.history = [deque(maxlen=round(2 / self.dt) + 1) for _ in ARMATURE]
        robot = env.scene["robot"]
        ids, _ = robot.find_joints(list(ARMATURE), preserve_order=True)
        actual = robot.root_physx_view.get_dof_armatures()[self.index, ids].tolist()
        expected = list(ARMATURE.values()) if use_armature else [0.0] * 6
        if len(actual) != 6 or not all(math.isclose(a, b, rel_tol=1e-5) for a, b in zip(actual, expected)):
            raise RuntimeError(f"PhysX armature mismatch: expected {expected}, got {actual}")
        self.armature_label = "ON" if use_armature else "OFF"
        active = env.termination_manager.active_terms
        if "hand_velocity" in active:
            raise RuntimeError("Velocity termination is still active.")
        print(f"[ARM] PhysX armature {actual}, active terminations {active}", flush=True)
        if env.sim.has_gui():
            self._build_window(checkpoint.stem if checkpoint else "Initial exploration")

    def _build_window(self, source):
        import omni.ui as ui

        self.window = ui.Window("UR5e  |  Joint velocity", width=405, height=482,
                                position_x=55, position_y=90, padding_x=10, padding_y=8,
                                raster_policy=ui.RasterPolicy.NEVER)
        self.rows = []
        muted = {"color": 0xffcbc3b8, "font_size": 13}
        with self.window.frame, ui.VStack(spacing=5, height=0):
            with ui.HStack(height=20):
                ui.Label(f"{source}    /    Env {self.index}", style={"color": 0xffdddf70})
                self.clock = ui.Label("", width=130, alignment=ui.Alignment.RIGHT_CENTER)
            ui.Label(f"Armature {self.armature_label}     Speed reset OFF     Guide +/-{self.threshold:g} rad/s",
                     height=18, style=muted)
            with ui.HStack(height=18, spacing=4):
                ui.Label("Joint", width=99, style=muted)
                self.scale_label = ui.Label("Last 2 s", style=muted)
                for heading in ("rad/s", "|Peak|"):
                    ui.Label(heading, width=58, style=muted, alignment=ui.Alignment.RIGHT_CENTER)
            for name in ARMATURE:
                with ui.HStack(height=44, spacing=4):
                    ui.Label(name.removesuffix("_joint").replace("_", " ").title(), width=99)
                    with ui.ZStack(height=44):
                        ui.Rectangle(style={"background_color": 0xff26221e})
                        for level in (-1., 0., 1.):
                            ui.Plot(ui.Type.LINE, -1., 1., level, level, height=44,
                                    style={"background_color": 0, "color": 0xff413c35 if level else 0xff686158})
                        guides = [ui.Plot(ui.Type.LINE, -1., 1., level, level, height=44,
                                          style={"background_color": 0, "color": 0xff467fa6})
                                  for level in (-.5, .5)]
                        line = ui.Plot(ui.Type.LINE, -1., 1., 0., 0., height=44,
                                       style={"background_color": 0, "color": 0xffe0dd5c})
                    current = ui.Label("--", width=58, alignment=ui.Alignment.RIGHT_CENTER)
                    peak = ui.Label("--", width=58, alignment=ui.Alignment.RIGHT_CENTER)
                    self.rows.append((line, guides, current, peak))
            self.status = ui.Label("Waiting for samples", height=19)
            self.last_reset = ui.Label("No resets", height=18, style=muted)
            with ui.HStack(height=29, spacing=5):
                self.pause_button = ui.Button("Pause", clicked_fn=self._pause)
                ui.Button("Step", clicked_fn=self._step)
                self.speed_button = ui.Button("Speed 1x", clicked_fn=self._change_speed)

    def _pause(self):
        self.paused = not self.paused
        self.pause_button.text = "Resume" if self.paused else "Pause"

    def _step(self):
        self.paused = self.single_step = True
        self.pause_button.text = "Resume"

    def _change_speed(self):
        self.speed = {1.: .5, .5: .25, .25: 1.}[self.speed]
        self.speed_button.text = f"Speed {self.speed:g}x"

    def ready(self):
        # Closing the panel while paused must not strand the simulation.
        if self.window is not None and not self.window.visible:
            self.paused = False
        advance = not self.paused or self.single_step
        self.single_step = False
        return advance

    def update(self, extras, dones):
        state = self.env._contact_mdp
        # Dynamic observation is newest first. Its first 12 positions are
        # followed by the six arm velocities, then the six hand velocities.
        sample = extras["terminal_observation"][self.index, -state.robot_observation_dim:]
        values = (sample[12:18] * state.cfg.joint_velocity_scale).tolist()
        self.steps += 1
        self.episode_steps += 1
        for i, value in enumerate(values):
            self.history[i].append(value)
            self.peaks[i] = max(self.peaks[i], abs(value))
        fastest = max(map(abs, values))
        self.peak = max(self.peak, fastest)
        self.over_steps += int(fastest > self.threshold)
        if self.window is not None and self.window.visible:
            self._draw(values, fastest)
        if dones[self.index].item():
            self.resets += 1
            manager = self.env.termination_manager
            reasons = ", ".join(t for t in manager.active_terms if manager.get_term(t)[self.index].item())
            if self.window is not None:
                self.last_reset.text = f"Last reset    {reasons}    |    peak {max(self.peaks):.2f} rad/s"
            self.episode_steps = 0
            self.peaks = [0.] * 6
            for series in self.history:
                series.clear()

    def _draw(self, values, fastest):
        scale = max(2 * self.threshold, math.ceil(max(self.peaks)))
        self.scale_label.text = f"2 s    +/-{scale:g} rad/s"
        self.clock.text = f"Ep {self.resets + 1}    {self.episode_steps * self.dt:.2f} s"
        normal, warning = 0xffe0dd5c, 0xff6175ff
        for i, (line, guides, current, peak) in enumerate(self.rows):
            series = self.history[i]
            points = [0.] * (series.maxlen - len(series))
            points.extend(v / scale for v in series)
            line.set_data(*points)
            for sign, guide in zip((-1, 1), guides):
                level = sign * self.threshold / scale
                guide.set_data(level, level)
            current.text = f"{values[i]:+.3f}"
            current.style = {"color": warning if abs(values[i]) > self.threshold else normal}
            peak.text = f"{self.peaks[i]:.3f}"
            peak.style = {"color": warning if self.peaks[i] > self.threshold else 0xffdbdbdb}
        self.status.text = f"{'OVER LIMIT' if fastest > self.threshold else 'Within limit'}     " \
                           f"Over limit {self.over_steps} / {self.steps} steps"
        self.status.style = {"color": warning if fastest > self.threshold else normal}

    def close(self):
        print(f"[ARM] env={self.index} steps={self.steps} over={self.over_steps} "
              f"peak={self.peak:.4f} rad/s resets={self.resets}", flush=True)
        if self.window is not None:
            self.window.destroy()
            self.window = None
