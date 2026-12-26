"""Common scene, MDP terms and simulation settings, following Sweeping-Policy/min."""

from dataclasses import MISSING
import math

import isaaclab.sim as sim_utils
from isaaclab.assets import ArticulationCfg, AssetBaseCfg, RigidObjectCfg, RigidObjectCollectionCfg
from isaaclab.envs import ManagerBasedRLEnvCfg
from isaaclab.envs.mdp import joint_vel_out_of_manual_limit
from isaaclab.envs.ui import ManagerBasedRLEnvWindow
from isaaclab.managers import ActionTermCfg, CurriculumTermCfg, EventTermCfg, ObservationGroupCfg, ObservationTermCfg, RewardTermCfg, SceneEntityCfg, TerminationTermCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sensors import FrameTransformerCfg
from isaaclab.utils import configclass

from . import mdp
from .config.object_pool import MAX_ACTIVE_OBJECTS, MIN_ACTIVE_OBJECTS
from .mdp.events import MdpCfg, SpawnRules, RobotStartRules
from .mdp.sensors import BlockerContactHold, InitialVisionCfg
from .mdp.materials import SceneFrictionRandomization


# "thumb_record" restores Base's delayed time cost. Both record modes pay only for new progress.
WRAP_MODE = "thumb_record_early"
if WRAP_MODE not in ("0", "1", "thumb", "thumb_or_palm", "thumb_early", "thumb_reentry",
                     "thumb_record", "thumb_record_early"):
    raise ValueError(f"Unknown WRAP_MODE {WRAP_MODE!r}. Choose 0, 1, thumb, thumb_or_palm, "
                     "thumb_early, thumb_reentry, thumb_record or thumb_record_early.")


@configclass
class ShelfManipulationSceneCfg(InteractiveSceneCfg):
    """Common world and required assets supplied by the robot-specific config."""

    ground = AssetBaseCfg(
        prim_path="/World/Ground", spawn=sim_utils.GroundPlaneCfg(), collision_group=-1,
    )
    light = AssetBaseCfg(
        prim_path="/World/Light",
        spawn=sim_utils.DomeLightCfg(color=(0.75, 0.75, 0.75), intensity=2500.0),
    )

    robot: ArticulationCfg = MISSING
    shelf: RigidObjectCfg = MISSING
    object_collection: RigidObjectCollectionCfg = MISSING
    ee_frame: FrameTransformerCfg = MISSING


@configclass
class ActionsCfg:
    """Robot-specific action terms, supplied by the UR5e config like the examples."""

    arm_action: ActionTermCfg = MISSING
    hand_action: ActionTermCfg = MISSING


@configclass
class ObservationsCfg:
    """Identical 255D observations by default, or 201D with object-only geometry."""

    @configclass
    class PolicyCfg(ObservationGroupCfg):
        """Visible scene and current measurements, including the last accepted action."""

        initial_scene = ObservationTermCfg(func=mdp.initial_scene_geometry)
        robot = ObservationTermCfg(func=mdp.robot_observation)

        def __post_init__(self):
            self.enable_corruption = False
            self.concatenate_terms = True

    policy: PolicyCfg = PolicyCfg()

    @configclass
    class CriticCfg(ObservationGroupCfg):
        """Use the Actor's cached scene and robot measurements."""

        current_scene = ObservationTermCfg(func=mdp.initial_scene_geometry)
        robot = ObservationTermCfg(func=mdp.robot_observation)

        def __post_init__(self):
            self.enable_corruption = False
            self.concatenate_terms = True

    critic: CriticCfg = CriticCfg()


@configclass
class EventCfg:
    """Scene reset must finish before the MDP snapshot/accumulators are reset."""

    role_obb_visualization = EventTermCfg(func=mdp.initialize_role_obb_visualization, mode="startup")
    reset_scene = EventTermCfg(func=mdp.reset_scene, mode="reset")
    scene_friction = EventTermCfg(
        func=SceneFrictionRandomization, mode="reset",
        params={
            "asset_cfg": SceneEntityCfg("object_collection"),
            "static_friction_range": (0.25, 0.4),
            "dynamic_friction_range": (0.20, 0.32),
            "dynamic_friction_ratio": 0.8,
            "restitution_range": (0.0, 0.0),
            "num_buckets": 128,
            "make_consistent": True,
        },
    )
    reset_mdp = EventTermCfg(func=mdp.reset_task, mode="reset")


@configclass
class CurriculumCfg:
    """The training entrypoint arms the native schedule from the runner budget."""

    time_penalty: CurriculumTermCfg | None = None
    # Only one of these is armed, before gym.make, using the runner's rollout length.
    scene_layout: CurriculumTermCfg | None = None
    scene_object_count: CurriculumTermCfg | None = None


@configclass
class RewardsCfg:
    """Raw task scores/costs, integrated by the native RewardManager."""

    # Local progress uses the current number of contacting Blocker pads.
    clearance = RewardTermCfg(func=mdp.clearance_contact_improvement, weight=30.0)
    blocker_distance = RewardTermCfg(
        func=mdp.blocker_distance, weight=5.0, params={"decay": 10.0},
    )
    blocker_normal_alignment = RewardTermCfg(
        func=mdp.blocker_normal_alignment, weight=1.0,
        params={"decay": math.log(2.0) / (1.0 - math.cos(math.pi / 4.0)),
                "exclude_fingertips": True},
    )
    # Fraction of the current 17-pad hull occupied by the Blocker, including partial wraps.
    blocker_enclosure = RewardTermCfg(func=mdp.blocker_enclosure, weight=0.0)
    blocker_relocation = RewardTermCfg(
        func=mdp.blocker_relocation_distance_improvement, weight=42.0,
        params={"reference_speed": 4.0, "threshold": 0.01},
    )
    # Allow 10 mm of settling per unwrapped segment, cap the whole episode.
    blocker_unwrapped_motion = RewardTermCfg(
        func=mdp.blocker_unwrapped_motion, weight=0.0,
        params={"free_distance": 0.010, "distance_scale": 0.040, "cost_scale": 0.03, "max_cost": 0.09},
    )
    if WRAP_MODE != "0":
        # Both interval endpoints must qualify for progress. The gate reads
        # the same tactile threshold from MdpCfg for clearance and relocation.
        clearance.func = mdp.clearance_wrap_improvement
        blocker_relocation.func = mdp.blocker_relocation_wrap_improvement
        blocker_relocation.params = {"reference_speed": 4.0}
        blocker_enclosure.weight = 3.0
        blocker_unwrapped_motion.weight = -1.0

    # The historical re-entry experiment charges a cost on top of step gains.
    blocker_reentry = RewardTermCfg(
        func=mdp.blocker_reentry, weight=-7.5,
        params={"clearance_scale": clearance.weight, "depth_scale": blocker_relocation.weight,
                "reference_speed": blocker_relocation.params["reference_speed"], "max_loss_ratio": 3.0},
    ) if WRAP_MODE == "thumb_reentry" else None

    blocker_contact_hold = RewardTermCfg(func=BlockerContactHold, weight=3.0)
    shelf_collision = RewardTermCfg(
        func=mdp.shelf_collision, weight=-0.5,
        params={
            "asset_cfg": SceneEntityCfg("shelf"),
            "translation_threshold": 0.005,
            "rotation_threshold": math.pi / 180.0,
            "linear_velocity_threshold": 0.005,
            "angular_velocity_threshold": 0.05,
        },
    )
    target_collision = RewardTermCfg(
        func=mdp.target_collision, weight=-0.5,
        params={
            "translation_threshold": 0.005,
            "rotation_threshold": math.pi / 180.0,
            "linear_velocity_threshold": 0.005,
            "angular_velocity_threshold": 0.05,
        },
    )
    # Halve the baseline cost for moving neighboring objects. Target and shelf costs stay unchanged.
    object_collision = RewardTermCfg(func=mdp.object_collision, weight=-0.25)
    # Charge raw Hand input only for exceeding the native clipping boundary.
    # hand_action_limits = RewardTermCfg(
    #     func=mdp.hand_action_limits, weight=-0.02,
    #     params={"soft_limit_fraction": 1.0},
    # )
    # Command variation and actual speed are different control objectives.
    motion_action_rate = RewardTermCfg(func=mdp.motion_action_rate, weight=-0.03)
    motion_joint_velocity = RewardTermCfg(
        func=mdp.motion_joint_velocity, weight=-0.03,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=MISSING)},
    )
    object_stability = RewardTermCfg(func=mdp.object_stability, weight=0.5)
    # The schedule scales the alive cost. The progress gate at exit waives it until re-entry.
    time_penalty = RewardTermCfg(func=mdp.time_penalty, weight=-0.3)
    if WRAP_MODE.endswith("_early"):
        time_penalty.weight = -0.05


@configclass
class TerminationsCfg:
    """Native cause-specific termination logs over the cached task predicates."""

    # Evaluate first so the task can reuse this step’s result for success.
    # Actual arm overspeed; the UR5e config selects only the six arm joints.
    hand_velocity = TerminationTermCfg(
        func=joint_vel_out_of_manual_limit,
        params={"max_velocity": 1.0, "asset_cfg": SceneEntityCfg("robot", joint_names=MISSING)},
    )
    time_out = TerminationTermCfg(func=mdp.scene_time_out, time_out=True)
    # success = TerminationTermCfg(func=mdp.success)
    # Immediate height/roll-pitch predicate; thresholds live in MdpCfg.
    object_drop = TerminationTermCfg(func=mdp.failure, params={"reason": "object_drop"})
    shelf_displacement = TerminationTermCfg(func=mdp.failure, params={"reason": "shelf_displacement"})
    target_displacement = TerminationTermCfg(func=mdp.failure, params={"reason": "target_displacement"})


class ShelfManipulationEnvWindow(ManagerBasedRLEnvWindow):
    """Extend the native debug panel with geometry toggles and sensor monitoring."""

    def __init__(self, env, window_name="IsaacLab"):
        import omni.ui as ui

        super().__init__(env, window_name)
        with self.ui_window_elements["main_vstack"]:
            with self.ui_window_elements["debug_frame"]:
                with self.ui_window_elements["debug_vstack"]:
                    self._create_debug_vis_ui_element("Target / Blocker OBB", env._role_obb_visualizer)
                    self._create_debug_vis_ui_element("Observed objects OBB", env._observation_obb_visualizer)
                    self._create_debug_vis_ui_element("Access region (yellow)", env._access_region_visualizer)
                    self._create_debug_vis_ui_element("Relocation regions (purple)", env._relocation_region_visualizer)
                    self._create_debug_vis_ui_element("Tactile / F/T monitor", env._sensor_monitor)
                    frame = ui.Frame(width=ui.Fraction(1), height=0, visible=env._sensor_monitor.debug_vis)
                    self.ui_window_elements["sensor_monitor_panel"] = frame
                    env._sensor_monitor.set_vis_frame(frame)
                    env._sensor_monitor.set_env_selection(env.cfg.viewer.env_index)
                    self._ui_listeners.append(env._sensor_monitor)


@configclass
class ShelfManipulationEnvCfg(ManagerBasedRLEnvCfg):
    """Compose native managers without overriding the environment's step/reset loop."""

    seed: int = 0
    # Numbered training preset, also used when packing both observation groups.
    setup: int | None = None
    ui_window_class_type: type | None = ShelfManipulationEnvWindow
    scene: ShelfManipulationSceneCfg = ShelfManipulationSceneCfg(num_envs=1, env_spacing=MISSING)
    actions: ActionsCfg = ActionsCfg()
    observations: ObservationsCfg = ObservationsCfg()
    events: EventCfg = EventCfg()
    rewards: RewardsCfg = RewardsCfg()
    # Uniform credit across all 17 pads for hold, clearance and relocation.
    weight_progress_by_pad: bool = False
    blocker_pad_weights: tuple[float, ...] | None = None
    terminations: TerminationsCfg = TerminationsCfg()
    curriculum: CurriculumCfg = CurriculumCfg()
    # Fraction of max_iterations; None keeps the configured Time weight from the start.
    time_penalty_start_fraction: float | None = 0.0 if WRAP_MODE.endswith("_early") else 0.5
    # One switch for train, play and multiview. "rollback" restores the old packer,
    # its count schedule, 0.1 mm spawn gap and full-density checkpoint playback.
    scene_layout_mode: str = "main"
    # Training and play sample a new scene for every resetting row. The
    # multiview evaluator explicitly requests the historical retry window.
    independent_scene_resets: bool = True
    # Maximum CPU processes for current reset requests. 0 runs synchronously in the simulator process.
    layout_workers: int = 8
    # Keep every pool body dynamic. False restores the shared USD kinematic switch.
    dynamic_parking: bool = True
    layout_two_object_warmup_iterations: int = 0
    # Includes route obstacles, excludes Target and Blocker. None restores the legacy fill schedule.
    layout_initial_neighbor_range: tuple[int, int] | None = (5, 7)
    layout_curriculum_start_iteration: int = 5000
    layout_curriculum_end_iteration: int = 15000
    layout_curriculum_start_weights: tuple[float, float, float] = (1.0 / 3.0,) * 3
    layout_curriculum_end_weights: tuple[float, float, float] = (1.0 / 3.0,) * 3
    layout_spawn_height_offset: float = 0.001  # main only, metres above shelf
    # Current sampling distribution. Existing episodes keep their layout.
    layout_warmup: bool = False
    layout_probabilities: tuple[float, float, float] | None = None
    layout_background_progress: float = 1.0
    # Original object-count curriculum, only used in rollback training.
    # Absolute completed iterations; None disables the object-count curriculum.
    scene_object_curriculum_start_iteration: int | None = 10000
    scene_object_curriculum_end_iteration: int = 45000
    # Runtime sampling bounds only. Never resize the physical pool/observation.
    spawn_object_count_range: tuple[int, int] | None = None
    initial_scene_index: int = 0  # First layout index for the configured seed.
    mdp: MdpCfg = MdpCfg(
        wrap_progress_requires_thumb=WRAP_MODE in ("thumb", "thumb_early", "thumb_reentry",
                                                  "thumb_record", "thumb_record_early"),
        wrap_progress_thumb_or_palm=WRAP_MODE == "thumb_or_palm",
        wrap_progress_records=WRAP_MODE in ("thumb_record", "thumb_record_early"),
    )
    # Generate layouts at reset without a scene bank.
    spawn_rules: SpawnRules = SpawnRules(
        generation_mode="sequential", min_objects=MIN_ACTIVE_OBJECTS, max_objects=MAX_ACTIVE_OBJECTS,
        spawn_height_offset=0.0001,
    )
    robot_start: RobotStartRules = RobotStartRules()
    initial_vision: InitialVisionCfg = InitialVisionCfg()
    # Experiment A: both object OBBs and free spaces use robot-base coordinates.
    # Set env.scene_frame=eef for the previous F/T sensor-relative observations.
    scene_frame: str = "base"
    # Each sample includes the last accepted 12D action. All wrap modes use two samples.
    robot_history_steps: int = 2 if WRAP_MODE != "0" else 1
    # Append five base-frame fingertip pad poses to each robot sample.
    # Set env.observe_fingertip_poses=False to reproduce the original 66D samples.
    observe_fingertip_poses: bool = True
    # 10 observed OBBs + 6 initial spaces. Set to 0 for the object-only graph.
    max_spaces: int = 6
    # Staggered fixed-view surface queries; 0 restores reset-only Actor vision.
    actor_vision_update_interval: int = 0
    # Score the generated destination patches and their reserved front corridors.
    relocation_include_front_corridors: bool = True
    # Evaluate access across the full shelf depth, including behind the Target.
    access_region_to_back_wall: bool = True
    # Isolate Xid 32 without changing GPU tensor/Warp arithmetic or model compilation.
    transition_cuda_graph: bool = False
    support_cuda_graph: bool = False
    robot_start_cuda_graph: bool = False
    # Trace uncaptured robot starts and reset_task indexing from this control step.
    reset_index_trace_from_step: int = -1
    # Multiview telemetry can opt into legacy failure diagnostics independently of termination.
    record_task_diagnostics: bool = False
    # Optional cross-PC comparison: require the transferred catalog instead of rebuilding it.
    initial_catalog_fingerprint: str | None = None
    target_asset: str | None = None
    blocker_asset: str | None = None
    role_obb_debug_vis: bool = True
    observation_obb_debug_vis: bool = True
    access_region_debug_vis: bool = False
    relocation_region_debug_vis: bool = False
    sensor_monitor_debug_vis: bool = False
    # Training-only TensorBoard diagnostics; uses the native runner's writer.
    tensorboard_sensor_monitor: bool = True

    decimation: int = 2
    episode_length_s: float = 8.0

    def __post_init__(self):
        if self.scene_frame not in ("base", "eef"):
            raise ValueError("scene_frame must be 'base' or 'eef'.")
        if type(self.robot_history_steps) is not int or self.robot_history_steps not in (1, 2):
            raise ValueError("robot_history_steps must be 1 (current) or 2 (current and previous).")
        if type(self.max_spaces) is not int or self.max_spaces not in (0, 6):
            raise ValueError("max_spaces must be 0 (objects only) or 6 (object-space graph).")
        for name in ("transition_cuda_graph", "support_cuda_graph", "robot_start_cuda_graph", "dynamic_parking",
                     "relocation_include_front_corridors", "access_region_to_back_wall", "independent_scene_resets",
                     "record_task_diagnostics", "weight_progress_by_pad", "observe_fingertip_poses"):
            if not isinstance(getattr(self, name), bool):
                raise ValueError(f"{name} must be a boolean.")
        if self.relocation_include_front_corridors and self.spawn_rules.generation_mode != "sequential":
            raise ValueError("Relocation front corridors require the sequential scene generator.")
        if (isinstance(self.actor_vision_update_interval, bool)
                or not isinstance(self.actor_vision_update_interval, int)
                or self.actor_vision_update_interval < 0):
            raise ValueError("actor_vision_update_interval must be a nonnegative integer.")
        # Physics and OSC run at 100 Hz. Policy and render updates stay at 50 Hz.
        self.sim.dt = 0.01
        self.sim.render_interval = self.decimation
        self.sim.physx.solve_articulation_contact_last = True
        # Apply gravity and external forces once at the start of each physics step.
        self.sim.physx.enable_external_forces_every_iteration = False
        self.sim.physx.bounce_threshold_velocity = 0.05
        # Keep the existing GPU partition and solver iteration budgets.
        self.sim.physx.gpu_max_num_partitions = 1
        # Whole-scene contact patches exceeded the native 163840 default.
        # Keep margin above the observed 184896-patch peak.
        self.sim.physx.gpu_max_rigid_patch_count = 2**18
        self.num_rerenders_on_reset = 0  # Initial perception does not render.
        self.viewer.eye = (1.6, -2.0, 2.0)
        self.viewer.lookat = (-0.5, 0.0, 1.05)
