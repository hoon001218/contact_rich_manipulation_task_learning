"""Common scene, MDP terms and simulation settings, following Sweeping-Policy/min."""

from dataclasses import MISSING
import math
import os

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
from .mdp.curriculums import progress_reward_curriculum
from .mdp.events import MdpCfg, SpawnRules, RobotStartRules
from .mdp.sensors import BlockerContactHold, InitialVisionCfg
from .mdp.materials import SceneFrictionRandomization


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
    """Identical 232D actor/critic observations, with independent model weights."""

    @configclass
    class PolicyCfg(ObservationGroupCfg):
        """Ordered terms: cached vision 100D, current sample 66D, previous sample 66D."""

        initial_scene = ObservationTermCfg(func=mdp.initial_scene_geometry)
        current = ObservationTermCfg(func=mdp.current_robot_sample)
        previous = ObservationTermCfg(func=mdp.previous_robot_sample)

        def __post_init__(self):
            self.enable_corruption = False
            self.concatenate_terms = True

    policy: PolicyCfg = PolicyCfg()

    @configclass
    class CriticCfg(ObservationGroupCfg):
        """The Actor's cached visible geometry and the same current/previous samples."""

        current_scene = ObservationTermCfg(func=mdp.initial_scene_geometry)
        current = ObservationTermCfg(func=mdp.current_robot_sample)
        previous = ObservationTermCfg(func=mdp.previous_robot_sample)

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
    scene_object_count: CurriculumTermCfg | None = None
    progress_rewards: CurriculumTermCfg | None = CurriculumTermCfg(
        func=progress_reward_curriculum,
        params={"start_iteration": 15000, "end_iteration": 20000},
    )


@configclass
class RewardsCfg:
    """Raw task scores/costs, integrated by the native RewardManager."""

    # clearance = RewardTermCfg(func=mdp.clearance, weight=12.0)
    # Final weights for the training curriculum. Set both to zero for the grasp-only ablation.
    # Use contact_exponent=1.0 on both progress terms to restore linear pad weighting.
    clearance = RewardTermCfg(
        func=mdp.clearance_contact_improvement, weight=37.5, params={"contact_exponent": 1.2},
    )
    blocker_distance = RewardTermCfg(
        func=mdp.blocker_distance, weight=3.0, params={"decay": 10.0},
    )
    blocker_normal_alignment = RewardTermCfg(
        func=mdp.blocker_normal_alignment, weight=1.0,
        params={"decay": math.log(2.0) / (1.0 - math.cos(math.pi / 4.0)), "exclude_fingertips": True},
    )
    # To use nearest-face alignment with all 17 pads, enable this term instead.
    # blocker_normal_alignment = RewardTermCfg(
    #     func=mdp.blocker_surface_normal_alignment, weight=1.0,
    #     params={"decay": math.log(2.0) / (1.0 - math.cos(math.pi / 4.0))},
    # )
    # blocker_relocation = RewardTermCfg(
    #     func=mdp.blocker_relocation, weight=3.0, params={"decay": 10.0},
    # )
    blocker_relocation = RewardTermCfg(
        func=mdp.blocker_relocation_distance_improvement, weight=56.25,
        params={"reference_speed": 4.0, "threshold": 0.01, "contact_exponent": 1.2},
    )
    # Set held_contact_exponent to 1.0 for the linear baseline.
    blocker_contact_hold = RewardTermCfg(
        func=BlockerContactHold, weight=3.0, params={"held_contact_exponent": 1.2},
    )
    blocker_pose_hold = RewardTermCfg(
        func=mdp.blocker_pose_hold, weight=0.0,   # 3.0
        params={"half_distance": 0.001, "success_confirmation_steps": 3},
    )
    eef_access_front = RewardTermCfg(
        func=mdp.eef_access_front, weight=0.0,  # 16.0
        params={
            "front_offset": 0.06,
            "half_distance": 0.10,
            "blocker_half_distance": 0.001,
            "success_confirmation_steps": 3,
        },
    )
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
    shelf_proximity = RewardTermCfg(
        func=mdp.shelf_proximity, weight=-0.5,
        params={"hand_margin": 0.005, "sensor_margin": 0.020, "wrist_margin": 0.020},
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
    object_collision = RewardTermCfg(func=mdp.object_collision, weight=-0.5)
    # Restore the previous penalty with hand_action_l2.weight=-0.003 and hand_action_limits.weight=0.0.
    # hand_action_l2 = RewardTermCfg(func=mdp.hand_action_l2, weight=-0.03)
    # Charge raw Hand input only for exceeding the native clipping boundary.
    hand_action_limits = RewardTermCfg(
        func=mdp.hand_action_limits, weight=-0.02,
        params={"soft_limit_fraction": 1.0},
    )
    # Penalize arm command variation and measured arm velocity separately.
    motion_action_rate = RewardTermCfg(func=mdp.motion_action_rate, weight=-0.03)
    motion_joint_velocity = RewardTermCfg(
        func=mdp.motion_joint_velocity, weight=-0.03,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=MISSING)},
    )
    # Separate SI costs: +1 N costs 0.03 reward/s; +0.05 N*m costs 0.000075 reward/s.
    # Per-step norm increases are squared directly, without rate conversion or exp.
    # motion_force_growth = RewardTermCfg(func=mdp.motion_force_growth, weight=-0.03)
    # motion_torque_growth = RewardTermCfg(func=mdp.motion_torque_growth, weight=-0.03)
    # motion_singularity = RewardTermCfg(func=mdp.motion_singularity, weight=0.30)
    object_stability = RewardTermCfg(func=mdp.object_stability, weight=0.5)
    # Training schedules this target weight; valid success keeps the native waiver.
    time_penalty = RewardTermCfg(func=mdp.time_penalty, weight=-0.3)
    # terminal = RewardTermCfg(func=mdp.terminal, weight=1.0)


@configclass
class TerminationsCfg:
    """Native cause-specific termination logs over the cached task predicates."""

    time_out = TerminationTermCfg(func=mdp.scene_time_out, time_out=True)
    # success = TerminationTermCfg(func=mdp.success)
    # Immediate height/roll-pitch predicate; thresholds live in MdpCfg.
    object_drop = TerminationTermCfg(func=mdp.failure, params={"reason": "object_drop"})
    shelf_displacement = TerminationTermCfg(func=mdp.failure, params={"reason": "shelf_displacement"})
    target_displacement = TerminationTermCfg(func=mdp.failure, params={"reason": "target_displacement"})
    # invalid_state = TerminationTermCfg(func=mdp.failure, params={"reason": "invalid_state"})
    # Uncomment to enable both episode termination and the initial IK candidate check.
    # singularity = TerminationTermCfg(func=mdp.failure, params={"reason": "singularity"})
    # Actual arm overspeed; the UR5e config selects only the six arm joints.
    hand_velocity = TerminationTermCfg(
        func=joint_vel_out_of_manual_limit,
        params={"max_velocity": 1.0, "asset_cfg": SceneEntityCfg("robot", joint_names=MISSING)},
    )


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
    ui_window_class_type: type | None = ShelfManipulationEnvWindow
    scene: ShelfManipulationSceneCfg = ShelfManipulationSceneCfg(num_envs=1, env_spacing=MISSING)
    actions: ActionsCfg = ActionsCfg()
    observations: ObservationsCfg = ObservationsCfg()
    events: EventCfg = EventCfg()
    rewards: RewardsCfg = RewardsCfg()
    terminations: TerminationsCfg = TerminationsCfg()
    curriculum: CurriculumCfg = CurriculumCfg()
    # Fraction of max_iterations; None keeps the configured Time weight from the start.
    time_penalty_start_fraction: float | None = 0.5
    # Train with just Target and Blocker before enabling the clutter layout mix.
    layout_two_object_warmup_iterations: int = 5000
    # Background count and layout probabilities advance at shared scene replacements.
    # Iterations count completed rollouts. None selects the legacy count schedule.
    layout_curriculum_start_iteration: int | None = 5000
    layout_curriculum_end_iteration: int = 15000
    layout_curriculum_start_weights: tuple[float, float, float] = (0.85, 0.10, 0.05)
    layout_curriculum_end_weights: tuple[float, float, float] = (1.0 / 3.0,) * 3
    layout_curriculum_start_step: int | None = None
    layout_curriculum_end_step: int | None = None
    layout_curriculum_resume_steps: int = 0
    layout_two_object_warmup_end_step: int = 0
    layout_curriculum_advance: bool = True
    # Optional fixed (near world-Y side, near condition, far condition).
    layout_scene_override: tuple[int, str, str] | None = None
    # Legacy count schedule used when layout curriculum is disabled.
    scene_object_curriculum_start_iteration: int | None = 10000
    scene_object_curriculum_end_iteration: int = 45000
    # Runtime sampling bounds only. Never resize the physical pool/observation.
    spawn_object_count_range: tuple[int, int] | None = None
    mdp: MdpCfg = MdpCfg(finish_contact_confirmation_steps=26)
    # Construct one shared layout directly; partial resets reuse its vision.
    spawn_rules: SpawnRules = SpawnRules(
        generation_mode="sequential", min_objects=15, spawn_height_offset=0.001,
        max_objects=int(os.environ.get("CONTACT_MANIPULATION_NUM_OBJECTS", "25")),
    )
    robot_start: RobotStartRules = RobotStartRules()
    initial_vision: InitialVisionCfg = InitialVisionCfg()
    # Staggered fixed-view surface queries; 0 restores reset-only Actor vision.
    actor_vision_update_interval: int = 0
    # Score the generated destination patches and their reserved front corridors.
    relocation_include_front_corridors: bool = True
    # Evaluate access across the full shelf depth, including behind the Target.
    access_region_to_back_wall: bool = True
    # Independent diagnostic switches retain GPU tensor/Warp arithmetic while
    # bypassing only cached CUDA graph capture/replay in the selected stage.
    transition_cuda_graph: bool = True
    support_cuda_graph: bool = True
    robot_start_cuda_graph: bool = True
    # Optional cross-PC comparison: require the transferred catalog instead of rebuilding it.
    initial_catalog_fingerprint: str | None = None
    initial_catalog_bundle_directory: str | None = None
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
        for name in ("transition_cuda_graph", "support_cuda_graph", "robot_start_cuda_graph",
                     "relocation_include_front_corridors", "access_region_to_back_wall"):
            if not isinstance(getattr(self, name), bool):
                raise ValueError(f"{name} must be a boolean.")
        if self.relocation_include_front_corridors and self.spawn_rules.generation_mode != "sequential":
            raise ValueError("Relocation front corridors require the sequential scene generator.")
        if (isinstance(self.actor_vision_update_interval, bool)
                or not isinstance(self.actor_vision_update_interval, int)
                or self.actor_vision_update_interval < 0):
            raise ValueError("actor_vision_update_interval must be a nonnegative integer.")
        # Physics runs at 100 Hz. With decimation 2, the policy runs at 50 Hz.
        self.sim.dt = 0.01
        self.sim.render_interval = self.decimation
        self.sim.physx.bounce_threshold_velocity = 0.05
        # Native solver setting measured with 1024 environments; retain dt and
        # solver iterations while reducing partition/launch overhead.
        self.sim.physx.gpu_max_num_partitions = 1
        # Whole-scene contact patches exceeded the native 163840 default.
        # Keep margin above the observed 184896-patch peak.
        self.sim.physx.gpu_max_rigid_patch_count = 2**18
        self.num_rerenders_on_reset = 0  # Initial perception does not render.
        self.viewer.eye = (1.6, -2.0, 2.0)
        self.viewer.lookat = (-0.5, 0.0, 1.05)
