"""Contact manipulation with the UR5e arm driven by sensor-frame DiffIK."""

import os

import torch

import isaaclab.sim as sim_utils
from isaaclab.assets import AssetBaseCfg, RigidObjectCfg
from isaaclab.controllers import DifferentialIKControllerCfg
from isaaclab.envs.mdp import DifferentialInverseKinematicsActionCfg, JointPositionToLimitsActionCfg
from isaaclab.envs.mdp.actions.joint_actions_to_limits import JointPositionToLimitsAction
from isaaclab.managers import EventTermCfg
from isaaclab.sensors import FrameTransformerCfg
from isaaclab.utils import configclass

from .config.ur5e.scene import (
    ARM_JOINT_NAMES,
    DEFAULT_SHELF_USD_PATH,
    FORCE_TORQUE_BODY_NAME,
    HAND_JOINT_NAMES,
    SHELF_POSITION,
    TACTILE_BODY_NAMES,
    SharedGeometryCfg,
    hand_joint_mapping,
    make_object_collection_cfg,
    make_ur5e_hand_cfg,
    spawn_shelf,
)
from .controller import SensorRelativeDiffIKAction
from .mdp.events import configure_hand_action_limits
from .mdp.sensors import make_tactile_contact_cfg
from .shelf_manipulation_env_cfg import ShelfManipulationEnvCfg, ShelfManipulationSceneCfg


class UrdfCoupledHandAction(JointPositionToLimitsAction):
    """Map the six independent hand inputs to all twelve driven joints."""

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        if tuple(self._joint_names) != HAND_JOINT_NAMES:
            raise ValueError("Hand actions require the six URDF motor joints in their canonical order.")
        names, indices, multipliers, offsets = hand_joint_mapping(str(self._asset.cfg.spawn.hand_urdf_path))
        self._driven_joint_ids, resolved = self._asset.find_joints(list(names), preserve_order=True)
        if tuple(resolved) != names:
            raise ValueError("Hand drives require every URDF revolute joint in mapping order.")
        self._master_indices = torch.tensor(indices, dtype=torch.long, device=self.device)
        self._multipliers = self.raw_actions.new_tensor(multipliers)
        self._offsets = self.raw_actions.new_tensor(offsets)
        self._driven_targets = self.raw_actions.new_zeros((self.num_envs, len(names)))

    def process_actions(self, actions):
        super().process_actions(actions)
        torch.index_select(self.processed_actions, 1, self._master_indices, out=self._driven_targets)
        self._driven_targets.mul_(self._multipliers).add_(self._offsets)

    def apply_actions(self):
        self._asset.set_joint_position_target(self._driven_targets, joint_ids=self._driven_joint_ids)


@configclass
class UR5eContactSceneCfg(ShelfManipulationSceneCfg):
    """One authored template and a fixed object pool for geometric perception."""

    shelf = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/Shelf",
        spawn=sim_utils.UsdFileCfg(
            func=spawn_shelf,
            usd_path=os.environ.get("CONTACT_MANIPULATION_SHELF_USD_PATH", DEFAULT_SHELF_USD_PATH),
            rigid_props=sim_utils.RigidBodyPropertiesCfg(kinematic_enabled=False, disable_gravity=False),
            mass_props=sim_utils.MassPropertiesCfg(mass=100.0),
        ),
        init_state=RigidObjectCfg.InitialStateCfg(pos=SHELF_POSITION),
    )
    robot = make_ur5e_hand_cfg()
    object_collection = make_object_collection_cfg()
    ee_frame = FrameTransformerCfg(
        prim_path="{ENV_REGEX_NS}/Robot/base_link", debug_vis=False,
        target_frames=[FrameTransformerCfg.FrameCfg(
            prim_path=f"{{ENV_REGEX_NS}}/Robot/{FORCE_TORQUE_BODY_NAME}", name="end_effector",
        )],
    )
    tactile_contact = make_tactile_contact_cfg(TACTILE_BODY_NAMES)
    # Share authored geometry after all collider edits but before environment cloning.
    shared_geometry = AssetBaseCfg(prim_path="/World/SharedGeometry", spawn=SharedGeometryCfg())


@configclass
class DiffIKEnvCfg(ShelfManipulationEnvCfg):
    """Use relative sensor-frame pose commands and independent hand drives."""

    scene: UR5eContactSceneCfg = UR5eContactSceneCfg(
        num_envs=1, env_spacing=2.5, replicate_physics=True, clone_in_fabric=False,
    )
    hand_reset_randomization: bool = False

    def __post_init__(self):
        super().__post_init__()
        arm_joints = list(ARM_JOINT_NAMES)
        self.actions.arm_action = DifferentialInverseKinematicsActionCfg(
            class_type=SensorRelativeDiffIKAction,
            asset_name="robot",
            joint_names=arm_joints,
            body_name=FORCE_TORQUE_BODY_NAME,
            controller=DifferentialIKControllerCfg(
                command_type="pose",
                use_relative_mode=True,
                ik_method="dls",
                ik_params={"lambda_val": 0.05},
            ),
            scale=0.5,
        )
        self.actions.hand_action = JointPositionToLimitsActionCfg(
            class_type=UrdfCoupledHandAction,
            asset_name="robot",
            joint_names=list(HAND_JOINT_NAMES),
            scale=0.5,
            preserve_order=True,
            rescale_to_limits=True,
        )
        self.events.hand_action_limits = EventTermCfg(func=configure_hand_action_limits, mode="startup")
        if self.rewards.motion_joint_velocity is not None:
            self.rewards.motion_joint_velocity.params["asset_cfg"].joint_names = arm_joints
        if self.terminations.hand_velocity is not None:
            self.terminations.hand_velocity.params["asset_cfg"].joint_names = arm_joints
