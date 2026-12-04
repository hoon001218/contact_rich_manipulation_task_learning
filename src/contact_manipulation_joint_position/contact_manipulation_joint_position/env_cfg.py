"""Use the local Sweeping Policy arm action and implicit position drives."""

from isaaclab.envs.mdp import JointPositionActionCfg
from isaaclab.utils import configclass

from contact_manipulation_symmetric.config.ur5e.agents.model import JOINT_POSITION_ACTION_CONTRACT
from contact_manipulation_symmetric.config.ur5e.agents.rsl_rl_ppo_cfg import (
    ContactActorCfg,
    ContactCriticCfg,
    ContactManipulationPPORunnerCfg,
)
from contact_manipulation_symmetric.config.ur5e.position_drive import make_position_arm_drive
from contact_manipulation_symmetric.config.ur5e.ur5e_env_cfg import UR5eContactManipulationEnvCfg


@configclass
class JointPositionEnvCfg(UR5eContactManipulationEnvCfg):
    """Compare position control with the shared task's scene and rewards."""

    def __post_init__(self):
        super().__post_init__()
        arm_joints = self.actions.arm_action.joint_names
        self.actions.arm_action = JointPositionActionCfg(
            asset_name="robot",
            joint_names=arm_joints,
            preserve_order=True,
            scale=0.5,
            use_default_offset=True,
        )
        arm = self.scene.robot.actuators["arm"]
        self.scene.robot.actuators["arm"] = make_position_arm_drive(arm_joints, arm)


@configclass
class JointPositionPPORunnerCfg(ContactManipulationPPORunnerCfg):
    experiment_name = "contact_manipulation_joint_position"
    actor = ContactActorCfg(action_contract=JOINT_POSITION_ACTION_CONTRACT)
    critic = ContactCriticCfg(action_contract=JOINT_POSITION_ACTION_CONTRACT)
