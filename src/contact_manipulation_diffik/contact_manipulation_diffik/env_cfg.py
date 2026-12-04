"""Contact manipulation with the UR5e arm driven by sensor-frame DiffIK."""

from isaaclab.controllers import DifferentialIKControllerCfg
from isaaclab.utils import configclass

from contact_manipulation_symmetric.config.ur5e.agents.model import DIFF_IK_ACTION_CONTRACT
from contact_manipulation_symmetric.config.ur5e.agents.rsl_rl_ppo_cfg import (
    ContactActorCfg,
    ContactCriticCfg,
    ContactManipulationPPORunnerCfg,
)
from contact_manipulation_symmetric.config.ur5e.position_drive import make_position_arm_drive
from contact_manipulation_symmetric.config.ur5e.scene import FORCE_TORQUE_BODY_NAME
from contact_manipulation_symmetric.config.ur5e.ur5e_env_cfg import UR5eContactManipulationEnvCfg

from .controller import SensorRelativeDiffIKActionCfg


@configclass
class DiffIKEnvCfg(UR5eContactManipulationEnvCfg):
    """Use relative TCP pose commands with the same task and hand controls."""

    def __post_init__(self):
        super().__post_init__()
        arm_joints = self.actions.arm_action.joint_names
        self.actions.arm_action = SensorRelativeDiffIKActionCfg(
            asset_name="robot",
            joint_names=arm_joints,
            body_name=FORCE_TORQUE_BODY_NAME,
            controller=DifferentialIKControllerCfg(
                command_type="pose", use_relative_mode=True, ik_method="dls", ik_params={"lambda_val": 0.05},
            ),
        )
        self.scene.robot.actuators["arm"] = make_position_arm_drive(arm_joints, self.scene.robot.actuators["arm"])


@configclass
class DiffIKPPORunnerCfg(ContactManipulationPPORunnerCfg):
    experiment_name = "contact_manipulation_diffik"
    actor = ContactActorCfg(action_contract=DIFF_IK_ACTION_CONTRACT)
    critic = ContactCriticCfg(action_contract=DIFF_IK_ACTION_CONTRACT)
