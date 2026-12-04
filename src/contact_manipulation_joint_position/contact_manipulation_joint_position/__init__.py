"""Register the joint-position project without importing simulation code."""

import gymnasium as gym

TASK_ID = "Isaac-Contact-Manipulation-JointPosition-UR5e-v0"

gym.register(
    id=TASK_ID,
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.env_cfg:JointPositionEnvCfg",
        "rsl_rl_cfg_entry_point": f"{__name__}.env_cfg:JointPositionPPORunnerCfg",
    },
)
