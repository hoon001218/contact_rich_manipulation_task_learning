"""Register the UR5e differential-IK contact manipulation project."""

import gymnasium as gym

TASK_ID = "Isaac-Contact-Manipulation-DiffIK-UR5e-v0"

gym.register(
    id=TASK_ID,
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.env_cfg:DiffIKEnvCfg",
        "rsl_rl_cfg_entry_point": f"{__name__}.config.ur5e.agents.rsl_rl_ppo_cfg:DiffIKPPORunnerCfg",
    },
)
