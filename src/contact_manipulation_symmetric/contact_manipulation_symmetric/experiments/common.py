"""Shared baseline for the reward/control experiments."""

from isaaclab.utils import configclass

from ..config.ur5e.ur5e_env_cfg import UR5eContactManipulationEnvCfg


@configclass
class ExperimentEnvCfg(UR5eContactManipulationEnvCfg):
    """Inherit the same reward and termination defaults as the training task."""
