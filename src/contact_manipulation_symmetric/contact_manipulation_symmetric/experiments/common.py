"""Shared baseline for the reward/control experiments."""

from isaaclab.utils import configclass

from .. import mdp
from ..config.ur5e.ur5e_env_cfg import UR5eContactManipulationEnvCfg


@configclass
class ExperimentEnvCfg(UR5eContactManipulationEnvCfg):
    """Keep the historical comparisons on their original contact-only progress."""

    def __post_init__(self):
        super().__post_init__()
        # Each variant already selects its own contact-only relocation term.
        self.mdp.wrap_progress_records = False
        self.rewards.clearance.func = mdp.clearance_contact_improvement
        self.rewards.blocker_unwrapped_motion.weight = 0.0
        self.rewards.blocker_reentry = None
