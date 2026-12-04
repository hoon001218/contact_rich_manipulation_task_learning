"""Playback compatibility for earlier DiffIK checkpoints with split exploration."""

import math

from torch import nn
from rsl_rl.modules.distribution import GaussianDistribution


class DiffIKGaussianDistribution(GaussianDistribution):
    """Initialize the six arm outputs separately from the six hand outputs."""

    def __init__(self, output_dim, init_std=1.0, arm_init_std=0.05, std_type="scalar"):
        if output_dim != 12 or not math.isfinite(arm_init_std) or arm_init_std <= 0:
            raise ValueError("DiffIK requires 12 action channels and a positive arm exploration standard deviation.")
        super().__init__(output_dim, init_std=init_std, std_type=std_type)
        if std_type == "scalar":
            nn.init.constant_(self.std_param[:6], arm_init_std)
        else:
            nn.init.constant_(self.log_std_param[:6], math.log(arm_init_std))

    def init_mlp_weights(self, mlp):
        # The initial deterministic arm command holds the current sensor pose.
        nn.init.zeros_(mlp[-1].weight[:6])
        nn.init.zeros_(mlp[-1].bias[:6])
