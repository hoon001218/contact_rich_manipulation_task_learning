"""Sensor ablations shared by observation packing and policy normalization."""

import torch


def mask_sensor_history(history: torch.Tensor, setup: int | None) -> torch.Tensor:
    """Zero withheld measurements in every sample without changing raw sensor history."""
    if setup not in (4, 5, 6):
        return history
    # Wrench [31, 37), tactile including invalid-pad sentinels [37, 54).
    # Keep the preceding action [54, 66), including its six wrench commands.
    start = 37 if setup == 5 else 31
    end = 37 if setup == 4 else 54
    return torch.cat((history[..., :start], torch.zeros_like(history[..., start:end]), history[..., end:]), dim=-1)
