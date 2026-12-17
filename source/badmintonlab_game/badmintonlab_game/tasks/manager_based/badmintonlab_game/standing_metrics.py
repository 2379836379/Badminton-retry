"""Tensor-only standing criteria shared by rewards, termination and evaluation."""

import math

import torch


def fallen(height: torch.Tensor, gravity_b: torch.Tensor, minimum_height: float, maximum_tilt_deg: float):
    """Detect low roots or excessive tilt, including upside-down poses."""
    return (height < minimum_height) | (-gravity_b[..., 2] < math.cos(math.radians(maximum_tilt_deg)))


def posture_score(height: torch.Tensor, gravity_b: torch.Tensor, target_height: float):
    """Smooth upright/height objective; a stationary fallen robot cannot score well."""
    height_error = ((height - target_height) / 0.12).square()
    tilt_error = (1.0 + gravity_b[..., 2]).clamp_min(0.0) / 0.1
    return torch.exp(-height_error - tilt_error)


def standing_success(
    ever_fallen: torch.Tensor,
    ever_supported: torch.Tensor,
    max_drift: torch.Tensor,
    complete: torch.Tensor,
    maximum_drift: float,
):
    """Success requires a full horizon, no fall/support, and bounded displacement."""
    return complete.unsqueeze(-1) & ~ever_fallen & ~ever_supported & (max_drift <= maximum_drift)
