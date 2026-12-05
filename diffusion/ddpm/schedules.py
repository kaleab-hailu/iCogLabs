"""Noise schedules: how much noise is added at each diffusion step.

A schedule is a list of T values beta_1..beta_T. beta_t is the variance of the
noise added at step t. Everything else (alphas, alpha_bars) is derived from it
in diffusion.py.
"""
import math

import torch


def linear_beta_schedule(timesteps: int, beta_start: float = 1e-4, beta_end: float = 0.02) -> torch.Tensor:
    """Original DDPM schedule (Ho et al., 2020): betas grow linearly."""
    return torch.linspace(beta_start, beta_end, timesteps, dtype=torch.float64)


def cosine_beta_schedule(timesteps: int, s: float = 0.008) -> torch.Tensor:
    """Cosine schedule (Nichol & Dhariwal, 2021).

    Instead of choosing betas directly, it chooses alpha_bar(t) - the share of
    the original image left at step t - to follow a cosine curve. That curve
    falls slowly at the start, so images keep their detail for longer than with
    the linear schedule. betas are then recovered from consecutive alpha_bars.
    """
    steps = torch.arange(timesteps + 1, dtype=torch.float64)
    f = torch.cos(((steps / timesteps) + s) / (1 + s) * math.pi / 2) ** 2
    alpha_bars = f / f[0]
    betas = 1 - (alpha_bars[1:] / alpha_bars[:-1])
    return betas.clamp(max=0.999)  # avoid a beta of 1 at the very end


def get_beta_schedule(name: str, timesteps: int) -> torch.Tensor:
    if name == "linear":
        return linear_beta_schedule(timesteps)
    if name == "cosine":
        return cosine_beta_schedule(timesteps)
    raise ValueError(f"Unknown schedule '{name}'. Use 'linear' or 'cosine'.")
