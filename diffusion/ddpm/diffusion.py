"""The diffusion process: adding noise (forward) and removing it (reverse).

Forward:  x_t = sqrt(alpha_bar_t) * x_0 + sqrt(1 - alpha_bar_t) * noise
Training: the model sees x_t and t, and learns to predict the noise.
Reverse:  start from pure noise and use the model's predictions to step back
          to an image, either with all T DDPM steps or fewer DDIM steps.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from .schedules import get_beta_schedule


def _gather(values: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
    """Pick values[t] for each image in the batch, shaped to broadcast over (C, H, W)."""
    return values.gather(0, t).view(-1, 1, 1, 1)


class GaussianDiffusion(nn.Module):
    def __init__(self, timesteps: int = 1000, schedule: str = "linear"):
        super().__init__()
        self.timesteps = timesteps
        self.schedule = schedule

        betas = get_beta_schedule(schedule, timesteps)          # float64 for accuracy
        alphas = 1.0 - betas
        alpha_bars = torch.cumprod(alphas, dim=0)               # share of x_0 left at step t
        alpha_bars_prev = torch.cat([torch.ones(1, dtype=torch.float64), alpha_bars[:-1]])
        posterior_variance = betas * (1.0 - alpha_bars_prev) / (1.0 - alpha_bars)

        def buf(name, value):
            self.register_buffer(name, value.float())

        buf("betas", betas)
        buf("alphas", alphas)
        buf("alpha_bars", alpha_bars)
        buf("alpha_bars_prev", alpha_bars_prev)
        buf("sqrt_alpha_bars", torch.sqrt(alpha_bars))
        buf("sqrt_one_minus_alpha_bars", torch.sqrt(1.0 - alpha_bars))
        buf("posterior_variance", posterior_variance)

    # ---------- forward process ----------
    def q_sample(self, x0: torch.Tensor, t: torch.Tensor, noise: torch.Tensor | None = None):
        """Jump straight from a clean image x_0 to its noisy version x_t."""
        if noise is None:
            noise = torch.randn_like(x0)
        x_t = _gather(self.sqrt_alpha_bars, t) * x0 + _gather(self.sqrt_one_minus_alpha_bars, t) * noise
        return x_t, noise

    def training_loss(self, model: nn.Module, x0: torch.Tensor) -> torch.Tensor:
        """Pick a random step per image, add noise, and score the model's noise prediction."""
        t = torch.randint(0, self.timesteps, (x0.shape[0],), device=x0.device)
        x_t, noise = self.q_sample(x0, t)
        return F.mse_loss(model(x_t, t), noise)

    # ---------- reverse process ----------
    @torch.no_grad()
    def sample_ddpm(self, model: nn.Module, shape, device, generator: torch.Generator | None = None):
        """Original DDPM sampling: one model call for each of the T steps."""
        model.eval()
        x = torch.randn(shape, device=device, generator=generator)
        for step in reversed(range(self.timesteps)):
            t = torch.full((shape[0],), step, device=device, dtype=torch.long)
            eps = model(x, t)
            beta_t, alpha_t, alpha_bar_t = self.betas[step], self.alphas[step], self.alpha_bars[step]
            # Mean of p(x_{t-1} | x_t): remove the predicted noise, then rescale.
            mean = (x - beta_t / torch.sqrt(1.0 - alpha_bar_t) * eps) / torch.sqrt(alpha_t)
            if step > 0:
                z = torch.randn(shape, device=device, generator=generator)
                x = mean + torch.sqrt(self.posterior_variance[step]) * z
            else:
                x = mean
        return x.clamp(-1, 1)

    @torch.no_grad()
    def sample_ddim(self, model: nn.Module, shape, device, steps: int = 50,
                    generator: torch.Generator | None = None):
        """DDIM sampling (Song et al., 2021) with eta = 0: deterministic and far fewer steps.

        It reuses the same trained model. At each chosen step it estimates the
        clean image x_0, then moves directly to an earlier step.
        """
        model.eval()
        x = torch.randn(shape, device=device, generator=generator)
        seq = torch.linspace(self.timesteps - 1, 0, steps).long().tolist()
        for i, step in enumerate(seq):
            t = torch.full((shape[0],), step, device=device, dtype=torch.long)
            eps = model(x, t)
            alpha_bar_t = self.alpha_bars[step]
            x0_pred = ((x - torch.sqrt(1 - alpha_bar_t) * eps) / torch.sqrt(alpha_bar_t)).clamp(-1, 1)
            prev_step = seq[i + 1] if i + 1 < len(seq) else -1
            alpha_bar_prev = self.alpha_bars[prev_step] if prev_step >= 0 else torch.tensor(1.0, device=device)
            x = torch.sqrt(alpha_bar_prev) * x0_pred + torch.sqrt(1 - alpha_bar_prev) * eps
        return x.clamp(-1, 1)
