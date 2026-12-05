"""A small time-conditioned U-Net for 32x32 RGB images.

Input:  a noisy image x_t and its step t.  Output: the predicted noise (same shape).
Shape at width c (base_channels):
  32x32 x c  -> down -> 16x16 x 2c -> down -> 8x8 x 4c (middle) -> up -> 16x16 x 2c -> up -> 32x32 x c
Skip connections pass the 32x32 and 16x16 features straight across to the up path.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def timestep_embedding(t: torch.Tensor, dim: int, max_period: int = 10000) -> torch.Tensor:
    """Turn integer steps into vectors of sines and cosines (as in Transformers)."""
    half = dim // 2
    freqs = torch.exp(-math.log(max_period) * torch.arange(half, device=t.device, dtype=torch.float32) / max(half, 1))
    args = t.float()[:, None] * freqs[None]
    emb = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
    return F.pad(emb, (0, 1)) if dim % 2 else emb


def _groups(channels: int) -> int:
    for g in (32, 16, 8, 4, 2, 1):
        if channels % g == 0:
            return g
    return 1


class ResBlock(nn.Module):
    """Two convolutions with the step information added in between, plus a shortcut."""

    def __init__(self, in_ch: int, out_ch: int, time_dim: int):
        super().__init__()
        self.norm1 = nn.GroupNorm(_groups(in_ch), in_ch)
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, padding=1)
        self.time_proj = nn.Linear(time_dim, out_ch)
        self.norm2 = nn.GroupNorm(_groups(out_ch), out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, padding=1)
        self.skip = nn.Identity() if in_ch == out_ch else nn.Conv2d(in_ch, out_ch, 1)

    def forward(self, x, t_emb):
        h = self.conv1(F.silu(self.norm1(x)))
        h = h + self.time_proj(F.silu(t_emb))[:, :, None, None]   # tell the block which step it is
        h = self.conv2(F.silu(self.norm2(h)))
        return h + self.skip(x)


class UNet(nn.Module):
    def __init__(self, in_channels: int = 3, base_channels: int = 64, time_dim: int = 256):
        super().__init__()
        c1, c2, c3 = base_channels, base_channels * 2, base_channels * 4
        self.sinusoid_dim = base_channels
        self.time_mlp = nn.Sequential(nn.Linear(base_channels, time_dim), nn.SiLU(), nn.Linear(time_dim, time_dim))

        self.inp = nn.Conv2d(in_channels, c1, 3, padding=1)
        self.down1 = nn.ModuleList([ResBlock(c1, c1, time_dim), ResBlock(c1, c1, time_dim)])
        self.ds1 = nn.Conv2d(c1, c2, 4, stride=2, padding=1)
        self.down2 = nn.ModuleList([ResBlock(c2, c2, time_dim), ResBlock(c2, c2, time_dim)])
        self.ds2 = nn.Conv2d(c2, c3, 4, stride=2, padding=1)
        self.mid = nn.ModuleList([ResBlock(c3, c3, time_dim), ResBlock(c3, c3, time_dim)])
        self.us2 = nn.Conv2d(c3, c2, 3, padding=1)
        self.up2 = nn.ModuleList([ResBlock(c2 * 2, c2, time_dim), ResBlock(c2, c2, time_dim)])
        self.us1 = nn.Conv2d(c2, c1, 3, padding=1)
        self.up1 = nn.ModuleList([ResBlock(c1 * 2, c1, time_dim), ResBlock(c1, c1, time_dim)])
        self.out_norm = nn.GroupNorm(_groups(c1), c1)
        self.out = nn.Conv2d(c1, in_channels, 3, padding=1)

    def forward(self, x, t):
        t_emb = self.time_mlp(timestep_embedding(t, self.sinusoid_dim))
        x = self.inp(x)
        for block in self.down1:
            x = block(x, t_emb)
        skip1 = x
        x = self.ds1(x)
        for block in self.down2:
            x = block(x, t_emb)
        skip2 = x
        x = self.ds2(x)
        for block in self.mid:
            x = block(x, t_emb)
        x = self.us2(F.interpolate(x, size=skip2.shape[-2:], mode="nearest"))
        x = torch.cat([x, skip2], dim=1)
        for block in self.up2:
            x = block(x, t_emb)
        x = self.us1(F.interpolate(x, size=skip1.shape[-2:], mode="nearest"))
        x = torch.cat([x, skip1], dim=1)
        for block in self.up1:
            x = block(x, t_emb)
        return self.out(F.silu(self.out_norm(x)))


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
