"""Quick checks that run on CPU in a few seconds:  python -m pytest -q"""
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ddpm.diffusion import GaussianDiffusion  # noqa: E402
from ddpm.model import UNet, count_parameters  # noqa: E402
from ddpm.schedules import cosine_beta_schedule, linear_beta_schedule  # noqa: E402


def test_schedules_are_valid():
    for betas in (linear_beta_schedule(1000), cosine_beta_schedule(1000)):
        assert betas.shape == (1000,)
        assert (betas > 0).all() and (betas < 1).all()


def test_alpha_bar_falls_from_one_to_near_zero():
    for name in ("linear", "cosine"):
        ab = GaussianDiffusion(1000, name).alpha_bars
        assert ab[0] > 0.99 and ab[-1] < 0.01
        assert (ab[1:] <= ab[:-1]).all()


def test_cosine_keeps_more_signal_early():
    lin, cos = GaussianDiffusion(1000, "linear").alpha_bars, GaussianDiffusion(1000, "cosine").alpha_bars
    assert cos[250] > lin[250]


def test_model_output_matches_input_shape():
    model = UNet(base_channels=32)
    x = torch.randn(2, 3, 32, 32)
    assert model(x, torch.tensor([0, 999])).shape == x.shape


def test_wider_model_has_more_parameters():
    assert count_parameters(UNet(base_channels=64)) > count_parameters(UNet(base_channels=32))


def test_one_training_step_reduces_nothing_to_nan():
    torch.manual_seed(0)
    model, d = UNet(base_channels=16), GaussianDiffusion(100, "cosine")
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    loss = d.training_loss(model, torch.rand(4, 3, 32, 32) * 2 - 1)
    loss.backward()
    opt.step()
    assert torch.isfinite(loss)


def test_samplers_return_images_in_range():
    model, d = UNet(base_channels=16), GaussianDiffusion(20, "linear")
    for out in (d.sample_ddpm(model, (2, 3, 32, 32), "cpu"), d.sample_ddim(model, (2, 3, 32, 32), "cpu", steps=5)):
        assert out.shape == (2, 3, 32, 32)
        assert out.min() >= -1 and out.max() <= 1
