"""Stage 1 figure: one image noised at several steps under the linear and cosine schedules,
plus how much of the original image (alpha_bar) is left at each step.

  python scripts/visualize_noising.py            # uses a CIFAR-10 image
  python scripts/visualize_noising.py --fake     # random image, no download
"""
import argparse
import os
import sys

import matplotlib.pyplot as plt
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ddpm.diffusion import GaussianDiffusion  # noqa: E402
from ddpm.utils import make_loader  # noqa: E402


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--fake", action="store_true")
    p.add_argument("--out", default="figures/noising.png")
    p.add_argument("--steps", type=int, nargs="+", default=[0, 100, 250, 500, 750, 999])
    args = p.parse_args()

    loader = make_loader("fake" if args.fake else "cifar10", "data", 1, 0, False)
    x0, _ = next(iter(loader))
    torch.manual_seed(0)
    noise = torch.randn_like(x0)   # same noise for both rows, so only the schedule differs

    schedules = ["linear", "cosine"]
    fig, axes = plt.subplots(len(schedules) + 1, len(args.steps), figsize=(2 * len(args.steps), 6.5))
    for row, name in enumerate(schedules):
        d = GaussianDiffusion(1000, name)
        for col, step in enumerate(args.steps):
            x_t, _ = d.q_sample(x0, torch.tensor([step]), noise)
            axes[row, col].imshow(((x_t[0] + 1) / 2).clamp(0, 1).permute(1, 2, 0))
            axes[row, col].set_axis_off()
            axes[row, col].set_title(f"{name}, t={step}", fontsize=9)
        axes[-1, 0].plot(d.alpha_bars.numpy(), label=name)
    for ax in axes[-1, 1:]:
        ax.remove()
    curve = axes[-1, 0]
    curve.set_position([0.1, 0.06, 0.8, 0.22])
    curve.set_xlabel("step t")
    curve.set_ylabel("alpha_bar (share of image left)")
    curve.legend()

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    fig.savefig(args.out, dpi=150, bbox_inches="tight")
    print(f"Saved {args.out}")


if __name__ == "__main__":
    main()
