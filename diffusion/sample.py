"""Generate images from a trained run and time how long it takes.

  python sample.py --run-dir runs/linear_w64 --sampler ddpm
  python sample.py --run-dir runs/linear_w64 --sampler ddim --steps 50
"""
import argparse
import json
import os
import time

import torch

from ddpm.diffusion import GaussianDiffusion
from ddpm.model import UNet
from ddpm.utils import save_grid


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run-dir", required=True)
    p.add_argument("--sampler", default="ddim", choices=["ddpm", "ddim"])
    p.add_argument("--steps", type=int, default=50, help="DDIM steps (DDPM always uses all timesteps)")
    p.add_argument("--num-images", type=int, default=64)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--use-raw", action="store_true", help="use the raw weights instead of the EMA weights")
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    state = torch.load(os.path.join(args.run_dir, "checkpoints", "last.pt"), map_location=device, weights_only=False)
    cfg = state["config"]

    model = UNet(base_channels=cfg["base_channels"]).to(device)
    model.load_state_dict(state["model"] if args.use_raw else state["ema"])
    diffusion = GaussianDiffusion(cfg["timesteps"], cfg["schedule"]).to(device)

    g = torch.Generator(device=device).manual_seed(args.seed)
    shape = (args.num_images, 3, 32, 32)
    if device.type == "cuda":
        torch.cuda.synchronize()
    started = time.time()
    if args.sampler == "ddpm":
        images = diffusion.sample_ddpm(model, shape, device, generator=g)
        steps = cfg["timesteps"]
    else:
        images = diffusion.sample_ddim(model, shape, device, steps=args.steps, generator=g)
        steps = args.steps
    if device.type == "cuda":
        torch.cuda.synchronize()
    seconds = time.time() - started

    name = f"{args.sampler}_{steps}steps_seed{args.seed}"
    out = os.path.join(args.run_dir, "generated", f"{name}.png")
    save_grid(images, out, nrow=8)
    with open(os.path.join(args.run_dir, "generated", f"{name}.json"), "w") as f:
        json.dump({"sampler": args.sampler, "steps": steps, "images": args.num_images,
                   "seconds": round(seconds, 2), "epoch": state["epoch"]}, f, indent=2)
    print(f"{args.num_images} images, {args.sampler} {steps} steps: {seconds:.1f}s -> {out}")


if __name__ == "__main__":
    main()
