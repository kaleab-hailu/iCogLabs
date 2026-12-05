"""Train a DDPM on CIFAR-10.

Each run gets its own folder:  runs/<run-name>/
  config.json            the settings used
  log.csv                one row per epoch: loss and time
  checkpoints/last.pt    everything needed to resume
  samples/epoch_XXX.png  sample grids during training

Example:
  python train.py --run-name linear_w64 --schedule linear --epochs 20
  python train.py --run-name linear_w64 --resume        # continue after a session ends
"""
import argparse
import copy
import json
import os
import time

import torch

from ddpm.diffusion import GaussianDiffusion
from ddpm.model import UNet, count_parameters
from ddpm.utils import CSVLogger, make_loader, save_grid, seed_everything, update_ema


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run-name", required=True)
    p.add_argument("--runs-dir", default="runs")
    p.add_argument("--dataset", default="cifar10", choices=["cifar10", "fake"])
    p.add_argument("--data-dir", default="data")
    p.add_argument("--schedule", default="linear", choices=["linear", "cosine"])
    p.add_argument("--timesteps", type=int, default=1000)
    p.add_argument("--base-channels", type=int, default=64)
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--ema-decay", type=float, default=0.999)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--sample-every", type=int, default=5, help="save a sample grid every N epochs")
    p.add_argument("--sample-steps", type=int, default=50, help="DDIM steps for the in-training grids")
    p.add_argument("--max-steps-per-epoch", type=int, default=0, help="limit batches per epoch (0 = all); for quick tests")
    p.add_argument("--resume", action="store_true", help="continue from runs/<run-name>/checkpoints/last.pt")
    return p.parse_args()


def main():
    args = parse_args()
    run_dir = os.path.join(args.runs_dir, args.run_name)
    ckpt_path = os.path.join(run_dir, "checkpoints", "last.pt")
    os.makedirs(os.path.dirname(ckpt_path), exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"
    seed_everything(args.seed)

    model = UNet(base_channels=args.base_channels).to(device)
    ema = copy.deepcopy(model).eval().requires_grad_(False)
    diffusion = GaussianDiffusion(args.timesteps, args.schedule).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    start_epoch = 1
    if args.resume:
        if not os.path.exists(ckpt_path):
            raise FileNotFoundError(f"No checkpoint to resume at {ckpt_path}")
        state = torch.load(ckpt_path, map_location=device, weights_only=False)
        saved = state["config"]
        for key in ("schedule", "timesteps", "base_channels"):
            if saved[key] != getattr(args, key):
                raise ValueError(f"--{key.replace('_', '-')} differs from the saved run ({saved[key]})")
        model.load_state_dict(state["model"])
        ema.load_state_dict(state["ema"])
        opt.load_state_dict(state["optimizer"])
        scaler.load_state_dict(state["scaler"])
        start_epoch = state["epoch"] + 1
        print(f"Resuming '{args.run_name}' from epoch {start_epoch}")
    else:
        if os.path.exists(ckpt_path):
            raise FileExistsError(f"Run '{args.run_name}' exists. Use --resume or another --run-name.")
        with open(os.path.join(run_dir, "config.json"), "w") as f:
            json.dump(vars(args), f, indent=2)

    loader = make_loader(args.dataset, args.data_dir, args.batch_size, args.workers, use_amp)
    logger = CSVLogger(os.path.join(run_dir, "log.csv"), ["epoch", "loss", "epoch_seconds", "images_seen"])

    print(f"Device: {torch.cuda.get_device_name(0) if use_amp else 'CPU'}")
    print(f"Schedule: {args.schedule} | width: {args.base_channels} | parameters: {count_parameters(model):,}")

    for epoch in range(start_epoch, args.epochs + 1):
        model.train()
        started, total, batches = time.time(), 0.0, 0
        for images, _ in loader:
            images = images.to(device, non_blocking=True)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
                loss = diffusion.training_loss(model, images)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)   # stop rare huge updates
            scaler.step(opt)
            scaler.update()
            update_ema(ema, model, args.ema_decay)

            total += loss.item()
            batches += 1
            if args.max_steps_per_epoch and batches >= args.max_steps_per_epoch:
                break

        seconds = time.time() - started
        avg = total / max(batches, 1)
        logger.log(epoch=epoch, loss=round(avg, 6), epoch_seconds=round(seconds, 1),
                   images_seen=epoch * batches * args.batch_size)
        print(f"Epoch {epoch}/{args.epochs}  loss {avg:.4f}  {seconds:.0f}s")

        torch.save({"epoch": epoch, "model": model.state_dict(), "ema": ema.state_dict(),
                    "optimizer": opt.state_dict(), "scaler": scaler.state_dict(), "config": vars(args)},
                   ckpt_path)

        if epoch % args.sample_every == 0 or epoch == args.epochs:
            g = torch.Generator(device=device).manual_seed(args.seed)   # same noise every time -> fair comparison
            samples = diffusion.sample_ddim(ema, (16, 3, 32, 32), device, steps=args.sample_steps, generator=g)
            save_grid(samples, os.path.join(run_dir, "samples", f"epoch_{epoch:03d}.png"), nrow=4)

    print(f"Done. Results in {run_dir}")


if __name__ == "__main__":
    main()
