"""Small helpers: seeding, EMA, data loading, image grids and CSV logging."""
import csv
import os
import random

import numpy as np
import torch
import torchvision
import torchvision.transforms as T
from torch.utils.data import DataLoader, TensorDataset


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


@torch.no_grad()
def update_ema(ema_model: torch.nn.Module, model: torch.nn.Module, decay: float) -> None:
    """Keep a slowly moving average of the weights; it usually samples cleaner images."""
    for ema_p, p in zip(ema_model.parameters(), model.parameters()):
        ema_p.lerp_(p, 1.0 - decay)


def make_loader(dataset: str, data_dir: str, batch_size: int, workers: int, pin: bool) -> DataLoader:
    """CIFAR-10 scaled to [-1, 1]. 'fake' gives random images for quick tests without a download."""
    if dataset == "cifar10":
        tf = T.Compose([T.RandomHorizontalFlip(), T.ToTensor(), T.Normalize((0.5,) * 3, (0.5,) * 3)])
        ds = torchvision.datasets.CIFAR10(root=data_dir, train=True, download=True, transform=tf)
    elif dataset == "fake":
        ds = TensorDataset(torch.rand(256, 3, 32, 32) * 2 - 1, torch.zeros(256, dtype=torch.long))
    else:
        raise ValueError(f"Unknown dataset '{dataset}'")
    return DataLoader(ds, batch_size=batch_size, shuffle=True, num_workers=workers,
                      pin_memory=pin, drop_last=True)


def save_grid(images: torch.Tensor, path: str, nrow: int = 8) -> None:
    """Save images in [-1, 1] as one PNG grid."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    torchvision.utils.save_image((images + 1) / 2, path, nrow=nrow)


class CSVLogger:
    """Append one row per epoch so a run can be plotted (and resumed) later."""

    def __init__(self, path: str, fields: list[str]):
        self.path, self.fields = path, fields
        if not os.path.exists(path):
            with open(path, "w", newline="") as f:
                csv.DictWriter(f, fieldnames=fields).writeheader()

    def log(self, **row) -> None:
        with open(self.path, "a", newline="") as f:
            csv.DictWriter(f, fieldnames=self.fields).writerow(row)
