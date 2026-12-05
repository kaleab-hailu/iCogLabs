"""Plot training loss of several runs on one chart and print a results table.

  python scripts/plot_runs.py runs/linear_w64 runs/cosine_w64 --out figures/loss_schedule.png
"""
import argparse
import csv
import json
import os

import matplotlib.pyplot as plt


def read_log(run_dir):
    with open(os.path.join(run_dir, "log.csv")) as f:
        return [{k: float(v) for k, v in row.items()} for row in csv.DictReader(f)]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("runs", nargs="+")
    p.add_argument("--out", default="figures/loss.png")
    args = p.parse_args()

    fig, ax = plt.subplots(figsize=(7, 4))
    print(f"{'run':<24}{'epochs':>7}{'final loss':>12}{'min/epoch':>11}{'total min':>11}")
    for run in args.runs:
        rows = read_log(run)
        name = os.path.basename(run.rstrip("/"))
        ax.plot([r["epoch"] for r in rows], [r["loss"] for r in rows], label=name)
        total = sum(r["epoch_seconds"] for r in rows) / 60
        print(f"{name:<24}{len(rows):>7}{rows[-1]['loss']:>12.4f}{total / len(rows):>11.1f}{total:>11.1f}")
        for f in sorted(os.listdir(os.path.join(run, "generated"))) if os.path.isdir(os.path.join(run, "generated")) else []:
            if f.endswith(".json"):
                with open(os.path.join(run, "generated", f)) as fh:
                    info = json.load(fh)
                print(f"    sampling {info['sampler']} {info['steps']} steps: {info['seconds']}s for {info['images']} images")
    ax.set_xlabel("epoch")
    ax.set_ylabel("average noise-prediction loss (MSE)")
    ax.legend()
    ax.grid(alpha=0.3)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    fig.savefig(args.out, dpi=150, bbox_inches="tight")
    print(f"Saved {args.out}")


if __name__ == "__main__":
    main()
