# DDPM Lab: a diffusion model from scratch, and what changes its results

A small denoising diffusion model (DDPM) trained from scratch on CIFAR-10, built to understand the foundations behind modern image and video generators, and to test, with controlled experiments, how the noise schedule, model width, training length and sampler change the results.

Built by Kaleab Hailu Teshome as a follow-up to an internship with the AI Video Generation team at iCog Labs (2026). Code written with AI assistance; the experiments, analysis and write-up are my own.

> **Results:** to be filled in from the runs below. See [Results](#results).

## What is inside

| File | What it does |
|---|---|
| `ddpm/schedules.py` | Linear and cosine noise schedules |
| `ddpm/diffusion.py` | Forward noising, the training loss, DDPM sampling (1,000 steps) and DDIM sampling (few steps) |
| `ddpm/model.py` | A small time-conditioned U-Net for 32×32 images |
| `ddpm/utils.py` | Seeding, EMA, data loading, image grids, CSV logging |
| `train.py` | Training with resume, per-epoch logging and sample grids |
| `sample.py` | Generate images and time the sampler |
| `scripts/visualize_noising.py` | Figure: one image noised under both schedules |
| `scripts/plot_runs.py` | Figure and table comparing runs |
| `tests/test_ddpm.py` | Fast CPU checks |
| `docs/LEARNING.md` | Study notes: every concept mapped to the code, with self-check questions |
| `STRUGGLE_LOG.md` | Problems met, what I tried, what worked |

## Run it on Kaggle

1. New notebook → Settings → Accelerator: **GPU T4 x2** (one GPU is used) → Internet **on**.
2. Upload this folder as a dataset, or clone it from GitHub, then:

```python
!cp -r /kaggle/input/ddpm-lab /kaggle/working/ddpm-lab   # if uploaded as a dataset
%cd /kaggle/working/ddpm-lab
!pip install -q -r requirements.txt
!python -m pytest -q                                     # fast checks
!python train.py --run-name smoke --epochs 1             # measure time per epoch first
```

3. Kaggle sessions end. Re-run the same command with `--resume` to continue:

```python
!python train.py --run-name linear_w64 --schedule linear --epochs 20 --resume
```

4. Before a session ends, download `runs/` (or save the notebook version with outputs).

Quick test without a GPU or download: `python train.py --run-name test --dataset fake --epochs 2 --max-steps-per-epoch 2 --timesteps 50 --base-channels 16 --sample-steps 5`

## Experiments

Change one thing at a time; keep everything else (seed, batch size, learning rate) the same.

| # | Question | Runs |
|---|---|---|
| 1 | Does the schedule matter? | `linear_w64` vs `cosine_w64`, 20 epochs each |
| 2 | Does model width matter? | `linear_w32` vs `linear_w64`, 20 epochs |
| 3 | How does quality grow with training? | grids at epochs 5, 20 (and 50 if GPU time allows) from `linear_w64` |
| 4 | How much faster is DDIM, and what does it cost? | `sample.py --sampler ddpm` vs `--sampler ddim --steps 50` on the best run |

```bash
python train.py --run-name linear_w64 --schedule linear --base-channels 64 --epochs 20
python train.py --run-name cosine_w64 --schedule cosine --base-channels 64 --epochs 20
python train.py --run-name linear_w32 --schedule linear --base-channels 32 --epochs 20
python sample.py --run-dir runs/linear_w64 --sampler ddpm
python sample.py --run-dir runs/linear_w64 --sampler ddim --steps 50
python scripts/visualize_noising.py
python scripts/plot_runs.py runs/linear_w64 runs/cosine_w64 --out figures/loss_schedule.png
python scripts/plot_runs.py runs/linear_w32 runs/linear_w64 --out figures/loss_width.png
```

Note on loss: the loss compares predicted and real noise. Runs with different schedules see different noise levels, so their losses are not directly comparable. Judge them by the samples too.

## Results

*(fill in after the runs)*

| Run | Parameters | Epochs | Final loss | Minutes per epoch | Notes on samples |
|---|---|---|---|---|---|
| linear_w64 | | | | | |
| cosine_w64 | | | | | |
| linear_w32 | | | | | |

| Sampler | Steps | Seconds for 64 images | Visible difference |
|---|---|---|---|
| DDPM | 1,000 | | |
| DDIM | 50 | | |

Figures: `figures/noising.png`, `figures/loss_schedule.png`, `figures/loss_width.png`, sample grids in `runs/*/samples/`.

## What I learned

*(3–5 sentences after the experiments)*

## Limitations

- 32×32 CIFAR-10 images: a learning setting, not production image quality.
- No quantitative image-quality score (such as FID); comparisons are by loss, timing and visual inspection.
- One seed per configuration because of GPU limits.

## References

- Ho, Jain, Abbeel (2020). Denoising Diffusion Probabilistic Models.
- Nichol, Dhariwal (2021). Improved Denoising Diffusion Probabilistic Models (cosine schedule).
- Song, Meng, Ermon (2021). Denoising Diffusion Implicit Models (DDIM).
