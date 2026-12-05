# Study notes: DDPM from the ground up

Work through one stage at a time. For each: read the explanation, read the code it points to, then answer the questions **without looking**. If you can't, reread. A stage is done when you can explain it out loud in two minutes.

---

## Stage 0 — The big picture

**Idea.** Destroying an image with noise is easy. A diffusion model learns to *undo* that, one small step at a time. Once it can undo noise, you can start from pure random noise and "undo" your way to a brand-new image.

Two processes:
- **Forward (fixed, no learning):** clean image → add a little noise → … → after T = 1,000 steps, pure noise.
- **Reverse (learned):** pure noise → remove a little noise → … → a clean image.

**The trick that makes it trainable:** the network is never asked to make an image directly. It is asked one simple question again and again: *"here is a noisy image and how noisy it is (step t) — what noise was added?"*

**Code map.** `train.py` (loop) → `ddpm/diffusion.py` `training_loss` (one step) → `ddpm/model.py` `UNet` (the network) → `sample.py` (making images).

**Check yourself**
1. What is fixed and what is learned in a diffusion model?
2. What exactly does the network predict?
3. Trace one training step: which function is called, in what order?

---

## Stage 1 — Forward process and noise schedules

**Betas.** At each step t we add Gaussian noise with variance β_t (beta). The *schedule* is the list β_1 … β_T. Linear: β grows evenly from 0.0001 to 0.02.

**Alphas.** α_t = 1 − β_t is how much of the previous image survives one step.
**Alpha-bar.** ᾱ_t = α_1 × α_2 × … × α_t is how much of the **original** image survives after t steps. It starts near 1 and falls to near 0.

**The shortcut (closed form).** You don't need to add noise t times. You can jump straight there:

```
x_t = sqrt(ᾱ_t) · x_0  +  sqrt(1 − ᾱ_t) · ε        (ε = random noise)
```

That is `q_sample` in `diffusion.py`. It makes training fast: pick any t at random and compute x_t in one line.

**Cosine schedule.** With the linear schedule, ᾱ drops quickly, so images are mostly noise well before the end and many steps are "wasted" on near-pure noise. The cosine schedule sets ᾱ_t to follow a cosine curve that falls slowly at first, keeping recognisable detail for longer. See `cosine_beta_schedule` in `schedules.py`.

**Build.** Run `python scripts/visualize_noising.py` and study the figure: same image, same noise, two schedules.

**Check yourself**
1. In words, what does ᾱ_500 = 0.08 mean?
2. Why can training jump straight to any step t instead of adding noise step by step?
3. From the figure: at which step does the linear row become unrecognisable? The cosine row?
4. Why might keeping detail longer help the model learn?

---

## Stage 2 — The model: a time-conditioned U-Net

**Why a U-Net.** The output (predicted noise) has the same shape as the input image. A U-Net shrinks the image to understand the overall structure (32×32 → 16×16 → 8×8), then expands it back. **Skip connections** carry the fine detail from the down path straight to the up path, so it isn't lost.

**Why time conditioning.** Removing a little noise (t = 10) and a lot (t = 900) are different jobs. The network must know t. `timestep_embedding` turns the number t into a vector of sines and cosines; `time_mlp` processes it; every `ResBlock` adds it to its features (`time_proj`).

**ResBlock.** normalise → activate → convolve → add time → normalise → activate → convolve → add the shortcut. The shortcut (`skip`) lets information and gradients flow easily.

**Width.** `base_channels` (32 or 64) sets how many feature channels each layer has. Doubling width roughly quadruples parameters.

**Check yourself**
1. Sketch the U-Net from memory: the sizes at each level and where the skips go.
2. What would go wrong without skip connections?
3. What would go wrong if the model didn't know t?
4. Run `python -c "from ddpm import UNet, count_parameters; print(count_parameters(UNet(base_channels=32)), count_parameters(UNet(base_channels=64)))"`. Why is the ratio about 4×?

---

## Stage 3 — Training

**One step** (`training_loss`): take a batch of clean images → pick a random t for each → make x_t with `q_sample` → ask the model for the noise → loss = mean squared error between predicted and real noise.

**Mixed precision (AMP).** Uses 16-bit numbers on the GPU where safe: faster and less memory. `GradScaler` prevents tiny gradients from becoming zero in 16-bit.

**Gradient clipping.** Caps how big one update can be, so a rare bad batch can't wreck training.

**EMA (exponential moving average).** Keeps a second copy of the weights that moves slowly: `ema = 0.999 × ema + 0.001 × current`. It smooths out the noise of individual updates, so samples from the EMA weights are usually cleaner. Sampling uses EMA by default.

**Resume.** Free GPU sessions end. `last.pt` stores the model, EMA, optimiser and scaler so `--resume` continues exactly where it stopped.

**Check yourself**
1. Why is t chosen at random for each image in the batch?
2. Why can the loss look flat while the samples keep improving?
3. What does EMA do, and why sample from it instead of the raw weights?
4. What would be lost if the checkpoint saved only the model weights?

---

## Stage 4 — Sampling: making new images

**DDPM** (`sample_ddpm`): start from pure noise x_T. For t = T … 1: predict the noise, compute the mean of the slightly cleaner image, add a small amount of fresh noise (except at the last step). 1,000 model calls per image batch — slow.

**DDIM** (`sample_ddim`): uses the same trained model but takes big jumps. At each chosen step it estimates the clean image x_0 from the predicted noise, then jumps to a much earlier step. With 50 steps it is about 20× faster, and with η = 0 it is deterministic (same starting noise → same image).

**Check yourself**
1. Why does DDPM need all 1,000 steps?
2. How can DDIM skip steps without retraining the model?
3. From your timings: how much faster was DDIM, and could you see a quality difference?

---

## Stage 5 — Experiments

**Controlled comparison:** change one setting, keep the rest identical (seed, batch size, learning rate, epochs). The same seed means the same starting noise for sample grids, so differences come from the setting, not luck.

**Caution:** loss values from different schedules aren't directly comparable (they see different noise levels). Look at the samples as well.

**Check yourself**
1. What did each experiment show? One sentence each, with a number.
2. What surprised you?
3. What would you test next with more GPU time?

---

## Stage 6 — Presenting it

The README should let a stranger: understand the question, run it, see the results (table + figures), and read what you learned and the limits. Fill the Results and What I learned sections only from your own runs.

**Final check:** can you explain, without notes, (1) the forward process, (2) what the network predicts, (3) why a U-Net with time conditioning, (4) EMA, (5) DDPM vs DDIM, and (6) your three main findings?
