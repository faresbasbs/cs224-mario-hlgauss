# Slides by Fares: paper and method (2 slides, about 2 minutes)

These are now slides 2 and 3 of the team deck (`slides/HL-Gauss_on_Super_Mario.pdf`, sources in `slides/source/`). This file keeps the longer talking points.

---

## Slide 1: Stop regressing. Learn values by classification

**Content**
- Paper: Farebrother et al., *Stop Regressing*, ICML 2024
- Standard DQN: Q-network regresses onto the target y with the Huber/MSE loss
- HL-Gauss instead:
  1. Split values [v_min, v_max] into m bins; for each action the network outputs a distribution over the bins
  2. Q = expected value of that distribution
  3. Target y → Gaussian N(y, σ²) → mass per bin
  4. Train with **cross-entropy**
- Claims: beats regression (C1), beats two-hot (C2), works for a wide range of σ (C4)

**Visual:** a simple diagram:

    scalar target y ──► Gaussian N(y, σ²) ──► mass per bin ──► cross-entropy ◄── softmax(logits) ◄── network
                          σ = 0.75 × bin width

**Speaker notes:** Regression losses grow with the size of the target and suffer from noisy, moving targets.
Classification has a bounded loss and uses the fact that neighbouring bins hold similar values, which is the
point of the Gaussian smoothing. Two-hot is the same idea without smoothing.

---

## Slide 2: What we changed for Mario

**Content**
- Only the last layer and the loss change: 512 → 8 actions × 101 bins, cross-entropy instead of Huber.
  Everything else (CNN, Double DQN target, all hyperparameters) is identical to the baseline.
- Value range **[-60, 660]**: Mario's reward is not clipped (+500 per flag). Measured returns fall in [-49, 577].
- **101 bins** (paper: 51), so a bin (~7) is smaller than one step's reward
- **Target clipping**: the paper's code gives NaN far outside the range. Clipped targets < 0.007%.
- Observation: an untrained network starts at Q ≈ 253 (middle of the range); it settles at ≈ 110 after ~300k steps

**Visual:** `results/fig_q_mean.png` (initial-Q drop), or the left panel of `results/figures/train_metrics.png`

**Speaker notes:** The comparison is fair because the baseline and our method share every setting except the
loss. The optimistic start is a real cost of the method in our setting. It disappears after about 3% of training.

---

## Optional demo slide: watch them play

`videos/` has one game per agent (`python record_games.py`). The side-by-side page is `videos/index.html`. The games
are deterministic, so the videos show exactly what `verify.py` scores.
