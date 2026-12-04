# Slides by Fares: paper and method (2 slides, about 2 minutes)

These are slides 2 and 3 of the team deck (`slides/HL-Gauss_on_Super_Mario.pdf`, sources in `slides/source/`). This file has the longer version of what to say.

---

## Slide 1: Stop regressing. Learn values by classification

**Content**
- Paper: Farebrother et al., *Stop Regressing*, ICML 2024
- Normal DQN: the Q-network is regressed onto the target y with a Huber/MSE loss
- HL-Gauss does this instead:
  1. Split values [v_min, v_max] into m bins; for each action the network predicts a probability for each bin
  2. Q = the expected value under those probabilities
  3. Target y → Gaussian N(y, σ²) → probability per bin
  4. Train with **cross-entropy**
- Claims: beats regression (C1), beats two-hot (C2), works for a wide range of σ (C4)

**Visual:** a simple diagram:

    scalar target y ──► Gaussian N(y, σ²) ──► mass per bin ──► cross-entropy ◄── softmax(logits) ◄── network
                          σ = 0.75 × bin width

**What to say:** With regression, the loss gets bigger as the target gets bigger, and it has to chase targets that
are noisy and keep moving. With classification the loss is bounded, and the Gaussian spreads the target over nearby
bins, so the network learns that neighbouring values are similar. Two-hot is the same idea without that spreading.

---

## Slide 2: What we changed for Mario

**Content**
- Only the last layer and the loss change: 512 → 8 actions × 101 bins, and cross-entropy instead of Huber.
  Everything else (CNN, Double DQN target, all hyperparameters) is the same as the baseline.
- Value range **[-60, 660]**: Mario's reward isn't clipped (+500 per flag). The returns we measured were in [-49, 577].
- **101 bins** (the paper uses 51), so one bin (~7) is smaller than what a single step can earn
- **Target clipping**: the paper's code gives NaN far outside the range. Fewer than 0.007% of targets got clipped.
- Something we noticed: an untrained network starts at Q ≈ 253 (the middle of the range) and only settles at ≈ 110
  after ~300k steps

**Visual:** `results/fig_q_mean.png` (the starting Q coming down), or the left panel of `results/figures/train_metrics.png`

**What to say:** It's a fair comparison because the baseline and our method share every setting except the loss.
The high starting Q is a real side effect of the method here, but it's gone after about 3% of training.

---

## Optional demo slide: watch them play

`videos/` has one game per agent (`python record_games.py`), and `videos/index.html` shows them side by side. The
games are deterministic, so the videos show exactly what `verify.py` scores.
