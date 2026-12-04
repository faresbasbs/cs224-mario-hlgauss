# Report section by Abdulaziz: Ablation (two-hot instead of HL-Gauss)

> Stand-in drafted by Fares from `hl_gauss.py`, `results/ablation_two_hot.md` and the replication runs, so the
> report is complete. Abdulaziz: replace or rewrite it in your own words; `report/build_report.py` picks up
> whatever is in this file.

## Ablation: remove the Gaussian smoothing (two-hot)

**What we removed.** HL-Gauss turns a scalar target y into a distribution over the bins by smoothing it with a
Gaussian. The ablation keeps everything else (network, bins, range, cross-entropy loss, Double DQN target, all
hyperparameters) and replaces only that projection with **two-hot**: all the mass goes to the two bin centres
around y, split so that the expectation is exactly y. This is the paper's own ablation (§3.1, Fig. 4) and is
selected with `--projection two_hot`; both projections live in `hl_gauss.py`.

**Why this is the right ablation.** The paper's argument is that classification helps *because* the smoothed
target shares information between neighbouring values. Two-hot is still classification with cross-entropy, so it
isolates the smoothing: if two-hot did as well as HL-Gauss, the gain would come from the loss alone.

**What a target looks like** (`results/figures/targets_ablation.png`, made by `plot_targets.py`). For a typical
target y = 103 (bin width 7.1):
- two-hot gives 2 bins non-zero mass (0.64 and 0.36);
- HL-Gauss with σ/ς = 0.75 spreads it over 4 bins with more than 1% each, peaking at 0.45.

Neither changes the value the network is trained towards (both have expectation y, up to the clipping at the
range's edges); they differ in how much the loss rewards predicting a *nearby* value.

**Implementation checks.** `python hl_gauss.py` tests both modes: rows sum to 1, the two-hot expectation equals
y, HL-Gauss peaks on y, is symmetric and keeps its mean near y, and targets outside [v_min, v_max] are clipped instead of becoming NaN.

**Runs.** 3 seeds × 2M steps from scratch, identical to the full method otherwise. Run by Marwan on an RTX 5070
(171 min for the 3 seeds), and again independently by Fares on an RTX 4070 SUPER to check the result.

**Results** (in-training evaluation, one game from 1-1 with 3 lives every 50k steps):

| Run | Last 10 games, stages cleared (per seed) | All 40 games | Games reaching 1-3 (of 120) |
|---|---|---|---|
| HL-Gauss, σ/ς = 0.75 | **1.30** (1.3, 1.2, 1.4) | 1.05 | 18 |
| Two-hot (Marwan) | 0.87 (0.8, 0.8, 1.0) | 0.80 | 0 |
| Two-hot (replication, Fares) | 0.90 (1.0, 0.7, 1.0) | 0.85 | 0 |

- Removing the smoothing costs about a third of the progress: two-hot plateaus at clearing 1-1 and never reaches
  1-3 in 240 evaluation games across both sets, while HL-Gauss reaches it 18 times.
- The two independent sets agree to within 0.03 stages, so the gap is not a seed effect.
- On the held-out stage 2-1, two-hot gets the shortest distance (x ≈ 689 greedy, 912 with ε = 0.05, vs. 903 and
  1024 for HL-Gauss).
- The value range was not the problem: at most 0.002% of targets were clipped.
- Two-hot is also worse than the Huber baseline (1.73), which matches the paper's online-DQN finding that
  two-hot can be worse than regression.

**Conclusion.** The Gaussian smoothing is the part of HL-Gauss that matters: classification with an unsmoothed
target is clearly worse. This reproduces claim C2.
