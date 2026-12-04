# Report section by Almothana: Value range and variation (σ/ς = 0.25)

> Stand-in drafted by Fares from `results/variation_sigma025.md`, `results/value_range.txt`, CONTRACT.md §4 and
> the replication runs, so the report is complete. Almothana: replace or rewrite it in your own words;
> `report/build_report.py` picks up whatever is in this file.

## Variation: a narrower Gaussian, σ/ς = 0.25 instead of 0.75

**First, the value range** (a change to adapt the method to Mario). HL-Gauss needs a fixed range for its bins, and
the paper's [-10, 10] assumes clipped Atari rewards. We changed it to **[-60, 660]** because we measured Mario's
discounted returns (γ = 0.9, `measure_returns.py`, 100k steps each): −49 to 115 under random play and −47 to 577
under `pretrained.pt` with 5% random actions (`results/value_range.txt`). At most 0.007% of training targets
fell outside it in any run. Training starts at 1-1; no run got past 1-3, so 2-1 is a true held-out stage.

**Why σ.** σ is the one new hyperparameter HL-Gauss adds besides the range. The paper claims that a wide range
of σ/ς works and always beats two-hot (§5.1.2, Fig. 13; claim C4). We test the narrow end, σ/ς = 0.25, against
the paper's default 0.75. Everything else is unchanged (`--sigma-ratio 0.25`).

**What it changes** (`plot_targets.py`). For a target y = 103:
- σ/ς = 0.75 spreads the mass over 4 bins (peak 0.45);
- σ/ς = 0.25 puts it on 2 bins (0.70 and 0.30), almost exactly like two-hot.

So at this width the Gaussian is narrower than a bin, and σ/ς = 0.25 behaves almost like the ablation (Figure in
§5). The predicted entropy agrees: about 1.3 nats for 0.75, 0.65 for 0.25 and 0.85 for two-hot.

**Runs.** 3 seeds × 2M steps from scratch. Run by Almothana on an RTX 5070 under WSL2 (286 min), and again
independently by Fares on an RTX 4070 SUPER.

**Results** (in-training evaluation, one game from 1-1 with 3 lives every 50k steps):

| Run | Last 10 games, stages cleared (per seed) | All 40 games | Games reaching 1-3 (of 120) |
|---|---|---|---|
| σ/ς = 0.75 (full method) | **1.30** (1.3, 1.2, 1.4) | 1.05 | 18 |
| σ/ς = 0.25 (Almothana) | 0.97 (1.0, 0.9, 1.0) | 0.88 | 3 |
| σ/ς = 0.25 (replication, Fares) | 1.00 (1.1, 0.9, 1.0) | 0.84 | 2 |
| Two-hot ablation, for reference | 0.87–0.90 | 0.80–0.85 | 0 |

- The narrower Gaussian loses most of HL-Gauss's advantage over two-hot: 0.97–1.00 vs. 1.30, and only 0.1 above
  two-hot.
- The two independent sets agree to within 0.03 stages.
- On the held-out stage 2-1 it reaches x ≈ 939 greedy and 915 with ε = 0.05, about the same as HL-Gauss.

**Conclusion.** The ordering is σ/ς 0.75 > 0.25 > two-hot in both sets of runs, so more smoothing helps, but the
claim that a *wide* range of σ/ς works only partly holds: at 0.25 the Gaussian is so narrow that it is nearly
two-hot. σ should be chosen relative to the bin width, and on Mario's wide range the default 0.75 is the safe
choice.
