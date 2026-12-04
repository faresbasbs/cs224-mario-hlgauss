# Variation results (HL-Gauss with σ/ς = 0.25, 3 seeds)

Owner: Almothana. Runs finished Fri 4 Dec, 02:36.

**Why:** we changed σ/ς (σ divided by the bin width) from 0.75 to 0.25 to test the paper's claim that HL-Gauss
works across a wide range of σ/ς (paper §5.1.2, Fig. 13; claim C4 in `docs/paper_notes.md`). Everything else is
the full method's setup.

**Result:** averaged over the last 10 test games of each seed, σ/ς = 0.25 beats **0.97 levels** per game. The
baseline beats 1.73 and the two-hot ablation beats 0.87. Only 3 of its 120 test games reached 1-3.

| Seed | Final model: levels beaten | Final model: score | Best test game: levels beaten | Average levels, last 10 test games | Test games that reached 1-3 |
|---|---|---|---|---|---|
| 0 | 1 | 19,550 | 1 | 1.0 | 0 of 40 |
| 1 | 1 | 21,300 | 2 | 0.9 | 1 of 40 |
| 2 | 1 | 18,850 | 2 | 1.0 | 2 of 40 |

| All 120 test games (3 seeds) | Baseline | Two-hot ablation | σ/ς = 0.25 |
|---|---|---|---|
| Average levels beaten | 1.32 | 0.80 | 0.88 |
| Games that beat 2 / 1 / 0 levels | 53 / 52 / 15 | 0 / 96 / 24 | 3 / 100 / 17 |

- **How it was measured:** the final-model columns come from `verify.py` on `final.pt`. The others come from
  `eval.csv` (one test game every 50k steps, starting at 1-1 with 3 lives). Baseline and ablation numbers are
  recomputed from the CSVs in `baseline.md` and `ablation_two_hot.md`, and they match those files.
- **The score range was fine:** at most 0.007% of training targets fell outside `[-60, 660]`, and 0% at the end
  of every seed.
- **This doesn't test claim C4 yet.** That needs the full method (σ/ς = 0.75) on the same figures. Its
  `eval.csv` / `train_metrics.csv` aren't in `results/` yet. With 3 seeds, σ/ς = 0.25 and the two-hot ablation
  are too close to tell apart.
- **Nothing was chosen with 1-3.** No checkpoint selection: every number comes from the fixed test schedule or
  `final.pt`. Held-out evaluation is Alqaseem's step.

## Files

| File | What's in it |
|---|---|
| `training/sigma025_seed<N>/train_metrics.csv` | Training numbers, averaged over every 10k steps (200 rows) |
| `training/sigma025_seed<N>/eval.csv` | Test game results, every 50k steps (40 rows) |

- To plot these files, use `python plot_results.py --runs results/training`. It already has a colour and label
  for `sigma025`.
- Saved models and logs are too big for git. Alqaseem has them as a zip (`final.pt`, both CSVs and the training
  log for each seed). Ask Almothana if you need them.

## How to reproduce

| Setting | Value |
|---|---|
| Code | commit `2bbbb7c` |
| Command | `bash local/run_seeds.sh "0 1 2" --sigma-ratio 0.25 --name sigma025 --steps 2000000 --v-min -60 --v-max 660` |
| Start | from scratch, ε from 1.0 |
| Machine | RTX 5070 (Almothana's PC, WSL2 Ubuntu), all 3 seeds at once, `OMP_NUM_THREADS=5` |
| Packages | Python 3.13, `torch 2.14.1+cu130`, `numpy 2.3.5`, `nes-py 9.0.1+cs224f26.4` |
| Time | 286 minutes for all 3 seeds (Thu 3 Dec 21:50 to Fri 4 Dec 02:36) |

These runs were slower than the ablation on Marwan's RTX 5070 (171 minutes): about 116 steps/s per run. Profiling
showed each run waiting on the GPU at every update (`hlgauss_ddqn.py:168` copies the metrics to the CPU), and that
round-trip is slow under WSL2. The step count is the same, so the results are comparable.
