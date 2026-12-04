# Ablation results (two-hot instead of HL-Gauss, 3 seeds)

Run by Marwan (the ablation is owned by Abdulaziz). Runs finished Fri 4 Dec.

**Result:** averaged over the last 10 test games of each seed, the ablation beats **0.87 levels** per game. The
baseline beats 1.73. No ablation seed beat 1-2 in a test game.

| Seed | Final model: levels beaten | Final model: score | Best test game: levels beaten | Average levels, last 10 test games | Test games that reached 1-3 |
|---|---|---|---|---|---|
| 0 | 1 | 21,850 | 1 | 0.8 | 0 of 40 |
| 1 | 1 | 20,750 | 1 | 0.8 | 0 of 40 |
| 2 | 1 | 22,600 | 1 | 1.0 | 0 of 40 |

| All 120 test games (3 seeds) | Baseline | Ablation |
|---|---|---|
| Average levels beaten | 1.32 | 0.80 |
| Games that beat 2 / 1 / 0 levels | 53 / 52 / 15 | 0 / 96 / 24 |

- **How it was measured:** the final-model columns come from `verify.py` on `final.pt`. The others come from
  `eval.csv` (one test game every 50k steps, starting at 1-1 with 3 lives). Baseline numbers are in `baseline.md`.
- **The score range was fine:** almost no training targets (at most 0.002%) fell outside `[-60, 660]`.
- **This doesn't tell us how HL-Gauss does.** That needs the full-method runs. Also, 3 seeds is a small sample.

## Files

| File | What's in it |
|---|---|
| `training/two_hot_seed<N>/train_metrics.csv` | Training numbers, averaged over every 10k steps (200 rows) |
| `training/two_hot_seed<N>/eval.csv` | Test game results, every 50k steps (40 rows) |

- To plot these files, use `python plot_results.py --runs results/training`.
- Saved models are too big for git. Ask Marwan for them.

## How to reproduce

| Setting | Value |
|---|---|
| Code | commit `2bbbb7c` |
| Command | `bash local/run_seeds.sh "0 1 2" --projection two_hot --steps 2000000 --v-min -60 --v-max 660` |
| Start | from scratch, ε from 1.0 |
| Machine | RTX 5070, all 3 seeds at once, `OMP_NUM_THREADS=5` (the baseline's PC) |
| Packages | Python 3.13, `torch 2.14.1+cu130`, `numpy 2.3.5`, `nes-py 9.0.1+cs224f26.4` |
| Time | 171 minutes for all 3 seeds |
