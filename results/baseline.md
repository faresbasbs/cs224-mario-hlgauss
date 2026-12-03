# Baseline results (Huber Double DQN, 3 seeds)

Owner: Marwan. Runs finished Thu 3 Dec.

**Result:** averaged over the last 10 test games of each seed, the baseline beats **1.73 levels** per game. No seed
ever beat 1-3.

| Seed | Final model: levels beaten | Final model: score | Best test game: levels beaten | Average levels, last 10 test games | Test games that reached 1-3 |
|---|---|---|---|---|---|
| 0 | 1 | 22,400 | 2 | 1.7 | 15 of 40 |
| 1 | 2 | 39,450 | 2 | 1.7 | 18 of 40 |
| 2 | 2 | 36,600 | 2 | 1.8 | 20 of 40 |

- **How it was measured:** the first two result columns come from `verify.py` on `final.pt`. The others come from
  `eval.csv` (one test game every 50k steps, starting at 1-1 with 3 lives).
- **Single games jump around.** Seed 0's final model beat only 1 level, but its last-10 average matches seed 1's.
  Compare methods with averages, not final games.
- **1-3 isn't unseen.** All 3 seeds reached it in test games, and training starts at 1-1 and continues into later
  levels.

## Files

| File | What's in it |
|---|---|
| `training/baseline_seed<N>/train_metrics.csv` | Training numbers, averaged over every 10k steps (200 rows) |
| `training/baseline_seed<N>/eval.csv` | Test game results, every 50k steps (40 rows) |

- The folder is called `training` because git ignores any folder named `runs`. To plot these files, use
  `python plot_results.py --runs results/training`.
- `entropy` and `clip_frac` are `nan`: they only exist for the classification agents.
- On Marwan's PC, the run folders are named `runs/huber_seed<N>`. Here they are `baseline_seed<N>`, the name
  `plot_results.py` expects. The contents are the same.
- Saved models are too big for git. Ask Marwan for them.

## How to reproduce

| Setting | Value |
|---|---|
| Code | commit `9f33888` |
| Command | `python train_baseline.py --seed N --steps 2000000`, for N = 0, 1, 2 |
| Start | from scratch, ε from 1.0 |
| Machine | RTX 5070, all 3 seeds at once, `OMP_NUM_THREADS=5` |
| Packages | Python 3.13, `torch 2.14.1+cu130`, `numpy 2.3.5`, `nes-py 9.0.1+cs224f26.4` |
| Time | 157 minutes for all 3 seeds |

The RTX 5070 can't use the `cu126` build of torch from the README, so these runs used `cu130` (same torch version).
