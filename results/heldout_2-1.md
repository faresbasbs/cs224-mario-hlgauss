# Unseen-level test on 2-1: baseline and ablation

Run by Marwan. The level was chosen by Alqaseem.

**Result:** no model beat 2-1. The baseline and the ablation got about as far, so neither clearly did better.

| Model | Best-move game: distance | 10 games with random moves: average distance | Furthest of those 10 |
|---|---|---|---|
| Baseline seed 0 | 531 | 767 | 1527 |
| Baseline seed 1 | 40 (stood still) | 867 | 1528 |
| Baseline seed 2 | 371 | 965 | 1532 |
| Ablation seed 0 | 737 | 782 | 1734 |
| Ablation seed 1 | 1199 | 1198 | 1842 |
| Ablation seed 2 | 348 | 390 | 530 |
| **Baseline, all seeds** | 314 | **866** | |
| **Ablation, all seeds** | 761 | **790** | |

- **How each model was tested:** 11 games starting at 2-1, with 3 lives each. The first game always plays the best
  move. The other 10 play a random move 5% of the time, to show whether a result holds up or was luck.
- **Use the averages, not the best-move game.** That's one game per model and it swings a lot. Baseline seed 1
  stood still at distance 40 until the 5,000-step limit ended the game.
- **Seeds differ a lot.** Ablation seed 1 did best of all 6 models, and ablation seed 2 did worst.
- **2-1 is unseen.** No test game during training got past 1-3, and the script found no training test game that
  reached 2-1.

## Files

| File | What's in it |
|---|---|
| `heldout_2-1.csv` | One row per game (66 rows) |
| `training/<run>_seed<N>/final.pt` | The 6 models tested here |

## How to reproduce
The test script is `eval_heldout.py` from Alqaseem's branch `alqaseem/eval-plots` (commit `117b710`, not merged
yet). From the repo root:

```sh
python eval_heldout.py results/training/*/final.pt --level 2-1 --out results/heldout_2-1.csv
```

It runs on the CPU and takes about 2 minutes. Running it twice gave identical results.
