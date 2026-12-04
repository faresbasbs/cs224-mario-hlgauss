# Report section by Abdulaziz: Ablation (two-hot instead of HL-Gauss)

## Ablation: remove the Gaussian smoothing (two-hot)

HL-Gauss does two things: it treats value learning as classification over bins, and it smooths each target y
with a Gaussian. The ablation keeps the first and removes the second. Two-hot uses the same bins, range, network,
loss, Double DQN target and hyperparameters, and only changes the target: all of its mass goes to the two bin
centres around y, split so its mean is exactly y. The paper makes the same comparison (§3.1, Fig. 4). Both
projections are in `hl_gauss.py`, and `--projection two_hot` picks the ablation.

This tests the paper's main argument, that classification helps because the smoothed target lets nearby values
share information. Two-hot is still classification, so if it matched HL-Gauss, the gain would come from the loss
alone and not from the smoothing.

The figure below shows the target for y = 103. Two-hot puts 0.63 and 0.37 on two bins. HL-Gauss with σ/ς = 0.75
spreads it over 4 bins, peaking at 0.45. Both have mean y, but HL-Gauss still gives credit for predicting a
nearby value and two-hot gives none. `python hl_gauss.py` tests both, including clipping targets outside the
range so they don't turn into NaN.

Marwan ran it on the baseline's RTX 5070 (3 seeds × 2M steps from scratch, 171 min in total), and Fares ran it
again on an RTX 4070 SUPER as an independent check. The table uses the in-training evaluation: one game from 1-1
with 3 lives every 50k steps.

| Run | Last 10 games, stages cleared (per seed) | All 40 games | Games reaching 1-3 (of 120) |
|---|---|---|---|
| HL-Gauss, σ/ς = 0.75 | **1.30** (1.3, 1.2, 1.4) | 1.05 | 18 |
| Two-hot (Marwan) | 0.87 (0.8, 0.8, 1.0) | 0.80 | 0 |
| Two-hot (replication, Fares) | 0.90 (1.0, 0.7, 1.0) | 0.85 | 0 |

- Without the smoothing the agent loses about a third of its progress. Two-hot gets stuck after 1-1 and never
  reached 1-3 in 240 evaluation games, while HL-Gauss reached it 18 times.
- The two sets agree within 0.03 stages and every two-hot seed is below every HL-Gauss seed, so this is not
  seed noise.
- On the held-out stage 2-1 both two-hot sets fall short of HL-Gauss: x ≈ 761 greedy and 790 with ε = 0.05
  (Marwan) and 689 and 912 (replication), against 903 and 1024 for HL-Gauss.
- The value range is not the cause: at most 0.005% of targets were clipped.
- Two-hot is also below the Huber baseline (1.73). The paper saw the same in online DQN, where two-hot can do
  worse than regression.

So the Gaussian smoothing is what matters. Classification with an unsmoothed target is clearly worse, which
reproduces claim C2.
