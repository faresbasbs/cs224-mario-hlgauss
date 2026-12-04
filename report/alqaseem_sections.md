# Report sections by Alqaseem: §4 Evaluation, §6 Results, §7 Claims vs. reality, §8 Discussion and conclusion

> Drafted by Fares from `results/`, `eval_heldout.py` and `evaluate.py`, for Alqaseem to check, correct and put in
> his own words.

## 4. Evaluation protocol

All evaluation uses the **unshaped** game (no +500 bonus, no stall kill) and the **greedy** policy. The emulator is
deterministic, so a greedy agent plays the same game every time. We use three protocols:

1. **Learning curves.** During training, one game from 1-1 with 3 lives every 50k steps, the same game `verify.py`
   plays (40 games per run). We report the average stages cleared over all 40 games and over the last 10, per
   seed and then averaged over the 3 seeds.
2. **Held-out stage 2-1** (`eval_heldout.py`). No training run ever got past 1-3, so world 2 is never seen in
   training; the script checks this against each run's `eval.csv`. Per checkpoint: 1 greedy game plus 10 games
   with 5% random actions (ε = 0.05, seeded), each with 3 lives until the stage is cleared or the game is over.
   Metrics: cleared or not, and furthest x.
3. **Every stage** (`evaluate.py`). One greedy game starting at each of the 32 stages, ending at the flag or the
   first death. Completion and x-distance, split into seen (world 1) and held-out (worlds 2-8).

**No checkpoint selection.** Every number comes from `final.pt` at 2M steps or from the fixed evaluation schedule.
Nothing was chosen by looking at held-out results.

**Runs compared:** 3 seeds × 2M steps each, identical settings apart from the value loss: the Huber baseline,
HL-Gauss, the two-hot ablation and the σ/ς = 0.25 variation. The baseline, two-hot and σ/ς = 0.25 were also
replicated independently on a second machine.

## 6. Results

**Learning curves** (`results/fig_stages_cleared.png`, `results/figures/eval_curves.png`):

| Run | Stages cleared, all 40 games | Last 10 games: mean (per seed) | Games reaching 1-3 (of 120) |
|---|---|---|---|
| Huber DDQN baseline | 1.32 | **1.73** (1.7, 1.7, 1.8) | 53 |
| HL-Gauss (σ/ς = 0.75) | 1.05 | 1.30 (1.3, 1.2, 1.4) | 18 |
| HL-Gauss, σ/ς = 0.25 | 0.88 | 0.97 (1.0, 0.9, 1.0) | 3 |
| Two-hot ablation | 0.80 | 0.87 (0.8, 0.8, 1.0) | 0 |
| *Replication: σ/ς = 0.25* | 0.84 | 1.00 (1.1, 0.9, 1.0) | 2 |
| *Replication: two-hot* | 0.85 | 0.90 (1.0, 0.7, 1.0) | 0 |
| *Replication: baseline* | 1.20 | 1.47 (1.6, 1.7, 1.1) | 38 |

- Every method learns to clear 1-1 by about 400k steps.
- After about 0.9M steps the baseline pulls ahead and keeps improving. HL-Gauss improves more slowly, and two-hot
  and σ = 0.25 plateau at about one stage.
- In the first set the seed ranges of the baseline and HL-Gauss do not overlap (worst baseline seed 1.7, best
  HL-Gauss seed 1.4). The baseline replication scores lower, 1.47, and one of its seeds (1.1) falls below every
  HL-Gauss seed, so the gap is real but smaller than the first set suggests: 1.60 over all 6 baseline seeds vs.
  1.30. The ranking baseline > HL-Gauss > σ 0.25 ≈ two-hot holds in both independent sets of runs.

**Held-out stage 2-1** (`results/figures/heldout.png`). **No agent clears 2-1**, and the baseline's lead on world 1
does not carry over: in both sets of baseline runs it gets no further than HL-Gauss. The greedy game is a single
game per seed and swings a lot (one seed of each baseline set dies at x = 40), so we compare the ε = 0.05 means.
Furthest x (Marwan's runs: `results/heldout_2-1.md`):

| Run | Greedy (3 games) | ε = 0.05 (30 games) |
|---|---|---|
| HL-Gauss | 903 ± 135 | **1024** |
| two-hot (Marwan) | 761 ± 348 | 790 |
| two-hot (replication) | 689 ± 156 | 912 |
| σ/ς = 0.25 (replication) | 939 ± 433 | 915 |
| baseline (Marwan) | 314 ± 204 | 866 |
| baseline (replication) | 705 ± 470 | 983 |

**Every stage** (`results/fig_eval_stages.png`):
- Every HL-Gauss and σ = 0.25 seed clears 1-1 when started there, and nothing else.
- Mean x-distance on world 1 is about 1260–1360 for HL-Gauss and σ = 0.25, and 991 for two-hot, where only one
  seed clears 1-1. On worlds 2-8 it is about 430–450 for all three.
- So no agent generalises beyond the stages it practised.

**Training diagnostics** (`results/figures/train_metrics.png`): clipped targets stayed below 0.007% in every run,
so the value range is wide enough. The starting Q and the predicted entropy are discussed in §7.

## 7. Claims vs. reality

| Claim (paper) | Our test | Result | Verdict |
|---|---|---|---|
| C1: HL-Gauss beats regression for online DQN (Fig. 4) | Full method vs. Huber baseline, same budget, 3 seeds | 1.30 vs. **1.73** stages (replication: 1.47); baseline ahead from about 0.9M steps | **Not reproduced** |
| C2: HL-Gauss beats two-hot (Fig. 4) | Ablation, two independent sets of 3 seeds | **1.30** vs. 0.87 and 0.90 | **Reproduced** |
| C4: a wide range of σ/ς works and beats two-hot (§5.1.2, Fig. 13) | σ/ς = 0.25 vs. 0.75, two independent sets | 0.97 and 1.00 vs. **1.30**; barely above two-hot (0.87–0.90) | **Partly**: σ matters more than claimed |
| C6: copes better with non-stationary targets (§5.2.3) | Indirect: targets shift when new stages are reached | Not separable from C1 in our budget | Not tested |

## 8. Discussion and conclusion

**Why C1 may fail here:**
- **Budget.** We train 2M steps; the paper trains 200M frames, about 25× longer. Its gains grow over training.
- **Network size.** The paper's gains grow with network size. We kept the small starter CNN, where regression
  is not yet the bottleneck.
- **Value range.** Ours is about 36× wider than the paper's [-10, 10], and the +500 flag rewards that matter most
  fall in only a few of the 101 bins. A narrower range or symlog-scaled bins could help.
- **Deterministic dynamics.** Mario is deterministic, and the paper itself is inconsistent about whether HL-Gauss
  beats MSE there (§5.2.1 vs. the Fig. 15 caption). Its advantage is clearest with noisy targets.
- **Not the optimistic start.** We tested this one: starting Q near 0 instead of 253 fixes the Q-values but not the
  performance (1.17 vs. 1.30 stages; §7).

**What does hold:** the paper's mechanism. Spreading the target over neighbouring bins helps: HL-Gauss beats
two-hot, and wider smoothing beats narrower (σ/ς 0.75 > 0.25 > two-hot), in two independent sets of runs.

**Limitations:**
- Only 3 seeds per configuration.
- Evaluation games are deterministic single games.
- The held-out evaluation uses only stage 2-1.
- The two baseline sets differ (1.73 vs. 1.47), so 3 seeds give only a rough estimate of the gap.
- No hyperparameter tuning for either method: both use the starter's settings.

**Conclusion.** On Super Mario with a 2M-step budget and the starter network, classification-based value learning
(HL-Gauss) learns stably and beats its own ablations, but does **not** beat the Huber-loss Double DQN baseline. The
paper's claim that HL-Gauss beats two-hot transfers; the claim that it beats regression does not, at this scale.
Natural next steps:
- a larger network and longer training;
- a narrower or symlog value range;
