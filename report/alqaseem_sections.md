# Report sections by Alqaseem: §4 Evaluation, §6 Results, §7 Claims vs. reality, §8 Discussion and conclusion

> Drafted by Fares from `results/`, `eval_heldout.py` and `evaluate.py`, for Alqaseem to check, correct and put in
> his own words.

## 4. Evaluation protocol

We set the evaluation runs to use:
1. the **unshaped** game rules (no winning bonus and no stall kill)
2. **greedy** policy 

Since the emulator is deterministic, the greedy agent always plays the same game. We use three protocols:

1. **Learning curves.** throughout training, every 50k steps we take one game from 1-1 with 3 lives, the same game `verify.py`
   plays (amounts to 40 games per run). We report the average stages cleared over all 40 games and over the last 10, per
   seed and then we average them over the 3 seeds.
2. **Held-out stage 2-1** (`eval_heldout.py`). No training run ever got past 1-3, so the second world is never reached during
   training; the code checks this against each run's `eval.csv`. Per checkpoint: 1 greedy game + 10 games
   with 5% random actions (ε = 0.05, seeded), with 3 lives until it clears the stage or the game is over.
   Metrics: cleared or not, and furthest horizontal position (x-distance).
3. **Every stage** (`evaluate.py`). One greedy game starting at each of the 32 stages of Mario, ending at the flag or at the
   first death. Completion and x, split into seen (world 1) and held-out (worlds 2-8) due to the nature off the results.

**No checkpoint selection.** Every number comes from the final checpoint (`final.pt`) at 2M steps or from the fixed evaluation schedule.
Nothing was cherry-picked by looking at held-out results, in order to evaluate the method fairly.

**Runs compared:** each method was trained with 3 seeds for 2M steps, with identical settings except the value loss: the Huber baseline,
HL-Gauss, the two-hot ablation and the σ/ς = 0.25 variation (both of the last two also replicated independently for verification of the results).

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

- Every method learns to win stage 1-1 by around 400k steps.
- After about 0.9M steps the baseline catch up and keeps improving. σ = 0.75 HL-Gauss improves more slowly, and two-hot
  and σ = 0.25 plateau at about one stage.
- The baseline and HL-Gauss seeds don't overlap at all. Even the worst baseline seed (1.7) is above the best
  HL-Gauss seed (1.4). We got the same order, baseline > HL-Gauss > σ 0.25 ≈ two-hot, in both sets of ablation
  and variation runs.

**Held-out stage 2-1** (`results/figures/heldout.png`). **No agent clears 2-1.** Furthest x:

| Run | Greedy (3 games) | ε = 0.05 (30 games) |
|---|---|---|
| HL-Gauss | 903 ± 135 | 1024 |
| two-hot (replication) | 689 | 912 |
| two-hot (original runs) | 761 | 790 |
| σ/ς = 0.25 (replication) | 939 | 915 |
| baseline | 314 ± 204 | 866 |

- On the held-out stage the ranking reverses: HL-Gauss gets furthest and the baseline least far, even though the baseline
  wins the most stages in training.
- The greedy column is one deterministic game per seed and swings a lot: baseline seed 1 stood still at x = 40
  until the 5,000-step max limit. The ε = 0.05 column (30 games) is more reliable, and there the gap between methods is smaller.

**Every stage** (`results/fig_eval_stages.png`):
- Every HL-Gauss and σ = 0.25 seed wins 1-1 when started there, and nothing else.
- The average x-distance on world 1 is about 1260–1360 for HL-Gauss and σ = 0.25, and 991 for two-hot, where only one
  seed wins 1-1. On worlds 2-8 it is about 430–450 for all three.
- So no agent generalizes beyond the stages it practiced.

**Training diagnostics** (`results/figures/train_metrics.png`):
- Less than 0.007% of targets had to be clipped in any run, so the value range [-60, 660] was wide enough.
- HL-Gauss starts with Q around 253, which is the middle of the range, because the untrained network spreads its
  probability evenly over the bins. It takes about 300k steps to come down to around 110, where the baseline is.
- The entropy of the predicted distribution follows the target width: about 1.3 nats for σ/ς = 0.75, 0.65 for
  0.25 and 0.85 for two-hot.

## 7. Claims vs. reality

| Claim (paper) | Our test | Result | Verdict |
|---|---|---|---|
| C1: HL-Gauss beats regression for online DQN (Fig. 4) | Full method vs. Huber baseline, same budget, 3 seeds | 1.30 vs. **1.73** stages; baseline ahead from about 0.9M steps | **Not reproduced** |
| C2: HL-Gauss beats two-hot (Fig. 4) | Ablation, two independent sets of 3 seeds | **1.30** vs. 0.87 and 0.90 | **Reproduced** |
| C4: a wide range of σ/ς works and beats two-hot (§5.1.2, Fig. 13) | σ/ς = 0.25 vs. 0.75, two independent sets | 0.97 and 1.00 vs. **1.30**; barely above two-hot (0.87–0.90) | **Partly**: σ matters more than claimed |
| C6: copes better with non-stationary targets (§5.2.3) | Indirect: targets shift when new stages are reached | Not separable from C1 in our budget | Not tested |

## 8. Discussion and conclusion

**Why C1 might not hold here.** We think several differences from the paper's setup could explain it:
- **Training length.** We trained for 2M steps, while the paper uses 200M frames, which is about 25 times more.
  The paper's gains get bigger the longer it trains.
- **Network size.** The paper also finds bigger gains with bigger networks. We kept the small CNN from the
  starter code, where regression may not be what holds the agent back.
- **Value range.** Our range is about 36 times wider than the paper's [-10, 10]. The +500 flag reward, which is
  the most important one, ends up in only a few of the 101 bins. A narrower range or symlog-scaled bins might
  work better.
- **Deterministic game.** Mario has no randomness, and the paper's advantage shows most with noisy targets. The
  paper is also not consistent about deterministic environments (§5.2.1 says something different from the
  Figure 15 caption).
- **Optimistic start.** HL-Gauss starts with Q around 253 while the baseline starts near 0, so it spends roughly
  the first 300k steps bringing its estimates down.

**What does hold** is the main idea behind the method. Spreading the target over neighboring bins helps: HL-Gauss
beats two-hot, and the wider Gaussian beats the narrower one (σ/ς 0.75 > 0.25 > two-hot). We saw this in two
separate sets of runs.

**Limitations:**
- We only have 3 seeds per method.
- Each evaluation game is a single deterministic game.
- The held-out test only uses one stage (2-1), and the every-stage test doesn't include the baseline.
- We didn't tune hyperparameters for either method, both use the starter code's settings.

**Conclusion.** With our 2M-step budget and the starter network, HL-Gauss trains stably and does better than its
own ablations, but it does **not** beat the Huber-loss Double DQN baseline. So the paper's claim that HL-Gauss
beats two-hot carries over to Mario, but the claim that it beats regression doesn't, at least at this scale.
If we had more time, we would try:
- a bigger network and longer training,
- a narrower or symlog value range,
- setting the output bias so that Q starts near 0.
