# Stop Regressing on Super Mario: HL-Gauss Classification for Double DQN

*Fares, Marwan, Abdulaziz, Almothana, Alqaseem (CS224 project, December 2026)*

## 1. Paper summary

*Section owner: Fares*

**Paper.** J. Farebrother et al., *Stop Regressing: Training Value Functions via Classification for Scalable
Deep RL*, ICML 2024 (arXiv 2403.03950).

**Problem.** Value-based deep RL learns Q(s, a) by regression: the network minimises the squared or Huber error
to a bootstrapped target y = r + γ Q_target(s', a'). These targets are noisy, and they keep moving as the policy and
the target network change. The regression loss also scales with the magnitude of the target. The authors
argue that this is a main reason value-based RL does not improve when the networks get larger, while supervised
learning, which uses cross-entropy, does.

**Core idea: train the value function as a classifier.**
1. Split the value range [v_min, v_max] into m equal bins.
2. For each action, the network outputs m logits, i.e. a categorical distribution over the bins. The Q-value
   is the expectation of that distribution.
3. Turn the scalar target y into a target distribution over the bins.
4. Minimise the cross-entropy between the target distribution and the prediction.

The paper compares three ways to build the target distribution:
- **Two-hot**: put all the mass on the two bins next to y, so that the expectation equals y exactly.
- **HL-Gauss** (recommended): place a Gaussian N(y, σ²) on y and give each bin the probability mass that falls
  inside it. The smoothing spreads the mass over several neighbouring bins. Neighbouring bins hold similar values,
  so the loss uses the order of the bins, which two-hot ignores.
- **C51**: the categorical distributional RL target.

**Key equations.** Bin width ς = (v_max − v_min)/m, edges z_i = v_min + iς, centres c_i = z_i + ς/2, σ = 0.75ς.

- Q_θ(s, a) = Σ_i softmax(ℓ_θ(s, a))_i · c_i
- y = r + γ (1 − d) Q_target(s', argmax_a' Q_θ(s', a'))  (the Double DQN target, unchanged)
- p̂_i(y) = [Φ((z_{i+1} − y)/σ) − Φ((z_i − y)/σ)] / [Φ((v_max − y)/σ) − Φ((v_min − y)/σ)]
- L(θ) = − Σ_i p̂_i(y) · log softmax(ℓ_θ(s, a))_i

Φ is the standard normal CDF. The denominator renormalises the target to the mass that lies inside the range.

**Main claims** (those we test, with paper references):

| | Claim |
|---|---|
| C1 | HL-Gauss beats regression (MSE) for online DQN on Atari: better in about 3/4 of 60 games (Fig. 4) |
| C2 | HL-Gauss beats two-hot; online, two-hot is even worse than MSE (Fig. 4) |
| C4 | A wide range of σ/ς works, and all of them beat two-hot (§5.1.2, Fig. 13) |

They also claim more robustness to noisy targets (C5) and to non-stationarity (C6), and that the gains grow with
network size.

**Assumptions and limitations.**
- The returns lie in a known, bounded range. The method adds three hyperparameters: v_min, v_max and σ (or m).
- What happens to targets outside the range is not discussed. The reference code does not clip them, and gives
  NaN when y is far outside the range.
- The paper's explanation of *why* classification helps is partly empirical. The authors say cross-entropy
  alone does not fully solve the problems it targets (§7).
- The text (§5.2.1) and the Figure 15 caption disagree about when HL-Gauss beats MSE, for stochastic vs.
  deterministic dynamics. This matters for Mario, which is deterministic.

## 2. Baseline: Double DQN with the Huber loss

*Section owner: Marwan*

**What it is.** The course's Double DQN (`ddqn.py`), unchanged. The network is the same CNN as the method's: 3
convolutional layers, the one-hot previous action, a 512-unit hidden layer, and 8 outputs, one Q-value per action.
It regresses Q(s, a) onto the Double DQN target y = r + γ(1 − d) Q_target(s', argmax_a' Q_online(s', a')) with the
Huber loss.

**Why it is a fair comparison.**
- `train_baseline.py` imports its settings from `train_hlgauss.py`: γ, learning rate, batch, buffer, target sync,
  ε schedule, gradient clipping, start stage, evaluation schedule and logging. So the two cannot drift apart. The
  only difference is the agent: `DDQNAgent` with the Huber loss vs. `HLGaussDDQNAgent` with cross-entropy.
- Both start **from random weights** with ε = 1.0. The course's `train.py` continues from `pretrained.pt`, which
  would give the baseline a 1M-step head start, so we did not use it.
- Same budget (2M environment steps), same seeds (0, 1, 2), same logs (`train_metrics.csv` every 10k steps,
  `eval.csv` every 50k steps).

**Results** (`results/baseline.md`, `results/training/baseline_seed*`).

| Seed | `verify.py` on final model: stages | Score | Average stages, last 10 evaluation games | Evaluation games reaching 1-3 |
|---|---|---|---|---|
| 0 | 1 | 22,400 | 1.7 | 15 of 40 |
| 1 | 2 | 39,450 | 1.7 | 18 of 40 |
| 2 | 2 | 36,600 | 1.8 | 20 of 40 |

- On average the baseline clears **1.73 stages** over the last 10 evaluation games and 1.32 over all 40. No seed
  cleared 1-3.
- Single games vary a lot: seed 0's final model clears only 1 stage, but its last-10 average matches seed 1's. We
  therefore compare methods on averages, not on single final games.
- Its mean Q rises from 0 to about 115 and stays there (`results/fig_q_mean.png`). The Huber loss falls from about 3.2
  at 100k steps to about 1.4 (`results/figures/train_metrics.png`).

## 3. Implementation (core method)

*Section owner: Fares*

**What changes relative to the baseline.** Only the value representation and the loss. The baseline is the
course's Double DQN with the Huber loss (`ddqn.py`). Our method is `hlgauss_ddqn.py` with the projection from
`hl_gauss.py` (Abdulaziz).

**Network.** The starter network is unchanged up to the last layer:
- 3 convolutional layers (64 channels; 8×8 stride 4, 4×4 stride 2, 2×2 stride 1) on the stack of 4 frames
  (64 × 84, grayscale)
- the features are concatenated with the one-hot previous action
- a 512-unit hidden layer

The output layer has A × m logits instead of A values (A = 8 actions, m = 101 bins). The forward pass returns the
expected Q-values Σ p_i c_i. Action selection, the Double DQN target and the evaluation interface are therefore
the same as the baseline's.

**Update.** For a batch of 32 transitions from the replay buffer:
1. Compute the Double DQN target y from expected Q-values: the online network picks a* in s', and the target
   network evaluates it.
2. Clip y to [v_min, v_max] and project it onto the bins with HL-Gauss.
3. Minimise the cross-entropy between that distribution and the online network's logits for the action taken.
   No gradient flows through the target.
4. Clip the gradient norm to 10, as in the baseline. Copy the online network to the target network every 2k
   updates.

**Changes for Mario, and why.**
- **Value range [-60, 660].** The paper uses [-10, 10] for clipped Atari rewards. Mario's training reward is
  not clipped:
  - per step: progress plus time penalty, −25 for a death (measured −31 to +12 per step);
  - +500 for each stage cleared.

  With γ = 0.9 a state just before a flag is worth up to about 640. We measured the discounted returns over 100k
  steps each, for random play and for the pretrained agent. All fell in [-49, 577] (CONTRACT.md §4), so
  [-60, 660] covers them.
- **101 bins instead of 51.** Our range is about 36× wider than the paper's. With 51 bins one bin would be
  about 14 wide, roughly one step's maximum reward. With 101 bins it is about 7.
- **Clipping the target.** We clip y to [v_min, v_max] before the projection, so the paper's formula cannot
  produce NaN. We log the clipped fraction: it stayed below 0.007% in every run, so the range is not too narrow.
- **Kept from the starter:**
  - the previous-action input, because the frame stack does not show whether A is held;
  - lost lives stored as terminal transitions, because lives are not in the observation.

**Hyperparameters.** These are identical to the baseline, so the only difference is the loss:

| Hyperparameter | Value |
|---|---|
| γ | 0.9 |
| Optimiser, learning rate | Adam, 2.5e-4 |
| Batch size | 32 |
| Replay buffer | 30k transitions; learning starts after 5k |
| Target network sync | every 2k updates |
| ε-greedy | 1.0 → 0.05, ×0.99999 per step (reaches 0.05 after about 300k steps) |
| Budget | 2M environment steps per run, from random weights, 3 seeds (0, 1, 2) |
| HL-Gauss | m = 101 bins, [v_min, v_max] = [-60, 660], σ/ς = 0.75 |

**Training reward.** We use the course's shaped training reward for every method: x-progress, time penalty, −25 on
death, +500 per stage, and the stall kill after 15 steps without progress. All evaluation uses the unshaped game.

**Observation: optimistic initial values** (`results/fig_q_mean.png`).
- An untrained network predicts an almost uniform distribution, so its Q-value is the middle of the range: about
  300. We measured 253.
- The baseline starts at 0, while real values are mostly between −25 and 150. So early HL-Gauss targets are far
  too optimistic.
- In the runs, the mean Q falls to about 82 by 60k steps, then settles at about 110 from about 300k steps on,
  identically for every seed. After that it matches the baseline's value scale. The optimism therefore costs
  only the first few percent of training.

**Cost.** One update takes 10.1 ms vs. 8.7 ms for the baseline (batch 32, CPU), about 17% more. On the GPU, 3 seeds of 2M steps
in parallel took 2.6 h (RTX 5070) to 5.3 h (RTX 4070 SUPER).

**Diagnostics** logged every 10k steps: cross-entropy loss, mean predicted Q, mean target y, entropy of the predicted
distribution, and the fraction of clipped targets (`results/figures/train_metrics.png`).

**Code and reproducibility.**
- `python hlgauss_ddqn.py` runs 4 sanity checks: shapes, expected Q, a learning step, and a checkpoint round trip.
- `python train_hlgauss.py --seed N` reproduces a run; flags cover the ablation and the variations.
- Our runs: commit `2bbbb7c`, RTX 4070 SUPER under WSL2.

---

![Mean predicted Q during training. HL-Gauss starts in the middle of its range (about 253) and settles at the baseline's scale (about 110) after about 300k steps.](../results/fig_q_mean.png)

*Figure: Mean predicted Q during training. HL-Gauss starts in the middle of its range (about 253) and settles at the baseline's scale (about 110) after about 300k steps.*

## 4. Ablation: remove the Gaussian smoothing (two-hot)

*Section owner: Abdulaziz*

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

![The training target for y = 103 over the bins: two-hot vs. HL-Gauss with σ/ς = 0.75 (`plot_targets.py`).](../results/figures/targets_ablation.png)

*Figure: The training target for y = 103 over the bins: two-hot vs. HL-Gauss with σ/ς = 0.75 (`plot_targets.py`).*

## 5. Variation: a narrower Gaussian, σ/ς = 0.25 instead of 0.75

*Section owner: Almothana*

**Mario-specific settings measured first: the value range.** HL-Gauss needs a fixed range [v_min, v_max] for the
bins. The paper's [-10, 10] assumes clipped Atari rewards; Mario's training reward is not clipped. We read the
reward code and measured the discounted returns (γ = 0.9) with `measure_returns.py` over 100k steps each
(`results/value_range.txt`):

| How Mario plays | Min | Median | Max |
|---|---|---|---|
| Random actions (like the start of training) | −49.2 | 39.5 | 115.3 |
| `pretrained.pt` with 5% random actions (like the end of training) | −47.3 | 114.7 | 576.8 |

- A step adds up 4 frames of progress and clock penalty (measured −31 to +12); a death costs up to −31; clearing a
  stage adds +500.
- We chose **[-60, 660]** with **101 bins** (width ≈ 7.1): it covers every measured return with margin, and the
  maximum just before a flag is about 640.
- Check during training: at most 0.007% of targets fell outside the range in any run, and 0% by the end.

**Levels.** All training starts at 1-1 and continues into later stages as the agent progresses, as in the
starter. No run ever got past 1-3, so world 2 was never seen in training, and 2-1 is our held-out stage.

**Why σ.** σ is the one new hyperparameter HL-Gauss adds besides the range. The paper claims that a wide range
of σ/ς works and always beats two-hot (§5.1.2, Fig. 13; claim C4). We test the narrow end, σ/ς = 0.25, against
the paper's default 0.75. Everything else is unchanged (`--sigma-ratio 0.25`).

**What it changes** (`results/figures/targets_sigma.png`, made by `plot_targets.py`). For a target y = 103:
- σ/ς = 0.75 spreads the mass over 4 bins (peak 0.45);
- σ/ς = 0.25 puts it on 2 bins (0.70 and 0.30), almost exactly like two-hot.

So at this width the Gaussian is narrower than a bin, and σ/ς = 0.25 behaves almost like the ablation. The
predicted distributions show the same thing: mean entropy is about 1.3 nats for 0.75, 0.65 for 0.25 and 0.85 for
two-hot.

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

![The training target for y = 103 with σ/ς = 0.25 and 0.75. At 0.25 the Gaussian is narrower than a bin, so the target is almost two-hot.](../results/figures/targets_sigma.png)

*Figure: The training target for y = 103 with σ/ς = 0.25 and 0.75. At 0.25 the Gaussian is narrower than a bin, so the target is almost two-hot.*

## 6. Evaluation protocol

*Section owner: Alqaseem*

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

**Runs compared** (3 seeds each, 2M steps, identical settings apart from the value loss):
- Huber DDQN baseline (Marwan)
- HL-Gauss full method (Fares)
- two-hot ablation (Marwan; replicated by Fares)
- HL-Gauss with σ/ς = 0.25 (Almothana; replicated by Fares)

## 7. Results

*Section owner: Alqaseem*

**Learning curves** (`results/fig_stages_cleared.png`, `results/figures/eval_curves.png`):

| Run | Stages cleared, all 40 games | Last 10 games: mean (per seed) | Games reaching 1-3 (of 120) |
|---|---|---|---|
| Huber DDQN baseline | 1.32 | **1.73** (1.7, 1.7, 1.8) | 53 |
| HL-Gauss (σ/ς = 0.75) | 1.05 | 1.30 (1.3, 1.2, 1.4) | 18 |
| HL-Gauss, σ/ς = 0.25 | 0.88 | 0.97 (1.0, 0.9, 1.0) | 3 |
| Two-hot ablation | 0.80 | 0.87 (0.8, 0.8, 1.0) | 0 |
| *Replication: σ/ς = 0.25* | 0.84 | 1.00 (1.1, 0.9, 1.0) | 2 |
| *Replication: two-hot* | 0.85 | 0.90 (1.0, 0.7, 1.0) | 0 |

- Every method learns to clear 1-1 by about 400k steps.
- After about 0.9M steps the baseline pulls ahead and keeps improving. HL-Gauss improves more slowly, and two-hot
  and σ = 0.25 plateau at about one stage.
- The seed ranges of the baseline and HL-Gauss do not overlap: the worst baseline seed scores 1.7, the best
  HL-Gauss seed 1.4. The ranking baseline > HL-Gauss > σ 0.25 ≈ two-hot is the same in both independent sets of
  ablation and variation runs.

**Held-out stage 2-1** (`results/figures/heldout.png`). **No agent clears 2-1.** Furthest x:

| Run | Greedy (3 games) | ε = 0.05 (30 games) |
|---|---|---|
| HL-Gauss | 903 ± 135 | 1024 |
| two-hot (replication) | 689 | 912 |
| σ/ς = 0.25 (replication) | 939 | 915 |
| baseline | [pending Marwan's `final.pt`] | |

**Every stage** (`results/fig_eval_stages.png`):
- Every HL-Gauss and σ = 0.25 seed clears 1-1 when started there, and nothing else.
- Mean x-distance on world 1 is about 1260–1360 for HL-Gauss and σ = 0.25, and 991 for two-hot, where only one
  seed clears 1-1. On worlds 2-8 it is about 430–450 for all three.
- So no agent generalises beyond the stages it practised.

**Training diagnostics** (`results/figures/train_metrics.png`):
- Clipped targets stayed below 0.007% in every run, so the value range [-60, 660] is wide enough.
- HL-Gauss starts at Q ≈ 253, the middle of the range. After about 300k steps it settles at about 110, the
  baseline's scale.
- Wider smoothing gives higher predicted entropy: about 1.3 nats for σ/ς = 0.75, 0.65 for 0.25 and 0.85 for
  two-hot.

![Stages cleared per evaluation game (one game from 1-1 with 3 lives every 50k steps), mean over 3 seeds with the min-max range.](../results/fig_stages_cleared.png)

*Figure: Stages cleared per evaluation game (one game from 1-1 with 3 lives every 50k steps), mean over 3 seeds with the min-max range.*

![Furthest x on the held-out stage 2-1, per checkpoint.](../results/figures/heldout.png)

*Figure: Furthest x on the held-out stage 2-1, per checkpoint.*

## 8. Claims vs. reality

*Section owner: Alqaseem*

| Claim (paper) | Our test | Result | Verdict |
|---|---|---|---|
| C1: HL-Gauss beats regression for online DQN (Fig. 4) | Full method vs. Huber baseline, same budget, 3 seeds | 1.30 vs. **1.73** stages; baseline ahead from about 0.9M steps | **Not reproduced** |
| C2: HL-Gauss beats two-hot (Fig. 4) | Ablation, two independent sets of 3 seeds | **1.30** vs. 0.87 and 0.90 | **Reproduced** |
| C4: a wide range of σ/ς works and beats two-hot (§5.1.2, Fig. 13) | σ/ς = 0.25 vs. 0.75, two independent sets | 0.97 and 1.00 vs. **1.30**; barely above two-hot (0.87–0.90) | **Partly**: σ matters more than claimed |
| C6: copes better with non-stationary targets (§5.2.3) | Indirect: targets shift when new stages are reached | Not separable from C1 in our budget | Not tested |

## 9. Discussion and conclusion

*Section owner: Alqaseem*

**Why C1 may fail here:**
- **Budget.** We train 2M steps; the paper trains 200M frames, about 25× longer. Its gains grow over training.
- **Network size.** The paper's gains grow with network size. We kept the small starter CNN, where regression
  is not yet the bottleneck.
- **Value range.** Ours is about 36× wider than the paper's [-10, 10], and the +500 flag rewards that matter most
  fall in only a few of the 101 bins. A narrower range or symlog-scaled bins could help.
- **Deterministic dynamics.** Mario is deterministic, and the paper itself is inconsistent about whether HL-Gauss
  beats MSE there (§5.2.1 vs. the Fig. 15 caption). Its advantage is clearest with noisy targets.
- **Optimistic start.** Initial Q is about 253 vs. about 0 for the baseline, which costs the first ~300k steps.

**What does hold:** the paper's mechanism. Spreading the target over neighbouring bins helps: HL-Gauss beats
two-hot, and wider smoothing beats narrower (σ/ς 0.75 > 0.25 > two-hot), in two independent sets of runs.

**Limitations:**
- Only 3 seeds per configuration.
- Evaluation games are deterministic single games.
- The held-out evaluation uses only stage 2-1, and the baseline is missing from it until Marwan's checkpoints are
  added.
- No hyperparameter tuning for either method: both use the starter's settings.

**Conclusion.** On Super Mario with a 2M-step budget and the starter network, classification-based value learning
(HL-Gauss) learns stably and beats its own ablations, but does **not** beat the Huber-loss Double DQN baseline. The
paper's claim that HL-Gauss beats two-hot transfers; the claim that it beats regression does not, at this scale.
Natural next steps:
- a larger network and longer training;
- a narrower or symlog value range;
- initialising the output bias so the starting Q is near 0.

## 10. Compute and reproducibility

*Section owner: Marwan*

**Budget: 2M environment steps per run, every run, from scratch.**
- The starter's `pretrained.pt` trained for 1M steps and clears 2 stages, so 2M gives the agents room to
  differ.
- ε reaches 0.05 after ln(0.05)/ln(0.99999) ≈ 300k steps, 15% of the budget, so the starter's ε schedule
  stays as it is.
- On the RTX 5070 all 12 runs (4 configurations × 3 seeds) fit in about 9 h, which left room for a full rerun.

**Throughput** (RTX 5070, `train_hlgauss.py` learning loop, ε pinned at 0.05):

| Runs at once | Steps/s per run (baseline / classification) | Steps/s total |
|---|---|---|
| 1 | 258 / 236 | — |
| 3 | 214 / 206 | 633 |
| 8 | 101 / 101 | 806 |
| 12 | 71 / 70 | 849 |

The GPU saturates at about 800–850 steps/s. The classification head costs almost nothing on the GPU, though it is
about 17% slower per update on the CPU.

**Where each run was trained** (3 seeds in parallel each time):

| Runs | Machine | Wall-clock for 3 × 2M steps |
|---|---|---|
| Baseline | RTX 5070 (Marwan) | 157 min |
| Two-hot ablation | RTX 5070 (Marwan) | 171 min |
| σ/ς = 0.25 variation | RTX 5070 (Almothana, WSL2) | 286 min |
| HL-Gauss full method | RTX 4070 SUPER (Fares, WSL2) | 315 min |
| Replications (two-hot, σ 0.25) | RTX 4070 SUPER (Fares, WSL2), 6 runs at once | about 8 h 20 min |

We compare runs at equal environment steps, not equal wall-clock time, so the machine does not affect the
results.

**Software:**
- Python 3.13, torch 2.14.1 (cu130 on the RTX 5070, which cannot use cu126; cu126 elsewhere), numpy 2.3.5
- the course build of nes-py 9.0.1+cs224f26.4, gymnasium 1.4.0

**To reproduce a run:**

    python train_baseline.py --seed N --name baseline                 # baseline
    python train_hlgauss.py  --seed N                                 # full method
    python train_hlgauss.py  --seed N --projection two_hot            # ablation
    python train_hlgauss.py  --seed N --sigma-ratio 0.25 --name sigma025   # variation

**Practical lessons:**
- A killed run cannot resume, so a sleep or reboot loses the whole run. We kept the machines awake during
  training.
- Under WSL2 the per-update copy of the logged metrics from GPU to CPU slows a run down. That is why Almothana's
  runs were slower than Marwan's on the same GPU model.

