# Stop Regressing on Super Mario: HL-Gauss Classification for Double DQN

*Fares, Marwan, Abdulaziz, Almothana, Alqaseem (CS224 project, December 2026)*

**Code:** https://github.com/faresbasbs/cs224-mario-hlgauss. Its README lists the command that reproduces every run and figure.

## 1. Paper summary

*Owner: Fares*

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

## 2. Why this paper for Mario

*Owner: Fares*

HL-Gauss changes *how the value function is learned*, so it targets Mario's value-learning problems rather than
exploration:
- **Reward scale and rare large rewards.** Mario's training reward is not clipped. Most steps are worth between
  −31 and +12, but clearing a stage is worth +500. Discounted returns run from about −49 to 577. Under a squared
  or Huber loss, the rare flag transitions produce errors 50× larger than everything else and dominate the
  gradients. Cross-entropy over bins is bounded per sample, whatever the size of the target, which is exactly
  the scale-invariance the paper argues for.
- **Non-stationary targets.** Every time the agent reaches a new part of a stage, the returns it bootstraps
  from change. The paper claims classification is more robust to such moving targets (C6).
- **Sample efficiency.** We have a fixed 2M-step budget. The paper reports that HL-Gauss learns faster than
  regression on Atari at the same number of frames (C1), which is the claim we can test most directly.

It does **not** target sparse rewards or exploration: the shaped x-progress reward is dense, and the ε-greedy
exploration is unchanged. It is also a cheap change to the course's Double DQN: only the output layer and the
loss differ, so a baseline comparison isolates the paper's contribution.

## 3. Implementation

*Owner: Fares*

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
- **Value range [-60, 660]** instead of the paper's [-10, 10] for clipped Atari rewards. Mario's reward is not
  clipped (−31 to +12 per step, +500 per stage), and the measured discounted returns lie in [-49, 577] (§7.1).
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

**Cost and checks.** One update costs about 17% more than the baseline's on the CPU (10.1 vs. 8.7 ms) and almost
nothing extra on the GPU. Every 10k steps we log the cross-entropy, mean predicted Q, mean target, the predicted
entropy and the fraction of clipped targets. `python hlgauss_ddqn.py` runs sanity checks (shapes, expected Q, a
learning step, a checkpoint round trip, `init_q`); `python train_hlgauss.py --seed N` reproduces a run.

## 4. Results vs. baseline

### 4.1 Baseline: Double DQN with the Huber loss

*Owner: Marwan*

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

**Results** (`results/baseline.md`). The baseline clears **1.73 stages** on average over the last 10 evaluation
games (seeds: 1.7, 1.7, 1.8) and 1.32 over all 40; in `verify.py`, the final models of seeds 1 and 2 clear 2
stages. Single games vary a lot, so we compare methods on averages, not single final games. Its mean Q rises from
0 to about 115 and stays there.

### 4.2 Evaluation protocol

*Owner: Alqaseem*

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

### 4.3 Results

*Owner: Alqaseem*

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
does not carry over: it gets no further than HL-Gauss. Furthest x:

| Run | Greedy (3 games) | ε = 0.05 (30 games) |
|---|---|---|
| HL-Gauss | 903 ± 135 | 1024 |
| two-hot (replication) | 689 | 912 |
| σ/ς = 0.25 (replication) | 939 | 915 |
| baseline (replication) | 705 ± 470 | 983 |

**Every stage** (`results/fig_eval_stages.png`):
- Every HL-Gauss and σ = 0.25 seed clears 1-1 when started there, and nothing else.
- Mean x-distance on world 1 is about 1260–1360 for HL-Gauss and σ = 0.25, and 991 for two-hot, where only one
  seed clears 1-1. On worlds 2-8 it is about 430–450 for all three.
- So no agent generalises beyond the stages it practised.

**Training diagnostics** (`results/figures/train_metrics.png`): clipped targets stayed below 0.007% in every run,
so the value range is wide enough. The starting Q and the predicted entropy are discussed in §7.

![Stages cleared per evaluation game (one game from 1-1 with 3 lives every 50k steps), mean over 3 seeds with the min-max range.](../results/fig_stages_cleared.png)

*Figure: Stages cleared per evaluation game (one game from 1-1 with 3 lives every 50k steps), mean over 3 seeds with the min-max range.*

![Furthest x on the held-out stage 2-1, per checkpoint.](../results/figures/heldout.png)

*Figure: Furthest x on the held-out stage 2-1, per checkpoint.*

## 5. Ablation

*Owner: Abdulaziz*

**What we removed.** HL-Gauss turns a scalar target y into a distribution over the bins by smoothing it with a
Gaussian. The ablation keeps everything else (network, bins, range, cross-entropy loss, Double DQN target, all
hyperparameters) and replaces only that projection with **two-hot**: all the mass goes to the two bin centres
around y, split so that the expectation is exactly y. This is the paper's own ablation (§3.1, Fig. 4) and is
selected with `--projection two_hot`; both projections live in `hl_gauss.py`.

**Why this is the right ablation.** The paper's argument is that classification helps *because* the smoothed
target shares information between neighbouring values. Two-hot is still classification with cross-entropy, so it
isolates the smoothing: if two-hot did as well as HL-Gauss, the gain would come from the loss alone.

**What a target looks like** (Figure below). For y = 103, two-hot puts the mass on 2 bins (0.64, 0.36); HL-Gauss
with σ/ς = 0.75 spreads it over 4 (peak 0.45). Both have expectation y; they differ in how much the loss rewards
predicting a *nearby* value. `python hl_gauss.py` tests both projections (row sums, exact two-hot mean, HL-Gauss
symmetry and mean, clipping outside the range).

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

![The training target for y = 103 over the bins: two-hot, HL-Gauss with σ/ς = 0.25 and with 0.75 (`plot_targets.py`). At 0.25 the Gaussian is narrower than a bin, so the target is almost two-hot.](../results/figures/targets_all.png)

*Figure: The training target for y = 103 over the bins: two-hot, HL-Gauss with σ/ς = 0.25 and with 0.75 (`plot_targets.py`). At 0.25 the Gaussian is narrower than a bin, so the target is almost two-hot.*

## 6. Claims vs. reality

*Owner: Alqaseem*

| Claim (paper) | Our test | Result | Verdict |
|---|---|---|---|
| C1: HL-Gauss beats regression for online DQN (Fig. 4) | Full method vs. Huber baseline, same budget, 3 seeds | 1.30 vs. **1.73** stages (replication: 1.47); baseline ahead from about 0.9M steps | **Not reproduced** |
| C2: HL-Gauss beats two-hot (Fig. 4) | Ablation, two independent sets of 3 seeds | **1.30** vs. 0.87 and 0.90 | **Reproduced** |
| C4: a wide range of σ/ς works and beats two-hot (§5.1.2, Fig. 13) | σ/ς = 0.25 vs. 0.75, two independent sets | 0.97 and 1.00 vs. **1.30**; barely above two-hot (0.87–0.90) | **Partly**: σ matters more than claimed |
| C6: copes better with non-stationary targets (§5.2.3) | Indirect: targets shift when new stages are reached | Not separable from C1 in our budget | Not tested |

## 7. Design variations

### 7.1 Variation: a narrower Gaussian, σ/ς = 0.25 instead of 0.75

*Owner: Almothana*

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

### 7.2 Variation: start Q near 0 instead of 253

*Owner: Fares*

**We changed the initial Q because we observed it starting at 253.** An untrained categorical network predicts an
almost uniform distribution over the bins, so its expected Q is the middle of the range: 253 in our runs, while
the baseline starts at 0 and real returns are mostly between −25 and 150. Early targets are therefore far too
optimistic, and the HL-Gauss Q-value takes about 300k steps to fall to the baseline's level (`results/fig_q0.png`).
We suspected this cost HL-Gauss its early learning, and listed it as one reason the baseline wins.

**Change.** `--init-q 0` sets the output layer's bias to log p̂(0), the HL-Gauss target for a value of 0, so the
untrained network's distribution sits on 0 (`init_output_bias` in `hlgauss_ddqn.py`). Nothing else changes:
3 seeds × 2M steps, same settings.

**Result.** The fix works on the Q-values: they start at about 6, like the baseline's, and rise with it. It does
**not** help performance:

| Run | Last 10 games (per seed) | All 40 games | Games reaching 1-3 (of 120) | Held-out 2-1, furthest x (greedy / ε = 0.05) |
|---|---|---|---|---|
| HL-Gauss (Q starts ≈ 253) | 1.30 (1.3, 1.2, 1.4) | 1.05 | 18 | 903 / 1024 |
| HL-Gauss, Q starts ≈ 0 | 1.17 (1.3, 1.1, 1.1) | 1.00 | 10 | 910 / 875 |
| Huber baseline | 1.73 (1.7, 1.7, 1.8) | 1.32 | 53 | 705 / 983 (replication) |

Over the first 10 evaluations (500k steps) it is marginally ahead (0.70 vs. 0.63 stages), and later it is
slightly behind; both differences are within the seed spread. **So the optimistic start is not why the baseline
wins**: we can rule it out as an explanation for claim C1 failing.

---

![Left: mean predicted Q over the first 500k steps. Right: stages cleared per evaluation game. Mean over 3 seeds, band = min to max.](../results/fig_q0.png)

*Figure: Left: mean predicted Q over the first 500k steps. Right: stages cleared per evaluation game. Mean over 3 seeds, band = min to max.*

## 8. Contribution statement

Each of us explains our own part in the TA interview. Code is in the repository; "runs" means the 3 × 2M-step
training runs.

| Member | Developed | Report / slides |
|---|---|---|
| **Fares** | Core method: `hlgauss_ddqn.py` (categorical Q-network, HL-Gauss Double DQN update, target clipping, `init_q`), `train_hlgauss.py`, the shared contract (`CONTRACT.md`). Full-method runs, independent replications of the baseline, the ablation and the variation, the Q ≈ 0 variation, the held-out 2-1 runs. All-stage evaluation (`evaluate.py`), figures (`plot_results.py`, `plot_targets.py`), game recordings (`record_games.py`). | Paper summary, why Mario, implementation; slides 1–3 |
| **Marwan** | Baseline: `train_baseline.py` (Huber Double DQN sharing every setting with the method), the compute budget benchmark (`docs/compute_budget.md`). Baseline and two-hot ablation runs. | Baseline, compute; slides 4–5 |
| **Abdulaziz** | Projection: `hl_gauss.py`, HL-Gauss and two-hot targets with their tests (`python hl_gauss.py`). Owner of the two-hot ablation. | Ablation; slide on the ablation |
| **Almothana** | Value range: reward-code analysis and `measure_returns.py` (measured returns that set [−60, 660]). σ/ς = 0.25 variation runs. | Value range, design variation; slide on the variation |
| **Alqaseem** | Held-out protocol and `eval_heldout.py` (stage 2-1, greedy + ε = 0.05), `plot_report.py` (report figures, summary table). | Evaluation, results, claims vs. reality, discussion; report and slide assembly |

## 9. Limitations and conclusions

*Owner: Alqaseem*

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
- The held-out evaluation uses only stage 2-1, and its baseline numbers come from the replication checkpoints.
- The two baseline sets differ (1.73 vs. 1.47), so 3 seeds give only a rough estimate of the gap.
- No hyperparameter tuning for either method: both use the starter's settings.

**Conclusion.** On Super Mario with a 2M-step budget and the starter network, classification-based value learning
(HL-Gauss) learns stably and beats its own ablations, but does **not** beat the Huber-loss Double DQN baseline. The
paper's claim that HL-Gauss beats two-hot transfers; the claim that it beats regression does not, at this scale.
Natural next steps:
- a larger network and longer training;
- a narrower or symlog value range;

