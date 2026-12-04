# Report sections by Fares: §1 Paper summary, §3 Implementation

Figures are in `results/`. The appendix lists the numbers the other sections need (results, claims vs. reality).

## 1. Paper summary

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

## 3. Implementation (core method)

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

## Variation: start Q near 0 instead of 253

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
| Huber baseline | 1.73 (1.7, 1.7, 1.8) | 1.32 | 53 | 314 / 866 |

Over the first 10 evaluations (500k steps) it is marginally ahead (0.70 vs. 0.63 stages), and later it is
slightly behind; both differences are within the seed spread. **So the optimistic start is not why the baseline
wins**: we can rule it out as an explanation for claim C1 failing.

---

## Appendix: numbers for the results and claims sections

**Learning (in-training evaluation, one game from 1-1 with 3 lives every 50k steps, 3 seeds, 2M steps).**
Figure: `results/fig_stages_cleared.png`.

| Run | Stages cleared, all 40 games | Last 10 games (per seed) | Games reaching 1-3 (of 120) |
|---|---|---|---|
| Huber DDQN (baseline, Marwan) | 1.32 | **1.73** (1.7, 1.7, 1.8) | 53 |
| **HL-Gauss (ours)** | 1.05 | 1.30 (1.3, 1.2, 1.4) | 18 |
| HL-Gauss, σ/ς = 0.25 (variation, Almothana) | 0.88 | 0.97 (1.0, 0.9, 1.0) | 3 |
| HL-Gauss, σ/ς = 0.25 (replication, Fares) | 0.84 | 1.00 (1.1, 0.9, 1.0) | 2 |
| Two-hot (ablation, Marwan) | 0.80 | 0.87 (0.8, 0.8, 1.0) | 0 |
| Two-hot (replication, Fares) | 0.85 | 0.90 (1.0, 0.7, 1.0) | 0 |
| Huber DDQN (baseline replication, Fares) | 1.20 | 1.47 (1.6, 1.7, 1.1) | 38 |
| HL-Gauss, Q starts ≈ 0 (variation, Fares) | 1.00 | 1.17 (1.3, 1.1, 1.1) | 10 |

**Held-out stage 2-1** (`eval_heldout.py`; no training run ever reached world 2; 1 greedy + 10 games at ε = 0.05
per checkpoint). Figure: `results/figures/heldout.png`. No agent clears 2-1. Furthest x:
- HL-Gauss: 903 greedy, 1024 with ε
- two-hot: 689 greedy, 912 with ε
- σ/ς = 0.25: 939 greedy, 915 with ε
- baseline: 314 greedy, 866 with ε (Marwan's runs); 705 / 983 in our replication

**Every stage** (`evaluate.py`, one game per stage, ends at the first death). Every HL-Gauss seed clears 1-1 and
nothing else. Mean x-distance is 1360 ± 101 on world 1 and 447 ± 19 on worlds 2-8.

**Claims vs. reality.**

| Claim | Our result | Verdict |
|---|---|---|
| C1: HL-Gauss beats regression | Baseline 1.73 (replication: 1.47) vs. HL-Gauss 1.30 stages (last 10 games); the baseline is ahead from about 0.9M steps | **Not reproduced** |
| C2: HL-Gauss beats two-hot | 1.30 vs. 0.87 and 0.90, in two independent sets of two-hot runs | **Reproduced** |
| C4: wide range of σ/ς works | σ/ς = 0.25 is clearly worse than 0.75 (0.97 vs. 1.30), barely above two-hot | **Partly**: σ matters more than the paper says |

Likely reasons C1 fails here:
- **Budget:** 2M steps vs. the paper's 200M frames.
- **Network size:** the paper's gains grow with network size, and we kept the small starter CNN.
- **Value range:** about 36× wider than the paper's, with rare +500 flag rewards that use only a few bins.
- **Deterministic dynamics:** Mario is deterministic. The paper is inconsistent about whether HL-Gauss helps there.
- **Not the optimistic start:** starting Q near 0 instead of 253 did not help (1.17 vs. 1.30).
