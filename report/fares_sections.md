# Report sections by Fares: §1 Paper summary, §2 Why this paper for Mario, §3 Implementation, §7.2 Variation

Figures are in `results/`. The appendix has the numbers the other sections need (results, claims vs. reality).

## 1. Paper summary

We implemented *Stop Regressing: Training Value Functions via Classification for Scalable Deep RL* by
J. Farebrother et al. (ICML 2024, arXiv 2403.03950).

In DQN-style methods the Q-network is normally trained by regression. It is pushed towards a bootstrapped target
y = r + γ Q_target(s', a') with a squared or Huber loss. The paper points out three problems with this. The target
is noisy, it keeps moving as the policy and the target network change, and the size of the loss depends on the size
of the target. The authors argue that this is a big reason why value-based RL doesn't get better when you make the
network bigger, while supervised learning, which uses cross-entropy, does.

Their fix is to train the value function as a classifier instead. The range of possible values [v_min, v_max] is cut
into m equal bins, and for each action the network outputs m logits, so it predicts a probability for every bin.
The Q-value is just the expected value under those probabilities. The scalar target y is then turned into a target
distribution over the same bins, and the network is trained with cross-entropy between the two.

The paper compares three ways to turn y into a distribution. Two-hot puts all
the probability on the two bins on either side of y, split so the expected value is exactly y. HL-Gauss, which is
the one they recommend, places a Gaussian N(y, σ²) on y and gives each bin the probability that falls inside it.
This spreads the target over a few neighbouring bins, and since neighbouring bins hold similar values, the loss now
"knows" which bins are close to each other. Two-hot throws that information away. The third option is the C51
target from distributional RL.

With bin width ς = (v_max − v_min)/m, edges z_i = v_min + iς, centres c_i = z_i + ς/2 and σ = 0.75ς, the method is:

- Q_θ(s, a) = Σ_i softmax(ℓ_θ(s, a))_i · c_i
- y = r + γ (1 − d) Q_target(s', argmax_a' Q_θ(s', a'))  (the usual Double DQN target)
- p̂_i(y) = [Φ((z_{i+1} − y)/σ) − Φ((z_i − y)/σ)] / [Φ((v_max − y)/σ) − Φ((v_min − y)/σ)]
- L(θ) = − Σ_i p̂_i(y) · log softmax(ℓ_θ(s, a))_i

Here Φ is the standard normal CDF, and the denominator rescales the target so it only counts the part of the Gaussian
that lies inside the range.

These are the claims from the paper that we test (numbered as in our proposal):

| | Claim |
|---|---|
| C1 | HL-Gauss does better than regression (MSE) for online DQN on Atari, in about 3/4 of 60 games (Fig. 4) |
| C2 | HL-Gauss does better than two-hot; in the online setting two-hot is even worse than MSE (Fig. 4) |
| C4 | A wide range of σ/ς values works, and all of them beat two-hot (§5.1.2, Fig. 13) |

The paper also claims that classification is more robust to noisy targets (C5) and to non-stationarity (C6), and
that the gains grow with network size.

A few things about the paper are worth keeping in mind. The method only works if the returns stay inside a known
range, and it adds new hyperparameters: the range [v_min, v_max], the number of bins m and the width σ. The paper doesn't say what to do when a target
falls outside the range, and the reference code doesn't clip, so it returns NaN when y is far outside. The
explanation of *why* classification helps is mostly empirical, and the authors themselves say cross-entropy doesn't
fully solve the problems it is aimed at (§7). Finally, the text in §5.2.1 and the caption of Figure 15 contradict
each other on whether HL-Gauss beats MSE when the dynamics are stochastic or deterministic. That one matters for us,
because Mario is deterministic.

## 2. Why this paper for Mario

HL-Gauss changes how the value function is learned, not how the agent explores, so we picked it for the problems
Mario causes when learning values.

The biggest one is the reward scale. Mario's training reward isn't clipped. Most steps are worth somewhere between
−31 and +12, but finishing a stage is worth +500, and the discounted returns go from about −49 to 577. With a
squared or Huber loss, the few transitions where Mario reaches the flag produce errors around 50× bigger than
everything else, so they end up dominating the gradient. With cross-entropy over bins, the gradient of each sample stays
the same size no matter how large the target is, which is exactly the scale-invariance the paper argues for.

The targets also keep moving. Every time the agent gets a bit further into a stage, the returns it bootstraps from
change, and the paper says classification copes with that better (C6). And we only have 2M steps per run, so
sample efficiency matters. The paper reports that HL-Gauss learns faster than regression on Atari for the same
number of frames (C1), and that is the claim we can test most directly.

What it does **not** try to fix is exploration or sparse rewards. The shaped x-progress reward is already dense,
and we kept the same ε-greedy exploration. It is also a small change to the course's Double DQN, which makes the
comparison clean (§3).

## 3. Implementation (core method)

Our method only changes how the value is represented and what loss is used, so comparing against the baseline
shows what the paper's idea adds and nothing else. The baseline is the course's Double DQN
with the Huber loss (`ddqn.py`), and ours is `hlgauss_ddqn.py`, which uses the projection that Abdulaziz wrote in
`hl_gauss.py`.

The network is the starter network up to the last layer: three convolutional layers with 64 channels (8×8 stride 4,
4×4 stride 2, 2×2 stride 1) on a stack of 4 grayscale 64 × 84 frames, then the features are joined with the one-hot
previous action and passed through a 512-unit hidden layer. The last layer outputs A × m logits instead of A values
(A = 8 actions, m = 101 bins), and the forward pass returns the expected Q-values Σ p_i c_i. Because of that, action
selection, the Double DQN target and the evaluation code work exactly as they do for the baseline.

Each update takes a batch of 32 transitions from the replay buffer. We compute the Double DQN target y from the
expected Q-values (the online network picks a* in s' and the target network scores it), clip y to [v_min, v_max],
and turn it into a distribution over the bins with HL-Gauss. The loss is the cross-entropy between that
distribution and the online network's logits for the action that was taken, with no gradient through the target.
Like the baseline, we clip the gradient norm to 10 and copy the online network into the target network every 2k
updates.

We had to change a few things to make the method fit Mario:

- The paper's value range [-10, 10] assumes clipped Atari rewards, which Mario doesn't have (−31 to +12 per step,
  +500 per stage). We measured the discounted returns and got [-49, 577] (§7.1), so we use **[-60, 660]**.
- That range is about 36× wider than the paper's, so we use **101 bins instead of 51**. With 51, each bin would be
  about 14 wide, roughly the most one step can earn. With 101 it's about 7.
- We **clip the target** to [v_min, v_max] before projecting it, so the formula can't produce NaN. We logged how
  often this happens and it was under 0.007% of targets in every run, so the range isn't too tight.
- From the starter code we kept the previous action as an input, because the frame stack can't show whether A is
  being held, and we kept treating a lost life as a terminal transition, because lives aren't in the observation.

All hyperparameters are the same as the baseline's, so the loss is the only difference between the two:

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

Every method trains on the course's shaped reward (x-progress, a time penalty, −25 for dying, +500 per stage, and
the episode ends after 15 steps without progress), and all evaluation uses the normal, unshaped game.

An update takes about 16% longer than the baseline's on the CPU (10.1 vs. 8.7 ms) and
about the same on the GPU. Every 10k steps we log the cross-entropy, the mean predicted Q, the mean target, the
entropy of the prediction and the fraction of clipped targets. Running `python hlgauss_ddqn.py` does the sanity
checks (shapes, expected Q, a learning step, saving and loading a checkpoint, `init_q`), and
`python train_hlgauss.py --seed N` reproduces a run.

## Variation: start Q near 0 instead of 253

We changed the starting Q because we noticed it started at 253. An untrained categorical network gives roughly the
same probability to every bin, so its expected Q lands in the middle of the range, which is 253 for us. The
baseline starts near 0, and real returns are mostly between −25 and 150. So early on, HL-Gauss is bootstrapping from
targets that are far too optimistic, and it takes about 300k steps for its Q to come down to the baseline's level
(`results/fig_q0.png`). We suspected this was holding HL-Gauss back early in training, and it was one of our guesses
for why the baseline wins.

To test it, `--init-q 0` sets the bias of the output layer to log p̂(0), the HL-Gauss target for a value of 0, so the
untrained network's prediction starts centred on 0 (`init_output_bias` in `hlgauss_ddqn.py`). Everything else
stayed the same: 3 seeds × 2M steps with the same settings.

It fixed the Q-values, which now start at about 6 like the baseline's and grow with it. But it did **not** make the
agent any better:

| Run | Last 10 games (per seed) | All 40 games | Games reaching 1-3 (of 120) | Held-out 2-1, furthest x (greedy / ε = 0.05) |
|---|---|---|---|---|
| HL-Gauss (Q starts ≈ 253) | 1.30 (1.3, 1.2, 1.4) | 1.05 | 18 | 903 / 1024 |
| HL-Gauss, Q starts ≈ 0 | 1.17 (1.3, 1.1, 1.1) | 1.00 | 10 | 910 / 875 |
| Huber baseline | 1.73 (1.7, 1.7, 1.8) | 1.32 | 53 | 314 / 866 |

Greedy is a single game per seed and swings a lot (one baseline seed stands still at x = 40), so compare the ε column.

Over the first 10 evaluations (500k steps) it's slightly ahead (0.70 vs. 0.63 stages), and later it's slightly
behind, but both gaps are within the spread between seeds. **So the optimistic start isn't why the baseline wins**,
and we can cross it off as the reason claim C1 fails.

---

## Appendix: numbers for the results and claims sections

**Learning** (in-training evaluation: one game from 1-1 with 3 lives every 50k steps, 3 seeds, 2M steps).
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

**Held-out stage 2-1** (`eval_heldout.py`; no training run ever got to world 2; 1 greedy game + 10 games at
ε = 0.05 per checkpoint). Figure: `results/figures/heldout.png`. No agent clears 2-1. Furthest x:
- HL-Gauss: 903 greedy, 1024 with ε
- two-hot: 761 greedy, 790 with ε (Marwan's runs); 689 / 912 in our replication
- σ/ς = 0.25 (replication): 939 greedy, 915 with ε
- baseline: 314 greedy, 866 with ε (Marwan's runs); 705 / 983 in our replication

**Every stage** (`evaluate.py`, one game per stage, ending at the first death). Every HL-Gauss seed clears 1-1 and
nothing else. Mean x-distance is 1360 ± 101 on world 1 and 447 ± 19 on worlds 2-8.

**Claims vs. reality.**

| Claim | What we got | Verdict |
|---|---|---|
| C1: HL-Gauss beats regression | Baseline 1.73 (replication: 1.47) vs. HL-Gauss 1.30 stages (last 10 games); the baseline is ahead from about 0.9M steps | **Not reproduced** |
| C2: HL-Gauss beats two-hot | 1.30 vs. 0.87 and 0.90, in two separate sets of two-hot runs | **Reproduced** |
| C4: a wide range of σ/ς works | σ/ς = 0.25 is clearly worse than 0.75 (0.97 vs. 1.30), only just above two-hot | **Partly**: σ matters more than the paper says |

Why we think C1 fails here:
- **Budget:** 2M steps, against the paper's 200M frames.
- **Network size:** the paper's gains grow with network size, and we kept the small starter CNN.
- **Value range:** about 36× wider than the paper's, and the rare +500 flag rewards only touch a few bins.
- **Deterministic dynamics:** Mario is deterministic, and the paper isn't consistent about whether HL-Gauss helps
  there.
- **Not the optimistic start:** starting Q near 0 instead of 253 didn't help (1.17 vs. 1.30).
