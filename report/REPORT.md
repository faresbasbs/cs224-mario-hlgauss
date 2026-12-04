# Stop Regressing on Super Mario: HL-Gauss Classification for Double DQN

*Fares, Marwan, Abdulaziz, Almothana, Alqaseem (CS224 project, December 2026)*

**Code:** https://github.com/faresbasbs/cs224-mario-hlgauss. Its README lists the command that reproduces every run and figure.

## 1. Paper summary

*Owner: Fares*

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

*Owner: Fares*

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

## 3. Implementation

*Owner: Fares*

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

## 4. Results vs. baseline

### 4.1 Baseline: Double DQN with the Huber loss

*Owner: Marwan*

**What it is.** The same Double DQN (`ddqn.py`) that is given as starter code, unchanged. The network is the same CNN as the method's: 3 convolutional layers, the one-hot previous action, a 512-unit hidden layer, and 8 outputs, one Q-value per action.
It regresses Q(s, a) onto the Double DQN target y = r + γ(1 − d) Q_target(s', argmax_a' Q_online(s', a')) with the
Huber loss.

**Why it is a fair comparison.**
- `train_baseline.py` imports its hyperparameters from `train_hlgauss.py`: γ, learning rate, batch, buffer, target sync,
  ε schedule, gradient clipping, start stage, evaluation schedule and logging, so that the two can be properly compared. The
  only difference is the last layer and the training loss used: `DDQNAgent` with the Huber loss vs. `HLGaussDDQNAgent` with cross-entropy.
- Both start **from random weights** with ε = 1.0. The course's `train.py` would continue training from `pretrained.pt`, which
  would give the baseline a 1M-step head start, so we did not use it.
- Both use the same training budget (2M environment steps) and the same seeds (0, 1, 2), and for both we logged in `train_metrics.csv` every 10k steps and in `eval.csv` every 50k steps.

**Results** (`results/baseline.md`). The baseline clears **1.73 stages** on average over the last 10 evaluation
games (per seed: 1.7, 1.7, 1.8) and 1.32 over all 40 evaluation runs per seed; in `verify.py`, the final models of seeds 1 and 2
clear 2 stages. Single games vary a lot, so we compare methods on averages, not single final games. Its mean Q
levels off at 106–118 after 250k steps.

### 4.2 Evaluation protocol

*Owner: Alqaseem*

We set the evaluation runs to use:
1. the **unshaped** game rules (no winning bonus and no stall kill)
2. the **greedy** policy

Since the emulator is deterministic, the greedy agent always plays the same game. We use three protocols:

1. **Learning curves.** Throughout training, every 50k steps we play one game from 1-1 with 3 lives, the same game
   `verify.py` plays (40 games per run). We report the average stages cleared over all 40 games and over the last
   10, per seed, and then we average them over the 3 seeds.
2. **Held-out stage 2-1** (`eval_heldout.py`). No training run ever got past 1-3, so the second world is never
   reached during training; the code checks this against each run's `eval.csv`. Per checkpoint: 1 greedy game + 10
   games with 5% random actions (ε = 0.05, seeded), with 3 lives until it clears the stage or the game is over.
   Metrics: cleared or not, and furthest horizontal position (x-distance).
3. **Every stage** (`evaluate.py`). One greedy game starting at each of the 32 stages of Mario, ending at the flag or
   at the first death. Completion and x, split into seen (world 1) and held-out (worlds 2-8), to tell memorizing
   the practiced stages apart from generalizing.

**No checkpoint selection.** Every number comes from the final checkpoint (`final.pt`) at 2M steps or from the fixed
evaluation schedule. Nothing was cherry-picked by looking at held-out results, in order to evaluate the methods
fairly.

**Runs compared:** each method was trained with 3 seeds for 2M steps, with identical settings except the value
loss: the Huber baseline, HL-Gauss, the two-hot ablation and the σ/ς = 0.25 variation. The baseline, two-hot and
σ/ς = 0.25 were also replicated independently on a second machine, to verify the results.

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

- Every method learns to win stage 1-1 by around 400k steps.
- After about 0.9M steps the baseline pulls ahead and keeps improving. HL-Gauss (σ/ς = 0.75) improves more slowly,
  and two-hot and σ = 0.25 plateau at about one stage.
- In the first set, the baseline and HL-Gauss seeds don't overlap: even the worst baseline seed (1.7) is above the
  best HL-Gauss seed (1.4). The baseline replication scores lower (1.47), and one of its seeds (1.1) falls below
  every HL-Gauss seed. So the gap is real, but smaller than the first set suggests: 1.60 over all 6 baseline seeds
  vs. 1.30. We got the same order, baseline > HL-Gauss > σ 0.25 ≈ two-hot, in both sets of runs.

**Held-out stage 2-1** (`results/figures/heldout.png`; Marwan's runs: `results/heldout_2-1.md`). **No agent clears
2-1.** Furthest x:

| Run | Greedy (3 games) | ε = 0.05 (30 games) |
|---|---|---|
| HL-Gauss | 903 ± 135 | **1024** |
| two-hot (Marwan) | 761 ± 348 | 790 |
| two-hot (replication) | 689 ± 156 | 912 |
| σ/ς = 0.25 (replication) | 939 ± 433 | 915 |
| baseline (Marwan) | 314 ± 204 | 866 |
| baseline (replication) | 705 ± 470 | 983 |

- The baseline's lead on world 1 doesn't carry over to the held-out stage: in both sets of baseline runs it gets no
  further than HL-Gauss, even though it wins the most stages in training.
- The greedy column is one deterministic game per seed and swings a lot: one seed in each baseline set stood still
  at x = 40 until the 5,000-step max limit. The ε = 0.05 column (30 games) is more reliable, and there the gap
  between methods is small.

**Every stage** (`results/fig_eval_stages.png`):
- Every HL-Gauss and σ = 0.25 seed wins 1-1 when started there, and nothing else.
- The average x-distance on world 1 is about 1260–1360 for HL-Gauss and σ = 0.25, and 991 for two-hot, where only
  one seed wins 1-1. On worlds 2-8 it is about 430–450 for all three.
- So no agent generalizes beyond the stages it practiced.

**Training diagnostics** (`results/figures/train_metrics.png`): less than 0.007% of targets had to be clipped in any
run, so the value range [-60, 660] was wide enough. The starting Q and the predicted entropy are discussed in §7.

![Stages cleared per evaluation game (one game from 1-1 with 3 lives every 50k steps), mean over 3 seeds with the min-max range.](../results/fig_stages_cleared.png)

*Figure: Stages cleared per evaluation game (one game from 1-1 with 3 lives every 50k steps), mean over 3 seeds with the min-max range.*

![Furthest x on the held-out stage 2-1, per checkpoint.](../results/figures/heldout.png)

*Figure: Furthest x on the held-out stage 2-1, per checkpoint.*

## 5. Ablation

*Owner: Abdulaziz*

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

**Mario setting: the value range.** HL-Gauss needs a fixed range `[v_min, v_max]` so we can assign bins. The paper
uses `[-10, 10]` because Atari's rewards are clipped. Mario's reward is not clipped (−31 to +12 per step, +500 per
stage cleared), so we changed the range because of what we measured: a random-action model and the pretrained one
each played 100k steps, and their discounted returns (γ = 0.9, `measure_returns.py`) went from −49.2 to 115.3 and
from −47.3 to 576.8 (`pretrained.pt` with ε = 0.05). We chose `[-60, 660]` with 101 bins (7.1 each). During
training, at most 0.007% of the training targets fell outside the range, and 0% by the end.

**Training and hyperparameter.** All training starts at stage 1-1 and goes on into later stages. No run ever got
past 1-3, so 2-1 is an unseen test level. σ is the one new hyperparameter HL-Gauss adds besides the range. The
paper claims that a wide range of σ/ς works and always beats two-hot (§5.1.2, Fig. 13; claim C4). We changed σ/ς
from the default 0.75 to 0.25 to test the narrow end of that claim; everything else is unchanged
(`--sigma-ratio 0.25`). At our bin width, σ/ς = 0.75 spreads the mass over 4 bins, while 0.25 puts it on 2 bins,
very similar to two-hot (Figure in §5). 3 seeds × 2M steps from scratch, run by Almothana on an RTX 5070 under
WSL2 (286 min), and again independently by Fares on an RTX 4070 SUPER.

**Results.** Stages cleared in the test games during training (one game from 1-1 every 50k steps):

| Run | Last 10 games | All 40 games | Games reaching 1-3 (of 120) |
|---|---|---|---|
| σ/ς = 0.75 | 1.30 | 1.05 | 18 |
| σ/ς = 0.25 (Almothana) | 0.97 | 0.88 | 3 |
| σ/ς = 0.25 (Fares) | 1.00 | 0.84 | 2 |
| Two-hot ablation, for reference | 0.87–0.90 | 0.80–0.85 | 0 |

The narrower Gaussian lost about 0.3 stages against the wider one, but it's still about 0.1 above two-hot. On the
unseen level 2-1, Fares's σ/ς = 0.25 models reach x ≈ 939 with the best move and 915 with ε = 0.05, about the
same as HL-Gauss.

**Conclusion.** The order is 0.75 > 0.25 > two-hot in both sets of runs. So the claim that a wide range of σ/ς
works only partly holds here: at 0.25 the Gaussian is narrower than one bin, and the target is almost two-hot.
The default 0.75 is the safer choice.

### 7.2 Variation: start Q near 0 instead of 253

*Owner: Fares*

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

![Left: mean predicted Q over the first 500k steps. Right: stages cleared per evaluation game. Mean over 3 seeds, band = min to max.](../results/fig_q0.png)

*Figure: Left: mean predicted Q over the first 500k steps. Right: stages cleared per evaluation game. Mean over 3 seeds, band = min to max.*

## 8. Contribution statement

Each of us explains our own part in the TA interview. Code is in the repository; "runs" means the 3 × 2M-step
training runs.

| Member | Developed | Report |
|---|---|---|
| **Fares** | Core method: `hlgauss_ddqn.py` (categorical Q-network, HL-Gauss Double DQN update, target clipping, `init_q`), `train_hlgauss.py`, the shared contract (`CONTRACT.md`). Full-method runs, independent replications of the baseline, the ablation and the variation, the Q ≈ 0 variation, the held-out 2-1 runs. All-stage evaluation (`evaluate.py`), figures (`plot_results.py`, `plot_targets.py`), game recordings (`record_games.py`). | Paper summary, why Mario, implementation |
| **Marwan** | Baseline: `train_baseline.py` (Huber Double DQN sharing every setting with the method), the compute budget benchmark (`docs/compute_budget.md`). Baseline and two-hot ablation runs. | Baseline, compute |
| **Abdulaziz** | Projection: `hl_gauss.py`, HL-Gauss and two-hot targets with their tests (`python hl_gauss.py`). Owner of the two-hot ablation. | Ablation |
| **Almothana** | Value range: reward-code analysis and `measure_returns.py` (measured returns that set [−60, 660]). σ/ς = 0.25 variation runs. | Value range, design variation |
| **Alqaseem** | Held-out protocol and `eval_heldout.py` (stage 2-1, greedy + ε = 0.05), `plot_report.py` (report figures, summary table). | Evaluation, results, claims vs. reality, discussion; report assembly |

## 9. Limitations and conclusions

*Owner: Alqaseem*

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
- **Not the optimistic start.** We tested this one: starting Q near 0 instead of 253 fixes the Q-values, but not
  the performance (1.17 vs. 1.30 stages; §7).

**What does hold** is the main idea behind the method. Spreading the target over neighboring bins helps: HL-Gauss
beats two-hot, and the wider Gaussian beats the narrower one (σ/ς 0.75 > 0.25 > two-hot). We saw this in two
separate sets of runs.

**Limitations:**
- We only have 3 seeds per method, and the two baseline sets differ (1.73 vs. 1.47), so the size of the gap is
  only a rough estimate.
- Each evaluation game is a single deterministic game.
- The held-out test only uses one stage (2-1), and the every-stage test doesn't include the baseline.
- We didn't tune hyperparameters for either method; both use the starter code's settings.

**Conclusion.** With our 2M-step budget and the starter network, HL-Gauss trains stably and does better than its
own ablations, but it does **not** beat the Huber-loss Double DQN baseline. So the paper's claim that HL-Gauss
beats two-hot carries over to Mario, but the claim that it beats regression doesn't, at least at this scale.
If we had more time, we would try:
- a bigger network and longer training,
- a narrower or symlog value range.

