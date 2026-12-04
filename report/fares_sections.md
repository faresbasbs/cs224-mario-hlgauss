# Report draft: Fares's sections

> DRAFT. Rewrite this in your own words before submitting: the brief asks for the summary "in their own words",
> and the TA interview will test that you can explain every line. Numbers marked TBD come from the frozen runs.

## 1. Paper summary

**Problem.** Deep RL agents usually learn value functions by regression: the Q-network minimises the squared
(or Huber) error to a bootstrapped target. The targets are noisy and keep moving as the policy and target
network change. Regression losses also scale with the size of the target. The paper argues that this makes
value-based RL hard to scale to large networks and to tasks with very different reward scales.

**Core idea.** Treat value learning as **classification**:
- Split the value range [v_min, v_max] into m bins.
- Let the network output a categorical distribution over those bins for each action.
- Read the Q-value off as the expectation of that distribution.
- Turn the bootstrapped scalar target into a target distribution and minimise the **cross-entropy** between
  them.

The paper's preferred target is **HL-Gauss**: a Gaussian centred on the target, whose mass is split across the
bins. The smoothing spreads probability over neighbouring bins. Since neighbouring bins represent similar
values, this uses the ordinal structure of the bins, which Two-Hot does not.

**Key equations.** With bin edges z_i, centres c_i, width ς and σ = 0.75 ς:

- Q_θ(s, a) = Σ_i softmax(ℓ_θ(s, a))_i · c_i
- y = r + γ (1 − d) Q_target(s', argmax_a' Q_online(s', a'))  (the Double DQN target)
- p̂_i(y) = [Φ((z_{i+1} − y)/σ) − Φ((z_i − y)/σ)] / [Φ((v_max − y)/σ) − Φ((v_min − y)/σ)]
- L(θ) = − Σ_i p̂_i(y) log softmax(ℓ_θ(s, a))_i

**Assumptions:**
- Returns lie in a known, bounded range.
- The bin width is small enough to represent value differences that matter.
- σ is a meaningful smoothing scale. The paper uses σ/ς = 0.75 and reports that a wide range of values
  works.
- The paper's evidence that classification helps with noisy and non-stationary targets is partly empirical,
  and the authors note it is not a full explanation.

## 3. Implementation (core method)

**Architecture.** We keep the starter Double DQN network unchanged up to its last layer:
- 3 convolutional layers (64 channels; 8×8 kernel with stride 4, 4×4 with stride 2, 2×2 with stride 1)
- the CNN features are concatenated with the one-hot previous action
- a 512-unit hidden layer

Only the output layer changes, from A values to A × m logits. The network's forward pass returns the
expected Q-values, so action selection, the Double DQN target and the evaluation interface are identical to
the baseline. The only difference between the method and the baseline is **the value representation and the
loss** (`hlgauss_ddqn.py`).

**Update.** For each sampled transition:
1. Compute the Double DQN target y from expected Q-values (the online network picks the action, the target
   network evaluates it).
2. Project y onto the bins with HL-Gauss (`hl_gauss.py`, Abdulaziz).
3. Minimise the cross-entropy against the online logits of the action taken.

Gradients are clipped to norm 10, as in the baseline.

**Changes for Mario:**
- **Value range.** The paper uses [-10, 10] with clipped Atari rewards. Mario's shaped reward adds +500 per
  stage, and per-step rewards are about ±15. With γ = 0.9 the values reach about 650 near a flag
  (CONTRACT.md §4). We use [v_min, v_max] = [-60, 660]: every measured discounted return, both for random
  play and for the pretrained agent, falls in [-49, 577].
- **Number of bins.** We use 101 bins instead of the paper's 51 so the bin width (~7) stays below one step's
  maximum reward.
- **Clipping targets.** We clip y to [v_min, v_max] before projecting. The paper's reference code does not
  clip, and renormalising a Gaussian whose mass is almost entirely outside the support produces NaN.
- **Previous-action input.** Kept from the starter, because the frame stack does not show whether A is held.

**Hyperparameters.** These are identical to the baseline for a matched comparison:

| Hyperparameter | Value |
|---|---|
| γ | 0.9 |
| Learning rate | 2.5e-4 (Adam) |
| Batch size | 32 |
| Replay buffer | 30k |
| Learning starts after | 5k transitions |
| Target sync | every 2k updates |
| ε | 1.0 → 0.05, decay 0.99999 per step |
| Budget | 2M environment steps per run, from scratch |
| Seeds | 3 |

Method-specific settings: m = 101, σ/ς = 0.75, [v_min, v_max] = [-60, 660].

**Reward shaping.** We use the course's shaped training reward unchanged for both methods: x-progress, time
penalty, −25 on death, +500 per stage, and the stall kill. A lost life is stored as a terminal transition
because lives are not visible in the observation.

**Observation: initial values.** With random weights the predicted distribution is close to uniform, so the
initial Q-value is about the midpoint of the support, ≈ 300 for [-60, 660]. In our CPU check the mean Q of an
untrained network was 261. The baseline starts near 0, and true values are mostly between -25 and 150, so
early HL-Gauss targets are optimistic until learning pulls them down. Optimism may also encourage early
exploration. Possible variation: initialise the output-layer bias so the initial mass sits near 0 ("we changed
X because we observed Y").

In the full runs (`results/fig_q_mean.png`), the mean Q of the actions taken starts at about 253. It falls to about
82 by 60k steps, then settles at about 110 from about 300k steps onwards, the same in all 3 seeds. The optimistic
start therefore washes out within the first 3% of training.

**Results of the full method (3 seeds, 2M steps).** All seeds clear 1-1 in the in-training evaluation from about
350k steps on (`results/fig_stages_cleared.png`). At 2M steps, seeds 0 and 1 clear one stage and seed 2 clears
two. In the per-stage evaluation (`evaluate.py`, greedy, one game per stage), every seed completes 1-1 and none
completes another stage. Mean x-distance is 1360 ± 101 on world 1 and 447 ± 19 on the held-out worlds 2-8.

**Comparison** (in-training evaluation, one game from 1-1 every 50k steps; 3 seeds each, 2M steps):

| Run | Stages cleared, all 40 games | Last 10 games (per seed) | Games reaching 1-3 (of 120) |
|---|---|---|---|
| Huber DDQN (baseline, Marwan) | 1.32 | 1.73 (1.7, 1.7, 1.8) | 53 |
| **HL-Gauss (ours)** | 1.05 | 1.30 (1.3, 1.2, 1.4) | 18 |
| HL-Gauss, σ/ς = 0.25 (variation, Almothana) | 0.88 | 0.97 (1.0, 0.9, 1.0) | 3 |
| HL-Gauss, σ/ς = 0.25 (replication, ours) | 0.84 | 1.00 (1.1, 0.9, 1.0) | 2 |
| Two-hot (ablation, Marwan) | 0.80 | 0.87 (0.8, 0.8, 1.0) | 0 |
| Two-hot (replication, ours) | 0.85 | 0.90 (1.0, 0.7, 1.0) | 0 |

- **In our setting HL-Gauss does not beat the regression baseline.** The baseline is ahead from about 0.9M steps
  on (`results/fig_stages_cleared.png`). This is the opposite of the paper's main claim; possible reasons for the
  report's claims-vs-reality section:
  - our budget is small (2M steps vs 200M frames in the paper);
  - the paper's gains are largest with big networks and noisy targets, and we keep the small starter CNN;
  - our value range is about 36× wider than the paper's, with rare +500 flag rewards that sit in a handful of bins;
  - the optimistic initial Q (about 253) costs early steps.
- **The Gaussian smoothing matters, in the direction the paper predicts.** HL-Gauss beats two-hot, which
  projects onto 2 bins without smoothing, in both independent sets of two-hot runs, and beats the narrower
  σ/ς = 0.25. Wider smoothing is better: 0.75 > 0.25 > two-hot.
- **Value scale.** After the initial transient, Q settles at about 110 for every method, including the baseline
  (`results/fig_q_mean.png`), so the classification loss does not change the learned value scale.

**Cost.** One update takes 10.1 ms vs. 8.7 ms for the baseline (batch 32, CPU, 20 threads), about 17% more.

**Diagnostics** logged every 10k steps:
- cross-entropy loss
- mean predicted Q
- mean target
- entropy of the predicted distribution
- fraction of targets clipped to the range
