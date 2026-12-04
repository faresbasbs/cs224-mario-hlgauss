# Report sections by Marwan: §2 Baseline, §5 Compute and reproducibility

> Drafted by Fares from `results/baseline.md`, `docs/compute_budget.md` and the run logs, for Marwan to check,
> correct and put in his own words.

## 2. Baseline: Double DQN with the Huber loss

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

## 5. Compute and reproducibility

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

## Submission

**[To decide by 12:00, Fri 4 Dec.]**
- **Checkpoint for `submission/final.pt`.** The baseline is our strongest agent (seeds 1 and 2 clear 2 stages in
  `verify.py`). HL-Gauss seed 2 also clears 2 stages (score 38,400) and is the method the project is about.
- **Upload package:** [code zip of the repo at the final commit, report PDF, slides, `submission/final.pt`;
  confirm against the course page].
