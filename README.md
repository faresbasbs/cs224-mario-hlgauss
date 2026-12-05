# CS224 Super Mario RL: Classification-based DDQN (HL-Gauss)

We implement **"Stop Regressing: Training Value Functions via Classification for Scalable Deep RL"**
(Farebrother et al., ICML 2024) on Super Mario Bros, starting from the course's Double DQN (v1.1 starter code).

**Core idea:** instead of regressing Q-values with a Huber loss, the network predicts a distribution over value
bins for each action. The Double DQN target is turned into a Gaussian-smoothed histogram (**HL-Gauss**) and the
loss is cross-entropy. Equations and interfaces are in **[CONTRACT.md](CONTRACT.md)**.

> **All work goes through pull requests, reviewed by another team member. Read [CONTRIBUTING.md](CONTRIBUTING.md)
> before your first change.**

## Team and ownership

| Member | Role | Owns |
|---|---|---|
| Fares | Core method | Paper, equations, `hlgauss_ddqn.py`, `train_hlgauss.py`, 3-seed full-method results |
| Marwan | Baseline and compute | Huber DDQN baseline (3 seeds), compute budget, README, reproducibility, submission |
| Abdulaziz | Component and ablation | `hl_gauss.py` (HL-Gauss + two-hot projection), tests, 3-seed ablation, mock interview |
| Almothana | Mario adaptation | Environment and level settings, value-range measurement, justified variation (3 seeds) |
| Alqaseem | Evaluation and analysis | Held-out protocol, plots, claims vs. reality, report/slides assembly |

## Timeline

| Date | Milestone |
|---|---|
| Fri 27 Nov | **Freeze:** paper, `CONTRACT.md`, budget, seeds, levels. Baseline starts. |
| Sat 28 Nov | **Build:** core and projection tested separately; value range measured; evaluator tested. |
| Sun 29 Nov | **Connect:** merge core + projection in the morning, then launch the full method, ablation and variation. |
| Mon 30 Nov | **Run:** debug, publish logs as they arrive. |
| Tue 1 Dec | **Freeze results:** select checkpoints on validation only. |
| Wed 2 Dec | **Evaluate:** held-out evaluation; finish report sections and slides. |
| Thu 3 Dec | **Submit.** |

## Status

| Part | State |
|---|---|
| Core method (`hlgauss_ddqn.py`) | Done; sanity checks pass, GPU smoke test passed (222 steps/s on an RTX 4070 SUPER) |
| Projection (`hl_gauss.py`) | Done (Abdulaziz): HL-Gauss + two-hot, synthetic tests in `python hl_gauss.py` |
| Value range `[v_min, v_max]` | **`[-60, 660]`**, confirmed by measured returns (CONTRACT.md §4, `results/value_range.txt`) |
| Step budget | **2M steps per run** (CONTRACT.md §3; benchmark in [docs/compute_budget.md](docs/compute_budget.md)) |
| Full method (HL-Gauss, 3 seeds) | Done (Fares): 2M steps per seed, logs in `results/training/hl_gauss_seed*` |
| Baseline (Huber DDQN, 3 seeds) | Done (Marwan): 2M steps per seed, results in [results/baseline.md](results/baseline.md) |
| Ablation (two-hot, 3 seeds) | Done (Marwan): 2M steps per seed, results in [results/ablation_two_hot.md](results/ablation_two_hot.md) |
| Variation σ/ς = 0.25 (3 seeds) | Done (Almothana): 2M steps per seed, results in [results/variation_sigma025.md](results/variation_sigma025.md) |
| Comparison and figures | Done: `results/fig_*.png`, per-stage evaluation `results/eval_final.csv`, table in `report/fares_sections.md`. Independent replications: `baseline_rep`, `two_hot_rep`, `sigma025_rep`. Q ≈ 0 variation: `hl_gauss_q0`, `results/fig_q0.png` |
| Report and slides | Assembled: [report/REPORT.pdf](report/REPORT.pdf) (built from each owner's `report/<name>_sections.md` by `python report/build_report.py`) and [slides/](slides/) |

## Files

| File | Description |
|---|---|
| `CONTRACT.md` | Equations, interfaces, frozen settings |
| `hlgauss_ddqn.py` | Core method: categorical Q-network + cross-entropy DDQN agent (`python hlgauss_ddqn.py` runs its checks) |
| `projection_mock.py` | Two-hot placeholder for `hl_gauss.py`; also defines the shared `bin_centers()` |
| `train_hlgauss.py` | Trains the full method, the ablation (`--projection two_hot`) and variations (`--sigma-ratio`, `--v-min/--v-max`, `--num-bins`) |
| `evaluate.py` | Per-stage evaluation of checkpoints on all 32 stages: completion and x-distance, seen (world 1) vs held-out (worlds 2-8) |
| `eval_heldout.py` | Held-out evaluation (Alqaseem): one held-out stage (default 2-1) with 3 lives like `verify.py`, 1 greedy + 10 ε = 0.05 games per checkpoint |
| `plot_report.py` | Report figures (Alqaseem) in `results/figures/`: training curves, 6-panel diagnostics, held-out plot, `summary.csv` |
| `plot_targets.py` | Figures of one training target over the bins: two-hot vs. HL-Gauss σ/ς 0.25 and 0.75 (`results/figures/targets_*.png`) |
| `plot_results.py` | Report figures in `results/`: learning curves (mean and min..max over seeds) and evaluation bars |
| `ddqn.py` | Starter Double DQN: our regression **baseline** (unchanged) |
| `train_baseline.py` | Trains the baseline (one seed), with the same loop and logs as `train_hlgauss.py` |
| `train.py` | Starter trainer (not used for our results) |
| `agent.py` | Checkpoint loading/saving and policy interface; loads both baseline and HL-Gauss checkpoints |
| `mario_env.py` | Environment and game evaluation (starter) |
| `verify.py` | Plays one game and reports stages cleared and score (starter) |
| `pretrained.pt` | Starter DDQN checkpoint (1M steps) |
| `bench_throughput.py` | Training speed benchmark used for the step budget |
| `results/training/<run>_seed<N>/final.pt` | Our trained models (HL-Gauss, baseline, two-hot and the σ = 0.25 / 1.5 variations), 2M steps each. Demo checkpoint: `hl_gauss_seed2/final.pt` (clears 2 stages in `verify.py`) |
| `results/heldout_2-1.md` | Test of the trained models on the unseen level 2-1 |
| `wheels/` | Course build of `nes-py` |
| `results/` | Result CSVs, summaries and figures: training logs in `results/training/`, per-stage evaluation in `results/eval_final.csv`, baseline in `results/baseline.md`, ablation in `results/ablation_two_hot.md` |
| `docs/compute_budget.md` | Step budget, benchmark results, hardware and run plan |

## Setup

Train on a GPU (e.g. Ibex). Install [uv](https://docs.astral.sh/uv/), then:

```sh
uv venv --python 3.13
source .venv/bin/activate          # Windows PowerShell: .\.venv\Scripts\Activate.ps1
uv pip install --find-links wheels "nes-py==9.0.1+cs224f26.4" "gym-super-mario-bros==9.1.0" "gymnasium==1.4.0" "numpy==2.3.5" pillow
uv pip install "torch==2.14.1" --index-url https://download.pytorch.org/whl/cu126
```

Check the installation:

```sh
python mario_env.py
python ddqn.py
python hlgauss_ddqn.py
python verify.py pretrained.pt
```

## Running

```sh
# Baseline (one seed); --name matches the run name used by plot_results.py
python train_baseline.py --seed 0 --name baseline

# Full method (one seed)
python train_hlgauss.py --seed 0

# Ablation: two-hot instead of HL-Gauss
python train_hlgauss.py --seed 0 --projection two_hot

# Variation, e.g. narrower Gaussian
python train_hlgauss.py --seed 0 --sigma-ratio 0.25

# Smoke test before hl_gauss.py is merged
python train_hlgauss.py --seed 0 --projection two_hot --steps 20000
```

Outputs go to `runs/<name>_seed<seed>/` (`train_metrics.csv`, `eval.csv`, checkpoints). That folder is
git-ignored.

To evaluate a checkpoint:

```sh
python verify.py runs/hl_gauss_seed0/final.pt                                       # one game from 1-1
python evaluate.py "runs/*_seed*/final.pt" --out results/eval_final.csv            # every stage, every run
python plot_results.py --runs results/training --eval results/eval_final.csv      # figures in results/
python eval_heldout.py runs/*_seed*/final.pt --level 2-1 --out results/heldout_eval.csv   # held-out stage, 3 lives
python plot_report.py                                                               # figures in results/figures/
```

## Submission interface (from the course)

`agent.load_policy(path)` returns an object with `actions`, `reset()` and `act(obs)`. Observations are uint8
arrays of shape `(4, 64, 84)`. Start and select buttons are not allowed. The verifier starts at 1-1 and plays
until Game Over or completion of 8-4.
