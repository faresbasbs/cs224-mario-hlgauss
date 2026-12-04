# Compute budget and run plan

Owner: Marwan. Decided Sun 29 Nov.

**Budget: 2,000,000 environment steps per run.** It is the same for every run (baseline, full method, ablation,
variations), and every run starts from scratch.

## Where runs can go

We compare runs at the same number of steps, not the same wall-clock time, so any of these machines can run any
run:

| Machine | Measured throughput |
|---|---|
| Marwan's RTX 5070 (12 GB) | About 800–850 steps/s in total with 8–12 runs at once (below) |
| Fares's RTX 4070 | 222 steps/s with 3 seeds in parallel |
| Ibex | Access issues; use it if it starts working |

Record which machine each run used when you share its results, so the report can state it.

The 5070 alone could finish every run before the Tue 1 Dec results freeze (see the hours below). The 4070 and Ibex
add capacity, which shortens the wait and makes reruns cheaper.

## Benchmark (RTX 5070)

- **How:** `python bench_throughput.py` (each agent alone) and `python bench_throughput.py --parallel N`. Full
  output: [results/benchmark_rtx5070.txt](../results/benchmark_rtx5070.txt).
- **What was timed:** the training loop of `train_hlgauss.py`, learning phase only.
- **ε was pinned at 0.05**, so almost every step also ran a forward pass to pick the action, as it does late in
  training. That makes the numbers conservative.
- **Classification runs used two-hot.** `hl_gauss.py` isn't merged yet. Its network and loss are the same; the
  HL-Gauss projection only adds a few elementwise operations per update.

| Runs at once | Steps/s per run (baseline / classification) | Steps/s total |
|---|---|---|
| 1 | 258 / 236 | — |
| 3 | 214 / 206 | 633 |
| 4 | 186 / 182 | 735 |
| 8 | 101 / 101 | 806 |
| 9 | 91 / 90 | 816 |
| 12 | 71 / 70 | 849 |

- **The GPU saturates at about 800–850 steps/s total.**
- **The baseline and the classification agent run at nearly the same speed.**
- **12 runs at once fit in memory:** 7.3 of 12.2 GB on the GPU and 21 of 30 GB of RAM, desktop included.

## Hours at 2M steps on the RTX 5070

Hours are for the slowest run, plus about 15% for the evaluation games (one every 50k steps) and margin.

| Runs at once | Example | Hours |
|---|---|---|
| 3 | The baseline's 3 seeds | ~3 |
| 9 | Full method + ablation + one σ variation | ~7 |
| 12 | All four configurations at once | ~9 |

- **The baseline can start first:** it only needs `train_baseline.py` merged.
- **The other runs need two things:** `hl_gauss.py` merged and the value range frozen (target: Mon 30 Nov
  morning).
- **There's slack:** even starting Monday morning, every run finishes with time to rerun them all once before
  the freeze.

**A killed run starts over.** Runs can't resume from a checkpoint, so a crash, reboot or sleep loses the whole run.
Keep the machine on, with suspend disabled, while runs are active.

## Why 2M steps

| Steps per run | Hours for 9 runs at once on the 5070 |
|---|---|
| 1M | ~3.5 |
| **2M** | **~7** |
| 3M | ~10.5 |

- **2M fits with room for a full rerun.** 3M also fits, but leaves no room for a rerun.
- **2M is twice the starter's budget.** The starter's `pretrained.pt` trained for 1M steps and clears 2 stages, so
  the agents get more room to differ.
- **The ε schedule stays as it is.** ε reaches 0.05 after ln(0.05) / ln(0.99999) ≈ 300k steps, which is 15% of
  the budget.
