# Contribution statement

## Contribution statement

Each of us explains our own part in the TA interview. Code is in the repository; "runs" means the 3 × 2M-step
training runs.

| Member | Developed | Report / slides |
|---|---|---|
| **Fares** | Core method: `hlgauss_ddqn.py` (categorical Q-network, HL-Gauss Double DQN update, target clipping, `init_q`), `train_hlgauss.py`, the shared contract (`CONTRACT.md`). Full-method runs, independent replications of the baseline, the ablation and the variation, the Q ≈ 0 variation, the held-out 2-1 runs. All-stage evaluation (`evaluate.py`), figures (`plot_results.py`, `plot_targets.py`), game recordings (`record_games.py`). | Paper summary, why Mario, implementation; slides 1–3 |
| **Marwan** | Baseline: `train_baseline.py` (Huber Double DQN sharing every setting with the method), the compute budget benchmark (`docs/compute_budget.md`). Baseline and two-hot ablation runs. | Baseline, compute; slides 4–5 |
| **Abdulaziz** | Projection: `hl_gauss.py`, HL-Gauss and two-hot targets with their tests (`python hl_gauss.py`). Owner of the two-hot ablation. | Ablation; slide on the ablation |
| **Almothana** | Value range: reward-code analysis and `measure_returns.py` (measured returns that set [−60, 660]). σ/ς = 0.25 variation runs. | Value range, design variation; slide on the variation |
| **Alqaseem** | Held-out protocol and `eval_heldout.py` (stage 2-1, greedy + ε = 0.05), `plot_report.py` (report figures, summary table). | Evaluation, results, claims vs. reality, discussion; report and slide assembly |
