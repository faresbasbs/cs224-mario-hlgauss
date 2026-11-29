# HL-Gauss DDQN: equations sheet and interface contract (Day 1 freeze)

Paper: Farebrother et al., *Stop Regressing: Training Value Functions via Classification for Scalable Deep RL*,
ICML 2024. Owner of this document: Fares (core method).

> Status: DRAFT. Values marked **TBD** are frozen at kickoff. Check the paper's defaults (σ/ς ratio, bin
> construction) against the PDF before freezing.

## 1. Equations

**Bins.** `m` equal-width bins over `[v_min, v_max]`:

- bin width `ς = (v_max − v_min) / m`
- edges `z_i = v_min + i·ς`, for `i = 0..m`
- centres `c_i = z_i + ς/2`, for `i = 0..m−1`

**Categorical Q-network.** For each action `a`, the network outputs `m` logits `ℓ(s, a) ∈ R^m`.

    p_θ(i | s, a) = softmax(ℓ(s, a))_i
    Q_θ(s, a)     = Σ_i p_θ(i | s, a) · c_i

The CNN trunk and the previous-action one-hot input are the same as the baseline. Only the last layer
changes: `512 → A·m` instead of `512 → A`.

**Double DQN target (scalar, unchanged).** The previous action of `s'` is `a`.

    a* = argmax_a' Q_online(s', a')
    y  = r + γ · (1 − d) · Q_target(s', a*)

A lost life is stored as terminal (`d = 1`), as in the starter code.

**Projection (Abdulaziz's component).** It turns the scalar `y` into a target distribution over the bins.

- *HL-Gauss* (the paper's method): put a Gaussian `N(y, σ²)` on `y` and give each bin its probability mass.

      p̂_i = [Φ((z_{i+1} − y)/σ) − Φ((z_i − y)/σ)] / [Φ((v_max − y)/σ) − Φ((v_min − y)/σ)]

  with `σ = σ_ratio · ς`. The paper recommends `σ_ratio ≈ 0.75`, so the Gaussian spreads over about 6 bins.
- *Two-hot* (ablation / off-switch): clip `y` to `[c_0, c_{m−1}]` and split its mass between the two
  neighbouring centres, so that `Σ p̂_i c_i = y` exactly.

**Loss.** Cross-entropy between the target distribution and the prediction for the action taken.

    L(θ) = − Σ_i p̂_i(y) · log p_θ(i | s, a)

No gradient flows through `p̂` because the target is computed under `no_grad`.

## 2. Interface contract

### Projection: Abdulaziz, file `hl_gauss.py`

```python
def project(y: torch.Tensor,        # (B,) float32: scalar TD targets
            v_min: float, v_max: float,
            num_bins: int,
            sigma: float,          # absolute std (= sigma_ratio * bin width); ignored by two_hot
            mode: str = "hl_gauss" # "hl_gauss" | "two_hot"
            ) -> torch.Tensor:     # (B, num_bins) float32, same device as y; every row sums to 1
```

Requirements:

- Values of `y` outside `[v_min, v_max]` must not produce NaN; their mass goes to the edge bins.
- No gradient is needed.
- Bins are built exactly as in §1. Use `bin_centers(v_min, v_max, num_bins)` from `projection_mock.py` so we
  agree on them.
- Tests on synthetic inputs:
  - `y` exactly on a centre
  - `y` at `v_min` and `v_max`
  - `y` outside the range
  - `Σ p̂ c ≈ y` inside the range (exact for two-hot, approximate for HL-Gauss away from the edges)
  - a batch on the GPU

Until Day 3 the core uses `projection_mock.project`, which implements `two_hot` only. Integration swaps a
single import.

### Core: Fares, file `hlgauss_ddqn.py`

- `HLGaussConfig(AgentConfig)` adds `num_bins`, `v_min`, `v_max`, `sigma_ratio` and `projection` (the mode).
- `HLGaussDDQNAgent` keeps the same public API as `DDQNAgent`: `select_action`, `store`, `learn`,
  `sync_target` and `epsilon`. `train.py`, `agent.py` and `verify.py` therefore need only small changes.
- `net(x, prev, model)` returns **expected Q values** of shape `(B, A)`, so greedy action selection is
  unchanged. `net.logits(x, prev, model)` returns `(B, A, m)`.
- Checkpoints store the extra config fields. `agent.load_agent` detects `num_bins` in the checkpoint and
  rebuilds the HL-Gauss agent.

### Logged metrics: Alqaseem

`learn()` returns:

| Metric | Meaning |
|---|---|
| `loss` | cross-entropy loss |
| `q_mean` | mean expected Q for the actions taken |
| `target_mean` | mean scalar target `y` |
| `entropy` | mean entropy of the predicted distribution |
| `clip_frac` | fraction of targets `y` outside `[v_min, v_max]` |

`clip_frac` should stay near 0. If it doesn't, the value range is wrong.

## 3. Settings to freeze at kickoff

| Setting | Proposal | Owner |
|---|---|---|
| `v_min`, `v_max` | **TBD**, from the measured discounted returns (γ = 0.9). The placeholder is `[-50, 600]`. | Almothana |
| `num_bins` | 101 | Fares / Almothana |
| `sigma_ratio` | 0.75 (paper default) | Almothana (variation) |
| Initialisation | both baseline and method **from scratch** (`INIT=None`, ε from 1.0) | Marwan |
| Steps per run | **2,000,000** environment steps, the same for every run. Benchmark and run plan: [docs/compute_budget.md](docs/compute_budget.md). ε reaches 0.05 after about 300k steps (15% of the budget), so the ε schedule is unchanged. | Marwan |
| Seeds | 3, the same for baseline, method and ablation | Alqaseem |
| Other hyperparameters (γ, lr, batch, buffer, sync, ε) | identical to the baseline | Marwan |
| Training / validation / held-out levels | **TBD** | Almothana / Alqaseem |
