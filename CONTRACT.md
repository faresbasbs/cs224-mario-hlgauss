# HL-Gauss DDQN: equations sheet and interface contract (Day 1 freeze)

Paper: Farebrother et al., *Stop Regressing: Training Value Functions via Classification for Scalable Deep RL*,
ICML 2024. Owner of this document: Fares (core method).

> Status: DRAFT. Values marked **TBD** are frozen at kickoff. The equations were checked on Fri 27 Nov
> against the paper (arXiv 2403.03950): §3.1, Eqs. 3.2–3.3, and the reference code in Appendix A.

## 1. Equations

**Bins.** `m` equal-width bins over `[v_min, v_max]`:

- bin width `ς = (v_max − v_min) / m`
- edges `z_i = v_min + i·ς`, for `i = 0..m`
- centres `c_i = z_i + ς/2`, for `i = 0..m−1`

This matches the paper's reference code (Appendix A): `m + 1` edges from `linspace(v_min, v_max, m + 1)`, with
centres at the midpoints.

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

  with `σ = σ_ratio · ς`. The paper sets `σ/ς = 0.75` by default (§3.1), which spreads the mass over about 6
  bins. The denominator renormalises to the mass inside `[v_min, v_max]`, as `z = cdf[-1] − cdf[0]` does in
  the paper's code.

  **Our deviation:** the paper's code does not clip `y`. If `y` falls far outside the range, both numerator
  and denominator go to 0 and the result is NaN. We therefore **clip `y` to `[v_min, v_max]` first**. The
  report should mention this, and `clip_frac` tells us how often it happens.
- *Two-hot* (ablation / off-switch; paper Eq. 3.2): clip `y` to `[c_0, c_{m−1}]` and split its mass between
  the two neighbouring centres, so that `Σ p̂_i c_i = y` exactly.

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

- Values of `y` outside `[v_min, v_max]` must not produce NaN. Clip `y` first (see §1), so their mass goes to
  the edge bins.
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
| `v_min`, `v_max` | **`[-60, 660]`**, confirmed by the measured discounted returns (γ = 0.9) on Mon 30 Nov: measured `[-49, 577]` (see §4). | Almothana |
| `num_bins` | 101. The paper's Atari runs use 51 bins on `[-10, 10]` (Table B.2). Our range is about 36× wider, so 51 bins would be about 14 wide, roughly one step's maximum reward. 101 bins give a width of about 7. | Fares / Almothana |
| `sigma_ratio` | 0.75 (paper default) | Almothana (variation) |
| Initialisation | both baseline and method **from scratch** (`INIT=None`, ε from 1.0) | Marwan |
| Steps per run | **2,000,000** environment steps, the same for every run. Benchmark and run plan: [docs/compute_budget.md](docs/compute_budget.md). ε reaches 0.05 after about 300k steps (15% of the budget), so the ε schedule is unchanged. | Marwan |
| Seeds | 3, the same for baseline, method and ablation | Alqaseem |
| Other hyperparameters (γ, lr, batch, buffer, sync, ε) | identical to the baseline | Marwan |
| Training / validation / held-out levels | **TBD** | Almothana / Alqaseem |

## 4. Value range: reward code and measured returns

Measured by Almothana on Mon 30 Nov with `measure_returns.py` (output in `results/value_range.txt`).

**Reward per step** (`nes_py/fastmario.py` and `nes_py/course_episode.pxi`)

- Each frame gives `dx + dt − 25·[dying]` (`dx`: progress, 0 if `|dx| > 5`; `dt`: clock change, at most 0). A step
  adds up 4 frames and is **not clipped to [-15, 15]**: measured −31 to +12, and a death costs up to −31.
- Training adds **+500** when a stage is cleared (measured flag steps: 500 to 514) and **−15** when the stall kill
  ends the episode (15 steps without progress).

**Measured returns** (γ = 0.9, 100k steps each, same environment as training, a lost life ends the return)

| How Mario plays | Min | Median | Max | Outside `[-60, 660]` |
|---|---|---|---|---|
| Random actions (like the start of training) | −49.2 | 39.5 | 115.3 | 0% |
| `pretrained.pt` with 5% random actions (like the end of training) | −47.3 | 114.7 | 576.8 | 0% |

**Decision: keep `[-60, 660]`.** Every measured return fits. The top is set by the flags: a step just before a flag
is worth at most about 514 + 0.9 · 140 ≈ 640, because away from flags returns stay below about 140. The bottom
is set by deaths, which end the return.

**To watch:** returns above 140 only happen in the steps just before a flag (4.8% of steps). A flag-step target
can go above 660 if the network overestimates the next state early in training; it is clipped (§1), and
`clip_frac` shows how often.
