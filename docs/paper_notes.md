# Paper notes: Stop Regressing (Farebrother et al., ICML 2024)

Source: arXiv 2403.03950 (HTML version), read on Fri 27 Nov. Section, table and figure numbers refer to that
version. These notes are for the report (§1 and §6) and for Alqaseem's claims tests.

## Method in one paragraph

Value-based deep RL normally trains Q(s, a) by regressing onto a bootstrapped target with MSE or Huber loss.
The paper instead:
1. Represents each Q-value as a categorical distribution over fixed bins.
2. Turns the scalar target into a target distribution.
3. Trains with cross-entropy.

It compares three ways of building the target distribution (§3.1):
- **Two-Hot** (Eq. 3.2): mass on the two neighbouring bins. It represents the target exactly but is not smoothed.
- **HL-Gauss** (Eq. 3.3): the probability mass of N(target, σ²) in each bin.
- **C51**: a distributional RL baseline.

The recommended knob is σ/ς, the Gaussian width relative to the bin width, with a default of 0.75.

## Reference settings (Atari DQN, Appendix B.1)

| Item | Paper |
|---|---|
| Base agent | DQN + Adam (Dopamine), Nature CNN |
| Bins / range | 51 bins on [-10, 10] (Table B.2) |
| σ/ς | 0.75 (Table B.3) |
| γ, n-step | 0.99, 1 |
| Learning rate (classification) | 2.5e-4, Adam ε 3.125e-4 |
| Batch, replay | 32, 1M |
| Target update | every 8,000 agent steps |
| Update frequency | every 4 environment steps |
| Budget | 200M frames, 60 games, 5 seeds |
| Sticky actions | 0.25 |

**Our main differences:**
- γ = 0.9 (course default)
- learning on every step
- a much smaller budget
- 101 bins on about [-60, 660]
- deterministic game, no sticky actions
- life loss treated as terminal

## Claims we can test

| # | Paper claim | Where | Our test |
|---|---|---|---|
| C1 | HL-Gauss beats MSE/regression for DQN online. It is better in about 3/4 of the 60 games, and at least 10% better in half of them. | Fig. 4, Fig. C.2 | Full method vs. Huber baseline, same budget, 3 seeds |
| C2 | HL-Gauss beats Two-Hot. In their online runs, Two-Hot even underperforms MSE. | Fig. 4 caption | Ablation: `--projection two_hot` |
| C3 | Cross-entropy is the key ingredient: softmax + MSE gives no gain. | §5.1.1, Figs. 11–12 | Optional: compare the expected-Q regression variant |
| C4 | A wide range of σ/ς beats Two-Hot; the best σ/ς does not depend on the number of bins. | §5.1.2, Fig. 13 | Almothana's σ/ς variation (e.g. 0.25 / 0.75 / 2.0) |
| C5 | Classification is more robust to noisy targets and rewards; HL-Gauss degrades more slowly than MSE. | §5.2.1, Fig. 14 | Optional: add reward noise |
| C6 | Classification copes better with non-stationary targets. | §5.2.3, Figs. 17–18 | Indirect: Mario's targets shift as the agent reaches new stages |

## Limitations and inconsistencies worth citing

- HL-Gauss adds hyperparameters: σ, bin width and range (§3.1).
- The authors say cross-entropy alone does not fully solve the problems it targets (§7).
- **Inconsistency in the paper:** for stochastic vs. deterministic dynamics, the text (§5.2.1) and the
  Figure 15 caption disagree about when HL-Gauss beats MSE. Mario is deterministic, so this matters for
  C1. Good material for "claims vs. reality".
- What happens to targets outside [v_min, v_max] is not discussed. The reference code does not clip (see
  CONTRACT.md §1 for our fix).
- No single-task Atari IQM number is given in the text, only in figures.
- The evidence for the non-stationarity claim comes from a synthetic task and offline SARSA.
