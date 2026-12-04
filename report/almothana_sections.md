# Report section by Almothana: Value range and variation (σ/ς = 0.25)

## Variation: a narrower Gaussian, σ/ς = 0.25 instead of 0.75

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
