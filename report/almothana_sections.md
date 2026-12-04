# Report section by Almothana: Value range and variation (σ/ς = 0.25)



## Variation: a narrower Gaussian, σ/ς = 0.25 instead of 0.75

### Mario Setting
 HL-Gauss needs a fixed range `[v_min, v_max]` so we can assign bins. The paper used atari's fixed ranges as `[-10, 10]` Since mario is not fixed we needed to measure by running a random action model and a pretrained one on over 100K steps to find out the ranges of bins we'd put.
re

| How Mario plays | Min  | Max |
|---|---|---|
| Random action model | −49.2  | 115.3 |
| `pretrained.pt` with $\epsilon= 0.05$   | −47.3 |  576.8 |

We chose `[-60, 660]` with 101 bins (7.1 each). Then during the training we found at most 0.007% of returns fell outside the range.



### Training and Hyperparameter
All training start in the first world stage 1-1 and it goes on. it never got past 1-3.

σ is the one new hyperparameter HL-Gauss adds besides the range. The paper claims that a wide range of σ/ς works and always beats two-hot. We test the narrow end, σ/ς = 0.25, against the paper's default 0.75. Everything else is unchanged.


- σ/ς = 0.75 spreads the mass over 4 bins.
- σ/ς = 0.25 puts it on 2 bins , very similar to two-hot.



 3 seeds × 2M steps from scratch. Run by Almothana on an RTX 5070 under WSL2 (286 min), and again independently by Fares on an RTX 4070 SUPER.

### Results


| Run | Last 10 games | All 40 games | Games reaching 1-3 (of 120) |
|---|---|---|---|
| σ/ς = 0.75  | 1.30 | 1.05 | 18 |
| σ/ς = 0.25 (Almothana) | 0.97  | 0.88 | 3 |
| σ/ς = 0.25 (Fares) | 1.00  | 0.84 | 2 |
| Two-hot ablation, for reference | 0.87–0.90 | 0.80–0.85 | 0 |

The narrower gaussian lost about 0.3 against the wider one but it's still above two-hot by 0.1 
