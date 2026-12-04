# HL-Gauss on Super Mario: speaker notes

## 1. Stop regressing on Super Mario

Fares opens. One sentence: instead of regressing Q-values with a Huber loss, we predict a distribution over value bins and train with cross-entropy against a Gaussian placed on the target (the dashed line). We implemented it on the course's Double DQN and compared it with that same DQN as the baseline.

## 2. Learn Q-values by classification, not regression

Fares. Walk left to right. The only new parts are steps 3 and 4: the network still picks actions by Q, and Q is just the expected value of the predicted distribution. Two-hot is the same idea but puts the target on only the two neighbouring bins, without smoothing; that is our ablation.

## 3. The Mario challenge it targets: learning values from wild rewards

Fares. HL-Gauss is about how the value function is learned, so it targets value-learning problems, not exploration. Mario's unclipped reward is the clearest fit: returns run from about −49 to 577, and a single flag transition gives an error 50 times larger than a normal step. The claim we can test most directly within our budget is C1, faster learning than regression.

## 4. What we changed for Mario

Fares. The comparison is fair because only the output layer (512 to 8 actions × 101 bins) and the loss differ. The chart shows a cost of the method we did not expect: a uniform prediction means Q starts at the middle of the range, so early targets are very optimistic. It washes out in the first few percent of training, and starting Q near 0 instead did not help (slide 14).

## 5. A matched baseline: same loop, only the loss differs

Marwan. Stress the fairness: one shared settings block. Single games are noisy (seed 0's final model clears only 1 stage, but its last-10 average matches seed 1's), so we compare averages, not single games.

## 6. Same budget for every run: 2M environment steps

Marwan. On the GPU the classification head costs almost nothing (206 vs 214 steps/s per run with 3 at once). On the CPU one update is about 17% slower. Why 2M: it fit all 12 main runs in about 9 hours on one GPU, with room for a rerun.

## 7. Three ways we measure an agent

Alqaseem. The emulator is deterministic, so a greedy agent replays the same game; that is why the held-out protocol adds 10 games with 5% random actions. We also checked each run's evaluation log to confirm world 2 was never reached in training.

## 8. The baseline pulls ahead after ~0.9M steps

Alqaseem. Everyone clears 1-1 by about 400k steps. Then the Huber baseline keeps improving, reaching 1-3 more and more often, while HL-Gauss stays around 1.2 to 1.4 and two-hot and sigma 0.25 plateau at about one stage.

## 9. Scoreboard: baseline > HL-Gauss > σ 0.25 ≈ two-hot

Alqaseem. Read the order aloud, then the robustness point: the ordering repeated in two independent sets of runs on different machines. Be honest about the gap: in Marwan's runs it is larger than the seed spread, in our replication of the baseline it is smaller (1.47 vs 1.30, one seed at 1.1). Over all 6 baseline seeds it is 1.60 vs 1.30.

## 10. One claim fails, one holds, one partly holds

Alqaseem. C1 is the paper's headline result and the one that fails here. C2 is the cleanest positive result: two independent sets of two-hot runs, both clearly below HL-Gauss.

## 11. Why regression still wins here

Alqaseem. These are hypotheses, not tested causes. The paper itself is inconsistent about deterministic dynamics (section 5.2.1 vs the Figure 15 caption), which is worth mentioning if asked.

## 12. Remove the Gaussian smoothing: two-hot

Abdulaziz. Two-hot puts the target's mass on only the two bins next to y, so the expectation is exact but nothing is smoothed. Removing the smoothing loses about a third of the progress, the paper's claim C2.

## 13. A narrower Gaussian: σ/ς = 0.25 instead of 0.75

Almothana. The paper claims a wide range of σ/ς works (C4). Here 0.25 is much worse than 0.75: the order is 0.75 > 0.25 > two-hot, so how much the target is smoothed matters more than the paper suggests.

## 14. We saw Q start at 253, so we started it near 0: no gain

Fares. An untrained categorical network predicts a nearly uniform distribution, so its Q is the middle of the range, 253, while real returns are mostly under 150. We set the output bias to the log of the HL-Gauss target for 0, so the untrained net predicts 0. It fixes the Q-values (left) but not the learning (right): marginally ahead in the first 500k steps, slightly behind at the end, both within noise. This rules out one of our explanations for why regression wins.

## 15. Held-out stage 2-1: no agent clears it

Alqaseem. The agents learned world 1, not Mario in general: the per-stage evaluation agrees, with x-distance on worlds 2-8 about a third of world 1's for every method. Marwan's baseline and two-hot runs, plus our replications. Compare the right panel: the greedy game is one game per seed, and one seed in each baseline set stands still at x = 40. With random actions, HL-Gauss gets furthest on average and the baseline is no better than the others.

## 16. Takeaways

Whoever closes. End on the honest result: the method works and its key ingredient is confirmed, but the paper's headline claim does not transfer to this budget and network. That is a finding, not a failure.
