# All experiments

Each study below is regenerated from its own raw records. Probes are training data; sampled pass@k always uses the original test subset.

## pilot

The directional improvement hypothesis was not supported in this seed: main accuracy did not exceed reward-only ES. The paired interval includes zero, so this does not establish a performance difference.

| Condition | Test greedy accuracy | 95% interval | Hard greedy accuracy | Original-test pass@1 | Original-test pass@8 | Status |
| --- | --- | --- | --- | --- | --- | --- |
| original | 0.29% | 0.10% - 0.54% | 0.10% | 0.12% | 0.89% | complete |
| main | 1.12% | 0.68% - 1.61% | 0.00% | 0.27% | 2.06% | complete |
| reward_only | 1.12% | 0.68% - 1.61% | 0.10% | 0.22% | 1.67% | complete |

Both trained checkpoints score higher than the original model on this set. That contrast mixes arithmetic gains with learning the short answer format, since the original often reaches the token cap. The main-versus-control comparison is the registered test of added novelty, but with one seed pair and the small applied novelty term measured below it cannot settle whether novelty helps. Both also produce more legal expressions on the three/four-number test problems. Legality alone does not mean the target was reached. Both have lower expression validity on the five-number test problems than the original model, so the validity improvement does not transfer uniformly.

Post-hoc dose check: the novelty term supplied on average 0.18% (maximum 1.16%) of the norm of each applied main-arm coefficient vector, and the largest per-candidate bonus was 0.0625 in z-score units. A share of 20% of the novelty term's norm was common to all candidates; in ES that shared part carries only 1/N of the novelty term's expected update and otherwise adds variance. Both arms use the same perturbation seeds, so coefficient cosines approximate update-direction cosines. The arms' coefficients first differ at generation 2; their cosine is 0.86 at generation 19 and 0.92 for the cumulative displacement. The direct novelty term is 1.0% of the main-minus-control coefficient difference; the rest comes from different task scores once the trajectories separated. Almost all of the coefficient difference therefore comes from the arms' diverging task scores. One seed pair cannot tell whether that divergence reflects a systematic novelty effect or seed-specific trajectory variability. [Review](https://github.com/BurnyCoder/evolutionary-strategies-novelty-search-llm-training/blob/main/reports/reviews/neurips-review-2026-12-05.md).

Post-hoc answer-form check on the test set: 1 of 23 correct main answers and 1 of 23 correct control answers use only subtraction, as do 14 of 1536 and 10 of 1611 legal but wrong answers. Exhaustive search finds a subtraction-only solution for 714 of 2048 problems. Accuracy on those problems is 0.28% for main and 0.28% for control; on the rest it is 1.57% and 1.57%. The original model reached the token cap on 529 of 2048 responses; the trained arms on 0 and 0. [Review](https://github.com/BurnyCoder/evolutionary-strategies-novelty-search-llm-training/blob/main/reports/reviews/neurips-review-2026-12-05.md).

[Full report](experiment-pilot.md).

The historical scorer accepted one complete answer block even when an extra delimiter appeared. Applying the balanced-tag reading to the saved training responses changes 9 novelty-arm and 11 control-arm rewards in this training stage, including 0 changes to fixed-probe novelty eligibility. On the saved final outputs the balanced-tag difference is +0.000 percentage points (paired 95% interval -0.244 to +0.244). The novelty checkpoint alone solved 3 problems and the control alone solved 3. The post-hoc two-sided exact McNemar p-value is 1. Both decoding paths inherit a repetition penalty of 1.1. The measured checkpoints reflect the historical rewards. The outcomes of training with balanced tags are unknown. [Audit](https://github.com/BurnyCoder/evolutionary-strategies-novelty-search-llm-training/blob/main/reports/reviews/scientific-audit-2026-11-26.md).

## continuation-seed0-gen100

The directional improvement hypothesis was not supported in this seed: main accuracy did not exceed reward-only ES. The paired interval includes zero, so this does not establish a performance difference.

| Condition | Fresh greedy accuracy | 95% interval | Hard greedy accuracy | Original-test pass@1 | Original-test pass@8 | Status |
| --- | --- | --- | --- | --- | --- | --- |
| original | 0.24% | 0.05% - 0.49% | 0.10% | 0.12% | 0.89% | complete |
| main | 7.37% | 6.25% - 8.50% | 0.39% | 2.27% | 10.66% | complete |
| reward_only | 7.71% | 6.54% - 8.89% | 0.88% | 2.47% | 11.95% | complete |

Both arms improved over their earlier checkpoints when evaluated on the same fresh problems. Both trained checkpoints score higher than the original model on this set. That contrast mixes arithmetic gains with learning the short answer format, since the original often reaches the token cap. The main-versus-control comparison is the registered test of added novelty, but with one seed pair and the small applied novelty term measured below it cannot settle whether novelty helps. Both also produce more legal expressions on the three/four-number test problems. Legality alone does not mean the target was reached.

Post-hoc dose check: the novelty term supplied on average 0.28% (maximum 1.32%) of the norm of each applied main-arm coefficient vector, and the largest per-candidate bonus was 0.0625 in z-score units. A share of 27% of the novelty term's norm was common to all candidates; in ES that shared part carries only 1/N of the novelty term's expected update and otherwise adds variance. Both arms use the same perturbation seeds, so coefficient cosines approximate update-direction cosines. The arms' coefficients first differ at generation 2; their cosine is 0.32 at generation 100 and 0.61 for the cumulative displacement. The direct novelty term is 0.5% of the main-minus-control coefficient difference; the rest comes from different task scores once the trajectories separated. Almost all of the coefficient difference therefore comes from the arms' diverging task scores. One seed pair cannot tell whether that divergence reflects a systematic novelty effect or seed-specific trajectory variability. [Review](https://github.com/BurnyCoder/evolutionary-strategies-novelty-search-llm-training/blob/main/reports/reviews/neurips-review-2026-12-05.md).

Post-hoc answer-form check on the fresh set: 144 of 151 correct main answers and 150 of 158 correct control answers use only subtraction, as do 1389 of 1810 and 1550 of 1805 legal but wrong answers. Exhaustive search finds a subtraction-only solution for 759 of 2048 problems. Accuracy on those problems is 19.50% for main and 20.69% for control; on the rest it is 0.23% and 0.08%. On problems without a subtraction-only solution, the change from each arm's generation-19 checkpoint was main -1.40 pp [-2.17, -0.70]; reward_only -1.86 pp [-2.64, -1.16] (exploratory paired intervals). The original model reached the token cap on 531 of 2048 responses; the trained arms on 0 and 0. [Review](https://github.com/BurnyCoder/evolutionary-strategies-novelty-search-llm-training/blob/main/reports/reviews/neurips-review-2026-12-05.md).

[Full report](experiment-continuation-seed0-gen100.md).

The historical scorer accepted one complete answer block even when an extra delimiter appeared. Applying the balanced-tag reading to the saved training responses changes 39 novelty-arm and 37 control-arm rewards in this training stage, including 1 changes to fixed-probe novelty eligibility. On the saved final outputs the balanced-tag difference is -0.342 percentage points (paired 95% interval -1.025 to +0.342). The novelty checkpoint alone solved 21 problems and the control alone solved 28. The post-hoc two-sided exact McNemar p-value is 0.3916. Both decoding paths inherit a repetition penalty of 1.1. The measured checkpoints reflect the historical rewards. The outcomes of training with balanced tags are unknown. [Audit](https://github.com/BurnyCoder/evolutionary-strategies-novelty-search-llm-training/blob/main/reports/reviews/scientific-audit-2026-11-26.md).

ES evaluates random parameter perturbations and weights their update by measured reward. Main adds correct-response novelty; control uses task reward alone. The original pretrained checkpoint is frozen. Both trained arms use the same rotating training problems and fixed probes. There are no executed scratch, random-search or archive-ablation studies in this release.

[Method and architecture](../README.md). [Scientific evidence and limitations](reviews/scientific-audit-2026-11-26.md).
