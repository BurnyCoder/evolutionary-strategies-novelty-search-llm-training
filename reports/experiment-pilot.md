# pilot experiment

Libor "Burny" Burian · Hypercurious Lab · burian.lib@gmail.com · 2026-12-06

The historical scorer accepted one complete answer block even when an extra delimiter appeared. Applying the balanced-tag reading to the saved training responses changes 9 novelty-arm and 11 control-arm rewards in this training stage (generations 1–19), including 0 changes to fixed-probe novelty eligibility. On the saved final outputs the balanced-tag difference is +0.000 percentage points (paired 95% interval -0.244 to +0.244). The novelty checkpoint alone solved 3 problems and the control alone solved 3. The post-hoc two-sided exact McNemar p-value is 1. Both decoding paths inherit a repetition penalty of 1.1. The measured checkpoints reflect the historical rewards. The outcomes of training with balanced tags are unknown. [Independent scientific audit and row-level evidence](https://github.com/BurnyCoder/evolutionary-strategies-novelty-search-llm-training/blob/main/reports/reviews/scientific-audit-2026-11-26.md). [Independent review, 2026-12-05](https://github.com/BurnyCoder/evolutionary-strategies-novelty-search-llm-training/blob/main/reports/reviews/neurips-review-2026-12-05.md). [Independent CPU audit, 2026-12-06](https://github.com/BurnyCoder/evolutionary-strategies-novelty-search-llm-training/blob/main/reports/reviews/independent-audit-2026-12-06.md). [Immutable raw measurements](https://huggingface.co/datasets/BurnyCoder/novelty-es-pilot-artifacts/tree/949e2dcb385bc2b7088c40444ef879b76596317d). [Pinned decoding defaults](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct/blob/7ae557604adf67be50417f59c2c2f167def9a775/generation_config.json).

Accuracy columns use one greedy response per problem. Hard is the five-number split. pass@1, pass@8 and sampled diversity ([Chen et al., 2021](https://arxiv.org/abs/2107.03374)) always use the fixed original-test subset, not a separate benchmark. Probes are training examples. Training tokens are committed-candidate tokens; stored evaluation tokens cover persisted evaluation rows. Phase wall hours include checkpointing and overhead, not isolated GPU compute-hour measurements. MiniLM receives complete response strings but truncates at its [pinned 256 WordPiece-token limit](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/blob/1110a243fdf4706b3f48f1d95db1a4f5529b4d41/sentence_bert_config.json). The historical verifier accepts restricted [Python expression syntax](https://docs.python.org/3.12/reference/expressions.html), either bare or in one complete answer block. It can ignore surrounding prose and extra unmatched delimiters. Problem uncertainty conditional on one training seed; excludes seed variability.

The directional improvement hypothesis was not supported in this seed: main accuracy did not exceed reward-only ES. The paired interval includes zero, so this does not establish a performance difference.

Paired difference: 0.000 percentage points; 95% interval [-0.244, 0.244]; 2048 paired test problems.

Problem uncertainty conditional on one training seed; excludes seed variability.

Both trained checkpoints score higher than the original model on this set. That contrast mixes arithmetic gains with learning the short answer format, since the original often reaches the token cap. The main-versus-control comparison is the registered test of added novelty, but with one seed pair and the small applied novelty term measured in the dose check it cannot settle whether novelty helps. Both also produce more legal expressions on the three/four-number test problems. Legality alone does not mean the target was reached. Both have lower expression validity on the five-number hard problems than the original model, so the validity improvement does not transfer uniformly.

Percentile bootstrap intervals can collapse at observed boundaries or when paired outcomes are identical. A zero-width interval does not prove zero population error or equivalence on unseen problems.

| Condition | Test greedy accuracy | 95% interval | Hard greedy accuracy | Original-test pass@1 | Original-test pass@8 | Status |
| --- | --- | --- | --- | --- | --- | --- |
| original | 0.29% | 0.10% - 0.54% | 0.10% | 0.12% | 0.89% | complete |
| main | 1.12% | 0.68% - 1.61% | 0.00% | 0.27% | 2.06% | complete |
| reward_only | 1.12% | 0.68% - 1.61% | 0.10% | 0.22% | 1.67% | complete |

original: greedy problems test 2048/2048, hard 1024/1024, probes 16/16; sampled complete problems 256/256. main: greedy problems test 2048/2048, hard 1024/1024, probes 16/16; sampled complete problems 256/256. reward_only: greedy problems test 2048/2048, hard 1024/1024, probes 16/16; sampled complete problems 256/256.

| Comparison | Difference (pp) | Paired 95% interval (pp) | Problems |
| --- | --- | --- | --- |
| Main - reward-only (primary) | 0.000 | [-0.244, 0.244] | 2048 |
| main - original (secondary) | 0.830 | [0.438, 1.270] | 2048 |
| reward_only - original (secondary) | 0.830 | [0.391, 1.270] | 2048 |

All comparisons other than the final main-minus-control primary endpoint are descriptive secondary estimates with unadjusted intervals. Paired intervals use percentile problem bootstrapping ([bootstrap](https://en.wikipedia.org/wiki/Bootstrapping_%28statistics%29)); post-hoc paired sensitivity uses an exact two-sided McNemar test ([McNemar, 1947](https://doi.org/10.1007/BF02295996); [Fay & Lumbard, 2021](https://pmc.ncbi.nlm.nih.gov/articles/PMC9447366/)). Plain-language and technical definitions appear in the [README glossary](../README.md#glossary).

![Accuracy](figures/accuracy.png)

![Training](figures/training.png)

## Probe performance, validity and resources

| Condition | Training-probe accuracy | Test validity | Hard validity | Cumulative train tokens | Stored eval tokens | Phase wall hours |
| --- | --- | --- | --- | --- | --- | --- |
| original | 0.00% | 29.30% | 10.64% | 0 | 385121 | 0.000 |
| main | 0.00% | 76.12% | 2.05% | 798675 | 217202 | 1.688 |
| reward_only | 0.00% | 79.79% | 3.52% | 814802 | 229510 | 1.662 |

Train tokens count only candidates in committed generations; evaluation tokens count persisted evaluation responses. Calibration, validation, interrupted batches and replay costs are excluded from those columns. Training hours include phase overhead and checkpointing. Probes are training examples, not held-out data.

## Novelty intervention diagnostic

Descriptive diagnostic: compare the main arm's Z(Q) + 1.0 N with Z(Q) on its recorded populations. The control computes novelty but applies coefficient zero, so its novelty-induced weight changes are zero. This local comparison does not simulate the counterfactual training trajectory. main: positive novelty in 15 of 570 candidates (of which 1 had tiny < 1e-5 float32 cosine rounding residue from identical normalized embeddings); changed update weights in 9 of 19 generations (14 candidate weights). reward_only: positive novelty in 13 of 570 candidates; changed update weights in 0 of 19 generations (0 candidate weights). Post-hoc dose check: the novelty term supplied on average 0.18% (maximum 1.16%) of the norm of each applied main-arm coefficient vector, and the largest per-candidate bonus was 0.0625 in z-score units. A share of 20% of the novelty term's norm was common to all candidates; unlike a history-only bonus (where that common mean carries 1/N of the expected update), within-generation sibling comparisons couple candidates so its expectation does not reduce to 1/N, while the uncentered mean still adds perturbation variance. Both arms use the same perturbation seeds, so coefficient cosines approximate update-direction cosines. The arms' coefficients first differ at generation 2; their cosine is 0.86 at generation 19 and 0.92 for the cumulative displacement. The direct novelty norm ‖γN‖ is 1.0% of the main-minus-control coefficient difference norm ‖W_main − W_control‖; the remaining discrepancy reflects diverging task z-scores once the trajectories separated. Almost all of the coefficient difference therefore comes from the arms' diverging task scores. One seed pair cannot tell whether that divergence reflects a systematic novelty effect or seed-specific trajectory variability.

See [analysis notes](analysis-notes.md) for when these descriptive checks were added. Shared-seed coefficient geometry follows high-dimensional Gaussian near-orthogonality ([Vershynin, *High-Dimensional Probability*, 1st ed., Thm. 3.1.1 & Remark 3.2.5](https://www.math.uci.edu/~rvershyn/papers/HDP-book/HDP-1.pdf)). The dose and divergence decomposition was added by the [2026-12-05 review](https://github.com/BurnyCoder/evolutionary-strategies-novelty-search-llm-training/blob/main/reports/reviews/neurips-review-2026-12-05.md) and audited in the [2026-12-06 independent CPU audit](reviews/independent-audit-2026-12-06.md).

![Dose and divergence](figures/dynamics.png)

## Answer forms (post hoc)

Post-hoc answer-form check on the test set: 1 of 23 correct main answers and 1 of 23 correct control answers use only subtraction, as do 14 of 1536 and 10 of 1611 legal but wrong answers. Exhaustive search finds a subtraction-only solution for 714 of 2048 problems. Accuracy on those problems is 0.28% for main and 0.28% for control; on the rest it is 1.57% and 1.57%. The original model reached the token cap on 529 of 2048 responses; the trained arms on 0 and 0.

![Pipeline](figures/architecture.png)

## Within-problem expression diversity

| Condition | Test greedy correct structures | Original-test sampled problems | Mean correct structures / original-test sampled problem |
| --- | --- | --- | --- |
| original | 6 | 256 | 0.0156 |
| main | 23 | 256 | 0.0391 |
| reward_only | 23 | 256 | 0.0312 |

Greedy structure counts equal successful problems, since each problem has one response. Sampled diversity counts distinct correct canonical ASTs within each problem, then averages over complete sampled groups, including zeros. This is syntactic diversity; algebraically equivalent expressions may count separately.

## Method and scope

See the [preregistration](preregistration.md), [configuration](../configs/pilot.json), [data hashes](../data/manifest.json), [literature audit](../docs/literature.md), [source correspondence](../docs/source-conformance.md), [publication receipt](publication.json), and [publication audit](publication-audit.json). This is an adaptation of [ExTra](https://arxiv.org/abs/2606.24994) and [ES at Scale](https://arxiv.org/abs/2509.24372), not a reproduction; the reward-only control is motivated by [Beyond the Best Guess](https://arxiv.org/abs/2608.12679) alongside earlier control-domain novelty-seeking ES ([Conti et al., 2017](https://arxiv.org/abs/1712.06560)). The synthetic arithmetic task departs from classical Countdown ([Hutton](https://people.cs.nott.ac.uk/pszgmh/countdown.pdf)). Base models: [Qwen2.5-0.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct) and [all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2). The archive gate uses exact correctness; positive legality reward is insufficient. Validation does not choose the final checkpoint. Amendment A replaces combined-reward ranks with population-z-scored task reward plus post-normalization novelty. It was published after calibration and partial original-model evaluation, before either trained condition. The run records describe both pilot arms as starting from original pretrained weights with the amended rule from generation one; generation-zero tensors were not retained. Optimizer replay (2026-12-05): re-applying every recorded coefficient vector with its recorded perturbation seeds to the pinned base weights reproduced 4 of 4 saved final FP32 masters of the two studies, and 2 of 2 intermediate checkpoints, bit for bit; all 6 negative controls (one-ULP change to one initial element, swapped arm coefficients, wrong perturbation seed) failed to match. Generation-zero equality with the pinned weights is therefore inferred from the end states, not observed in a saved snapshot. The replay checks weights only; the historical embedding and archive trajectory remains unavailable. ([replay record](reviews/optimizer-replay-2026-12-05.json))

Qwen/Qwen2.5-0.5B-Instruct: 24 layers, width 896, 14 query heads and 2 key/value heads; 494,032,768 unique parameter elements in 290 tensors. Architecture comes from the exported config; counts come from its safetensors headers. Initialization is checked separately by the optimizer replay.

## Recorded measurements

All values below come from persisted outcomes. Missing conditions remain missing. Population training accuracy is distinct from unperturbed master validation and held-out evaluation accuracy.

```json
{
  "methods": {
    "original": {
      "training_complete": true,
      "evaluation_seconds": 3060.1390517000036,
      "complete": true,
      "test": {
        "n": 2048,
        "expected": 2048,
        "complete": true,
        "accuracy": 0.0029296875,
        "interval": [
          0.0009765625,
          0.00537109375
        ],
        "validity": 0.29296875,
        "reward": 0.03193359375,
        "generated_tokens": 95929,
        "truncated": 529,
        "correct_expression_structures": 6
      },
      "hard": {
        "n": 1024,
        "expected": 1024,
        "complete": true,
        "accuracy": 0.0009765625,
        "interval": [
          0.0,
          0.0029296875
        ],
        "validity": 0.1064453125,
        "reward": 0.0115234375,
        "generated_tokens": 59320,
        "truncated": 333,
        "correct_expression_structures": 1
      },
      "probes": {
        "n": 16,
        "expected": 16,
        "complete": true,
        "accuracy": 0.0,
        "interval": [
          0.0,
          0.0
        ],
        "validity": 0.25,
        "reward": 0.025,
        "generated_tokens": 823,
        "truncated": 5,
        "correct_expression_structures": 0
      },
      "sampled": {
        "complete_problems": 256,
        "expected": 256,
        "generated_tokens": 229049,
        "partial_problems": 0,
        "pass1": 0.001220703125,
        "pass8": 0.008854166666666666,
        "mean_unique_correct_structures": 0.015625
      },
      "training": {},
      "templates": {
        "test": {
          "responses": 2048,
          "correct": 6,
          "legal_wrong": 594,
          "correct_subtraction_only": 0,
          "legal_wrong_subtraction_only": 0,
          "bare_valid": 454,
          "truncated": 529,
          "legality_reward_share": 0.908256880733945,
          "subtraction_solvable_problems": 714,
          "accuracy_subtraction_solvable": 0.0028011204481792717,
          "accuracy_not_subtraction_solvable": 0.0029985007496251873
        }
      },
      "training_observations": {
        "responses": 0,
        "generated_tokens": 0,
        "truncated": 0,
        "weight_diagnostic": {
          "generations_observed": 0,
          "candidates_observed": 0,
          "candidates_positive_novelty": 0,
          "candidates_tiny_positive_novelty": 0,
          "generations_positive_novelty": 0,
          "generations_weight_changed": 0,
          "candidates_weight_changed": 0,
          "largest_absolute_weight_change": 0.0
        },
        "treatment_strength": {
          "generations_observed": 0,
          "flat_quality_generations": 0,
          "generations_with_update": 0,
          "max_bonus": 0.0,
          "max_recorded_weight_error": null,
          "share_by_generation": [],
          "mean_share": null,
          "max_share": null,
          "min_cosine_to_task_only": null,
          "common_share_of_bonus": null
        }
      },
      "added_training_observations": {
        "generations": 0,
        "responses": 0,
        "generated_tokens": 0,
        "truncated": 0,
        "weight_diagnostic": {
          "generations_observed": 0,
          "candidates_observed": 0,
          "candidates_positive_novelty": 0,
          "candidates_tiny_positive_novelty": 0,
          "generations_positive_novelty": 0,
          "generations_weight_changed": 0,
          "candidates_weight_changed": 0,
          "largest_absolute_weight_change": 0.0
        },
        "treatment_strength": {
          "generations_observed": 0,
          "flat_quality_generations": 0,
          "generations_with_update": 0,
          "max_bonus": 0.0,
          "max_recorded_weight_error": null,
          "share_by_generation": [],
          "mean_share": null,
          "max_share": null,
          "min_cosine_to_task_only": null,
          "common_share_of_bonus": null
        }
      },
      "training_seconds": 0.0
    },
    "main": {
      "training_complete": true,
      "evaluation_seconds": 1940.7667252999672,
      "complete": true,
      "test": {
        "n": 2048,
        "expected": 2048,
        "complete": true,
        "accuracy": 0.01123046875,
        "interval": [
          0.0068359375,
          0.01611328125
        ],
        "validity": 0.76123046875,
        "reward": 0.08623046875,
        "generated_tokens": 41525,
        "truncated": 0,
        "correct_expression_structures": 23
      },
      "hard": {
        "n": 1024,
        "expected": 1024,
        "complete": true,
        "accuracy": 0.0,
        "interval": [
          0.0,
          0.0
        ],
        "validity": 0.0205078125,
        "reward": 0.00205078125,
        "generated_tokens": 23091,
        "truncated": 0,
        "correct_expression_structures": 0
      },
      "probes": {
        "n": 16,
        "expected": 16,
        "complete": true,
        "accuracy": 0.0,
        "interval": [
          0.0,
          0.0
        ],
        "validity": 0.875,
        "reward": 0.08750000000000001,
        "generated_tokens": 306,
        "truncated": 0,
        "correct_expression_structures": 0
      },
      "sampled": {
        "complete_problems": 256,
        "expected": 256,
        "generated_tokens": 152280,
        "partial_problems": 0,
        "pass1": 0.002685546875,
        "pass8": 0.020572916666666666,
        "mean_unique_correct_structures": 0.0390625
      },
      "training": {
        "generation": 19,
        "generations": 19,
        "complete": true,
        "generated_tokens": 798675,
        "responses": 27360
      },
      "templates": {
        "test": {
          "responses": 2048,
          "correct": 23,
          "legal_wrong": 1536,
          "correct_subtraction_only": 1,
          "legal_wrong_subtraction_only": 14,
          "bare_valid": 66,
          "truncated": 0,
          "legality_reward_share": 0.869762174405436,
          "subtraction_solvable_problems": 714,
          "accuracy_subtraction_solvable": 0.0028011204481792717,
          "accuracy_not_subtraction_solvable": 0.015742128935532233
        }
      },
      "training_observations": {
        "responses": 27360,
        "generated_tokens": 798675,
        "truncated": 1999,
        "weight_diagnostic": {
          "generations_observed": 19,
          "candidates_observed": 570,
          "candidates_positive_novelty": 15,
          "candidates_tiny_positive_novelty": 1,
          "generations_positive_novelty": 10,
          "generations_weight_changed": 9,
          "candidates_weight_changed": 14,
          "largest_absolute_weight_change": 0.0625
        },
        "treatment_strength": {
          "generations_observed": 19,
          "flat_quality_generations": 0,
          "generations_with_update": 19,
          "max_bonus": 0.0625,
          "max_recorded_weight_error": 0.0,
          "share_by_generation": [
            0.0,
            0.0004194595751220419,
            0.011560199669742244,
            0.0,
            0.011389091445766634,
            0.002840775467340124,
            0.0,
            0.0,
            0.002823301972644177,
            0.0,
            0.0,
            0.00025411025887382867,
            0.0,
            0.0,
            0.0037737124527911256,
            0.0,
            0.0009739501890719351,
            0.0010157386506934741,
            0.0
          ],
          "mean_share": 0.0018447547201076622,
          "max_share": 0.011560199669742244,
          "min_cosine_to_task_only": 0.9999368486130511,
          "common_share_of_bonus": 0.20157585185666743
        }
      },
      "added_training_observations": {
        "generations": 19,
        "responses": 27360,
        "generated_tokens": 798675,
        "truncated": 1999,
        "weight_diagnostic": {
          "generations_observed": 19,
          "candidates_observed": 570,
          "candidates_positive_novelty": 15,
          "candidates_tiny_positive_novelty": 1,
          "generations_positive_novelty": 10,
          "generations_weight_changed": 9,
          "candidates_weight_changed": 14,
          "largest_absolute_weight_change": 0.0625
        },
        "treatment_strength": {
          "generations_observed": 19,
          "flat_quality_generations": 0,
          "generations_with_update": 19,
          "max_bonus": 0.0625,
          "max_recorded_weight_error": 0.0,
          "share_by_generation": [
            0.0,
            0.0004194595751220419,
            0.011560199669742244,
            0.0,
            0.011389091445766634,
            0.002840775467340124,
            0.0,
            0.0,
            0.002823301972644177,
            0.0,
            0.0,
            0.00025411025887382867,
            0.0,
            0.0,
            0.0037737124527911256,
            0.0,
            0.0009739501890719351,
            0.0010157386506934741,
            0.0
          ],
          "mean_share": 0.0018447547201076622,
          "max_share": 0.011560199669742244,
          "min_cosine_to_task_only": 0.9999368486130511,
          "common_share_of_bonus": 0.20157585185666743
        }
      },
      "training_seconds": 6078.265563964844
    },
    "reward_only": {
      "training_complete": true,
      "evaluation_seconds": 1949.0018551001413,
      "complete": true,
      "test": {
        "n": 2048,
        "expected": 2048,
        "complete": true,
        "accuracy": 0.01123046875,
        "interval": [
          0.0068359375,
          0.01611328125
        ],
        "validity": 0.7978515625,
        "reward": 0.08989257812500001,
        "generated_tokens": 42464,
        "truncated": 0,
        "correct_expression_structures": 23
      },
      "hard": {
        "n": 1024,
        "expected": 1024,
        "complete": true,
        "accuracy": 0.0009765625,
        "interval": [
          0.0,
          0.0029296875
        ],
        "validity": 0.03515625,
        "reward": 0.00439453125,
        "generated_tokens": 23582,
        "truncated": 0,
        "correct_expression_structures": 1
      },
      "probes": {
        "n": 16,
        "expected": 16,
        "complete": true,
        "accuracy": 0.0,
        "interval": [
          0.0,
          0.0
        ],
        "validity": 0.8125,
        "reward": 0.08125000000000002,
        "generated_tokens": 316,
        "truncated": 0,
        "correct_expression_structures": 0
      },
      "sampled": {
        "complete_problems": 256,
        "expected": 256,
        "generated_tokens": 163148,
        "partial_problems": 0,
        "pass1": 0.002197265625,
        "pass8": 0.016666666666666666,
        "mean_unique_correct_structures": 0.03125
      },
      "training": {
        "generation": 19,
        "generations": 19,
        "complete": true,
        "generated_tokens": 814802,
        "responses": 27360
      },
      "templates": {
        "test": {
          "responses": 2048,
          "correct": 23,
          "legal_wrong": 1611,
          "correct_subtraction_only": 1,
          "legal_wrong_subtraction_only": 10,
          "bare_valid": 10,
          "truncated": 0,
          "legality_reward_share": 0.8750678978815861,
          "subtraction_solvable_problems": 714,
          "accuracy_subtraction_solvable": 0.0028011204481792717,
          "accuracy_not_subtraction_solvable": 0.015742128935532233
        }
      },
      "training_observations": {
        "responses": 27360,
        "generated_tokens": 814802,
        "truncated": 2093,
        "weight_diagnostic": {
          "generations_observed": 19,
          "candidates_observed": 570,
          "candidates_positive_novelty": 13,
          "candidates_tiny_positive_novelty": 0,
          "generations_positive_novelty": 9,
          "generations_weight_changed": 0,
          "candidates_weight_changed": 0,
          "largest_absolute_weight_change": 0.0
        },
        "treatment_strength": {
          "generations_observed": 19,
          "flat_quality_generations": 0,
          "generations_with_update": 19,
          "max_bonus": 0.0,
          "max_recorded_weight_error": 0.0,
          "share_by_generation": [
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0
          ],
          "mean_share": 0.0,
          "max_share": 0.0,
          "min_cosine_to_task_only": 0.9999999999999999,
          "common_share_of_bonus": null
        }
      },
      "added_training_observations": {
        "generations": 19,
        "responses": 27360,
        "generated_tokens": 814802,
        "truncated": 2093,
        "weight_diagnostic": {
          "generations_observed": 19,
          "candidates_observed": 570,
          "candidates_positive_novelty": 13,
          "candidates_tiny_positive_novelty": 0,
          "generations_positive_novelty": 9,
          "generations_weight_changed": 0,
          "candidates_weight_changed": 0,
          "largest_absolute_weight_change": 0.0
        },
        "treatment_strength": {
          "generations_observed": 19,
          "flat_quality_generations": 0,
          "generations_with_update": 19,
          "max_bonus": 0.0,
          "max_recorded_weight_error": 0.0,
          "share_by_generation": [
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0
          ],
          "mean_share": 0.0,
          "max_share": 0.0,
          "min_cosine_to_task_only": 0.9999999999999999,
          "common_share_of_bonus": null
        }
      },
      "training_seconds": 5984.517926454544
    }
  },
  "elapsed_seconds": 20151.339267730713,
  "calibration": {
    "generations": 19,
    "estimated_generation_seconds": 676.9900205400081,
    "candidate_seconds": [
      22.129881900000328,
      4.769208300000173,
      4.601129599999695
    ],
    "update_seconds": 1.6471234999989974,
    "checkpoint_seconds": 5.704658999999083,
    "validation_seconds": 28.708905200001027,
    "batch_size": 16,
    "frozen_at": 1794023906.2766497
  },
  "logged_generation_work": [
    {
      "condition": "calibration",
      "phase": "calibration",
      "responses": 144,
      "generated_tokens": 4602
    },
    {
      "condition": "calibration",
      "phase": "calibration_validation",
      "responses": 64,
      "generated_tokens": 3018
    },
    {
      "condition": "calibration",
      "phase": "calibration_warmup",
      "responses": 16,
      "generated_tokens": 985
    },
    {
      "condition": "main",
      "phase": "evaluation",
      "responses": 7184,
      "generated_tokens": 217202
    },
    {
      "condition": "main",
      "phase": "train",
      "responses": 27360,
      "generated_tokens": 798675
    },
    {
      "condition": "main",
      "phase": "validation",
      "responses": 256,
      "generated_tokens": 5151
    },
    {
      "condition": "original",
      "phase": "evaluation",
      "responses": 7200,
      "generated_tokens": 385831
    },
    {
      "condition": "reward_only",
      "phase": "evaluation",
      "responses": 7184,
      "generated_tokens": 229510
    },
    {
      "condition": "reward_only",
      "phase": "train",
      "responses": 27360,
      "generated_tokens": 814802
    },
    {
      "condition": "reward_only",
      "phase": "validation",
      "responses": 256,
      "generated_tokens": 5142
    }
  ]
}
```

## Failures, deviations and learnings

```json
{
  "failures": [
    {
      "time": 1794026144.5639172,
      "phase": "calibration",
      "exception": "PermissionError",
      "message": "[WinError 5] Access is denied: 'artifacts\\\\pilot\\\\original\\\\evaluation.json.tmp' -> 'artifacts\\\\pilot\\\\original\\\\evaluation.json'"
    }
  ],
  "protocol_amendments": [
    {
      "id": "A",
      "applied_at": 1794027075.1466103,
      "phase_before": "calibration",
      "registration_revision": "158becd",
      "implementation_revision": "9f8d30ef0103e3532ebefeafe7f55b8f8d163a80",
      "reason": "User-requested source alignment before either trained condition; ExTra post-normalization addition and ES at Scale population z-scores",
      "initialization": "Both arms start from original pretrained weights; no prior training checkpoints exist",
      "original_model_evaluation_already_observed": true,
      "changes": {
        "novelty_weight": {
          "before": 0.25,
          "after": 1.0
        },
        "weighting": {
          "before": null,
          "after": "zscore_task_plus_novelty_v1"
        }
      },
      "absolute_deadline": 1794067007.1504683
    }
  ],
  "execution_repairs": [
    {
      "time": 1794026373.4031878,
      "revision": "4cbc4db74b77570c4b66793a544e7f02dda0287b",
      "change": "Bounded retry for Windows atomic replacement locks; no numerical training changes",
      "resume_from": "last committed original-model evaluation batch",
      "absolute_deadline": 1794067007.1504683
    }
  ],
  "recovery_audit": {},
  "historical_audit_fields_note": "Excluded from this reanalysis. See the immutable original releases for historical assertions.",
  "initial_code_revision": "ddcd928c1392fa2eb5beaff5b7b6f192dfa04817",
  "training_code_revision": "9f8d30ef0103e3532ebefeafe7f55b8f8d163a80"
}
```

ExTra's pinned memory helper does not itself filter embedding insertion by correctness (see [source correspondence](../docs/source-conformance.md)). Explicit Boolean masking and separate score/append operations implement the intended experiment. FP32 master reconstruction avoids repeated BF16 perturbation subtraction. Tests exercise interrupted candidate replay, archive RNG restoration, deadline preservation and exact arithmetic. Study-specific learnings and deviations: a transient Windows `WinError 5` access lock during original-model sampled evaluation prompted a bounded atomic-replacement retry repair (`runtime.py`), while preserving the failed snapshot for replay verification ([analysis notes](analysis-notes.md)). Calibration finished 0.495 s past its phase boundary, and final Hub checkpoint uploads overran the final-phase allocation by 1492.9 s ([publication audit](publication-audit.json)) while staying inside the absolute deadline. Averaging novelty across 16 fixed probes kept the applied novelty norm to 0.18% of each main update on average (1 of 15 positive-novelty candidates had < 1e-5 float32 cosine rounding residue). Hyperparameters (`N=30`, `σ=0.001`, `α=0.0005`, `γ=1.0`, `memory=6`) follow [ES at Scale Appendix A.1](https://arxiv.org/html/2509.24372v3) and [ExTra Table 7](https://arxiv.org/html/2606.24994v1) as preregistered defaults, not claimed optima. Further training requires reviewing this pilot and preregistering follow-up studies.

## Limitations

One seed; synthetic arithmetic; embedding-proxy and probe-overfitting risks; no general-language benchmark; descriptive secondary analyses. Bootstrap intervals omit seed variability. CPU tests, reporting, audits and backups overlapped training, so timing is not an isolated systems benchmark.
