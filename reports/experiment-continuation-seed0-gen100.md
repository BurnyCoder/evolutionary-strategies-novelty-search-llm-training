# continuation-seed0-gen100 experiment

Libor "Burny" Burian · Hypercurious Lab · burian.lib@gmail.com · 2026-12-06

This follow-up continues each arm's own generation-19 FP32 checkpoint to a fixed target of 100 generations. The protocol specifies carrying over the archive, RNGs and global schedules. The intended training intervention was duration. The original pilot was already observed and published. The new primary endpoint is the fresh 2048-problem set, excluding all earlier number multisets. The original test is secondary. Parent checkpoints receive fresh-only evaluation after continuation training, so the change contrast pairs four outcomes per problem. The earlier execution was interrupted after main generation 100 and control generation 31, with 19 candidates saved in the next control population. Its deadline (2026-11-08T18:50:55.807504+00:00) expired during the outage; that attempt remains incomplete. The separately registered recovery grants at most 10 hours, including 7 for unfinished control training and 3 for final work, capped by the original whole-week deadline. This amends the pretrained-stage allocation and may displace later studies. The main checkpoint is reused unchanged. The initially rewritten recovery checkpoint was subsequently overwritten. Its complete initialization state cannot now be verified. Training hours add the recorded phase intervals before and after restart; the offline gap is excluded from these intervals, but remains part of the expired attempt's wall-clock history. Model-execution elapsed time refers to the recovery clock. The earlier execution allowance was not met, regardless of recovery completion. Parent deadlines remain immutable. No stopping or checkpoint selection depends on interim accuracy. The original pretrained baseline's older outcomes are reused with their source hash; its fresh outcomes were evaluated in the continuation. This is a single-seed, pilot-motivated follow-up, not a test of seed robustness.

| Condition | Parent fresh accuracy | Final fresh accuracy | Added generations | Added train tokens | Added train hours |
| --- | --- | --- | --- | --- | --- |
| main | 1.17% | 7.37% | 81 | 2322597 | 5.060 |
| reward_only | 1.27% | 7.71% | 81 | 2434805 | 5.138 |

The historical scorer accepted one complete answer block even when an extra delimiter appeared. Applying the balanced-tag reading to the saved training responses changes 39 novelty-arm and 37 control-arm rewards in this training stage (added generations 20–100), including 1 change to fixed-probe novelty eligibility (0 in the novelty arm, 1 in the control arm where γ = 0). On the saved final outputs the balanced-tag difference is -0.342 percentage points (paired 95% interval -1.025 to +0.342). The novelty checkpoint alone solved 21 problems and the control alone solved 28. The post-hoc two-sided exact McNemar p-value is 0.3916. Both decoding paths inherit a repetition penalty of 1.1. The measured checkpoints reflect the historical rewards. The outcomes of training with balanced tags are unknown. [Independent scientific audit and row-level evidence](https://github.com/BurnyCoder/evolutionary-strategies-novelty-search-llm-training/blob/main/reports/reviews/scientific-audit-2026-11-26.md). [Independent review, 2026-12-05](https://github.com/BurnyCoder/evolutionary-strategies-novelty-search-llm-training/blob/main/reports/reviews/neurips-review-2026-12-05.md). [Independent CPU audit, 2026-12-06](https://github.com/BurnyCoder/evolutionary-strategies-novelty-search-llm-training/blob/main/reports/reviews/independent-audit-2026-12-06.md). [Immutable raw measurements](https://huggingface.co/datasets/BurnyCoder/novelty-es-continuation-seed0-gen100-artifacts/tree/64ca85166e198f2e064f51b70f2228228d65e814). [Pinned decoding defaults](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct/blob/7ae557604adf67be50417f59c2c2f167def9a775/generation_config.json).

Accuracy columns use one greedy response per problem. Hard is the five-number split. pass@1, pass@8 and sampled diversity ([Chen et al., 2021](https://arxiv.org/abs/2107.03374)) always use the fixed original-test subset, including in this continuation. Probes are training examples. Stored evaluation tokens include reused original-model outcomes; parent fresh evaluations are separate from the three-condition diagnostic table. Training tokens are cumulative committed-candidate tokens. Phase wall hours include overhead; for the continuation they cover added work only, and control time excludes offline downtime and the unknown unlogged outage tail. These are not GPU compute-hour measurements. MiniLM receives complete response strings but truncates at its [pinned 256 WordPiece-token limit](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/blob/1110a243fdf4706b3f48f1d95db1a4f5529b4d41/sentence_bert_config.json). The historical verifier accepts restricted [Python expression syntax](https://docs.python.org/3.12/reference/expressions.html), either bare or in one complete answer block. It can ignore surrounding prose and extra unmatched delimiters. Problem uncertainty conditional on one training seed; excludes seed variability.

The directional improvement hypothesis was not supported in this seed: main accuracy did not exceed reward-only ES. The paired interval includes zero, so this does not establish a performance difference.

Paired difference: -0.342 percentage points; 95% interval [-1.025, 0.342]; 2048 paired fresh problems.

Problem uncertainty conditional on one training seed; excludes seed variability.

Both arms improved over their earlier checkpoints when evaluated on the same fresh problems. Both trained checkpoints score higher than the original model on this set. That contrast mixes arithmetic gains with learning the short answer format, since the original often reaches the token cap. The main-versus-control comparison is the registered test of added novelty, but with one seed pair and the small applied novelty term measured in the dose check it cannot settle whether novelty helps. Both also produce more legal expressions on the three/four-number fresh problems. Legality alone does not mean the target was reached. Both also increase expression validity on the five-number hard problems, though hard exact accuracy stays below 1%.

Percentile bootstrap intervals can collapse at observed boundaries or when paired outcomes are identical. A zero-width interval does not prove zero population error or equivalence on unseen problems.

| Condition | Fresh greedy accuracy | 95% interval | Hard greedy accuracy | Original-test pass@1 | Original-test pass@8 | Status |
| --- | --- | --- | --- | --- | --- | --- |
| original | 0.24% | 0.05% - 0.49% | 0.10% | 0.12% | 0.89% | complete |
| main | 7.37% | 6.25% - 8.50% | 0.39% | 2.27% | 10.66% | complete |
| reward_only | 7.71% | 6.54% - 8.89% | 0.88% | 2.47% | 11.95% | complete |

original: greedy problems fresh 2048/2048, test 2048/2048, hard 1024/1024, probes 16/16; sampled complete problems 256/256. main: greedy problems fresh 2048/2048, test 2048/2048, hard 1024/1024, probes 16/16; sampled complete problems 256/256. reward_only: greedy problems fresh 2048/2048, test 2048/2048, hard 1024/1024, probes 16/16; sampled complete problems 256/256.

| Comparison | Difference (pp) | Paired 95% interval (pp) | Problems |
| --- | --- | --- | --- |
| Main - reward-only (primary) | -0.342 | [-1.025, 0.342] | 2048 |
| main - original (secondary) | 7.129 | [5.957, 8.301] | 2048 |
| reward_only - original (secondary) | 7.471 | [6.299, 8.691] | 2048 |
| main: final - parent (secondary) | 6.201 | [4.932, 7.422] | 2048 |
| reward_only: final - parent (secondary) | 6.445 | [5.176, 7.715] | 2048 |
| Difference in changes (secondary) | -0.244 | [-0.977, 0.488] | 2048 |
| Old-test main - control (secondary) | -0.586 | [-1.172, -0.049] | 2048 |

All comparisons other than the final main-minus-control primary endpoint are descriptive secondary estimates with unadjusted intervals. Paired intervals use percentile problem bootstrapping ([bootstrap](https://en.wikipedia.org/wiki/Bootstrapping_%28statistics%29)); post-hoc paired sensitivity uses an exact two-sided McNemar test ([McNemar, 1947](https://doi.org/10.1007/BF02295996); [Fay & Lumbard, 2021](https://pmc.ncbi.nlm.nih.gov/articles/PMC9447366/)). Plain-language and technical definitions appear in the [README glossary](../README.md#glossary).

![Accuracy](figures/continuation-seed0-gen100/accuracy.png)

![Training](figures/continuation-seed0-gen100/training.png)

## Probe performance, validity and resources

| Condition | Training-probe accuracy | Fresh validity | Hard validity | Cumulative train tokens | Stored eval tokens | Phase wall hours |
| --- | --- | --- | --- | --- | --- | --- |
| original | 0.00% | 29.74% | 10.64% | 0 | 481714 | 0.000 |
| main | 18.75% | 95.75% | 72.56% | 3121272 | 202961 | 5.060 |
| reward_only | 18.75% | 95.85% | 76.46% | 3249607 | 198224 | 5.138 |

Train tokens count only candidates in committed generations; evaluation tokens count persisted evaluation responses. Calibration, validation, interrupted batches and replay costs are excluded from those columns. Training hours include phase overhead and checkpointing. Training tokens in this diagnostic table are cumulative, whereas training hours and the earlier added-token column cover this continuation only. The original model's older evaluation outcomes and token counts are reused from the pinned parent release. Probes are training examples, not held-out data.

## Novelty intervention diagnostic

Descriptive diagnostic: compare the main arm's Z(Q) + 1.0 N with Z(Q) on its recorded populations. The control computes novelty but applies coefficient zero, so its novelty-induced weight changes are zero. This local comparison does not simulate the counterfactual training trajectory. main: positive novelty in 225 of 3000 candidates (of which 53 had tiny < 1e-5 float32 cosine rounding residue from identical normalized embeddings); changed update weights in 79 of 100 generations (182 candidate weights). reward_only: positive novelty in 306 of 3000 candidates (of which 58 had tiny < 1e-5 float32 cosine rounding residue from identical normalized embeddings); changed update weights in 0 of 100 generations (0 candidate weights). Post-hoc dose check: the novelty term supplied on average 0.28% (maximum 1.32%) of the norm of each applied main-arm coefficient vector, and the largest per-candidate bonus was 0.0625 in z-score units. A share of 27% of the novelty term's norm was common to all candidates; unlike a history-only bonus (where that common mean carries 1/N of the expected update), within-generation sibling comparisons couple candidates so its expectation does not reduce to 1/N, while the uncentered mean still adds perturbation variance. Both arms use the same perturbation seeds, so coefficient cosines approximate update-direction cosines. The arms' coefficients first differ at generation 2; their cosine is 0.32 at generation 100 and 0.61 for the cumulative displacement. The direct novelty norm ‖γN‖ is 0.5% of the main-minus-control coefficient difference norm ‖W_main − W_control‖; the remaining discrepancy reflects diverging task z-scores once the trajectories separated. Almost all of the coefficient difference therefore comes from the arms' diverging task scores. One seed pair cannot tell whether that divergence reflects a systematic novelty effect or seed-specific trajectory variability.

See [continuation interpretation](analysis-notes-continuation.md) and [pilot analysis notes](analysis-notes.md) for when these descriptive checks were added. Shared-seed coefficient geometry follows high-dimensional Gaussian near-orthogonality ([Vershynin, *High-Dimensional Probability*, 1st ed., Thm. 3.1.1 & Remark 3.2.5](https://www.math.uci.edu/~rvershyn/papers/HDP-book/HDP-1.pdf)). The dose and divergence decomposition was added by the [2026-12-05 review](https://github.com/BurnyCoder/evolutionary-strategies-novelty-search-llm-training/blob/main/reports/reviews/neurips-review-2026-12-05.md) and audited in the [2026-12-06 independent CPU audit](reviews/independent-audit-2026-12-06.md).

![Dose and divergence](figures/continuation-seed0-gen100/dynamics.png)

## Answer forms (post hoc)

Post-hoc answer-form check on the fresh set: 144 of 151 correct main answers and 150 of 158 correct control answers use only subtraction, as do 1389 of 1810 and 1550 of 1805 legal but wrong answers. Exhaustive search finds a subtraction-only solution for 759 of 2048 problems. Accuracy on those problems is 19.50% for main and 20.69% for control; on the rest it is 0.23% and 0.08%. On problems without a subtraction-only solution, the change from each arm's generation-19 checkpoint was main -1.40 pp [-2.17, -0.70]; reward_only -1.86 pp [-2.64, -1.16] (exploratory paired intervals). The original model reached the token cap on 531 of 2048 responses; the trained arms on 0 and 0.

![Pipeline](figures/continuation-seed0-gen100/architecture.png)

## Within-problem expression diversity

| Condition | Fresh greedy correct structures | Original-test sampled problems | Mean correct structures / original-test sampled problem |
| --- | --- | --- | --- |
| original | 5 | 256 | 0.0156 |
| main | 151 | 256 | 0.1992 |
| reward_only | 158 | 256 | 0.2188 |

Greedy structure counts equal successful problems, since each problem has one response. Sampled diversity counts distinct correct canonical ASTs within each problem, then averages over complete sampled groups, including zeros. This is syntactic diversity; algebraically equivalent expressions may count separately.

## Method and scope

See the [preregistration](preregistration-recovery.md), [configuration](../configs/continuation-recovery.json), [data hashes](../data/manifest.json), [literature audit](../docs/literature.md), [source correspondence](../docs/source-conformance.md), [publication receipt](publication-continuation-seed0-gen100.json), and [publication audit](publication-audit-continuation-seed0-gen100.json). Also see the [initial continuation registration](preregistration-continuation.md), [initial continuation config](../configs/continuation.json), [fresh data hashes](../data/continuation/manifest.json), and [interrupted attempt record](experiment-continuation-interrupted.md). This is an adaptation of [ExTra](https://arxiv.org/abs/2606.24994) and [ES at Scale](https://arxiv.org/abs/2509.24372), not a reproduction; the reward-only control is motivated by [Beyond the Best Guess](https://arxiv.org/abs/2608.12679) alongside earlier control-domain novelty-seeking ES ([Conti et al., 2017](https://arxiv.org/abs/1712.06560)). The synthetic arithmetic task departs from classical Countdown ([Hutton](https://people.cs.nott.ac.uk/pszgmh/countdown.pdf)). Base models: [Qwen2.5-0.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct) and [all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2). The archive gate uses exact correctness; positive legality reward is insufficient. Validation does not choose the final checkpoint. Amendment A replaces combined-reward ranks with population-z-scored task reward plus post-normalization novelty. It was published after calibration and partial original-model evaluation, before either trained condition. The run records describe both pilot arms as starting from original pretrained weights with the amended rule from generation one; generation-zero tensors were not retained. Optimizer replay (2026-12-05): re-applying every recorded coefficient vector with its recorded perturbation seeds to the pinned base weights reproduced 4 of 4 saved final FP32 masters of the two studies, and 2 of 2 intermediate checkpoints, bit for bit; all 6 negative controls (one-ULP change to one initial element, swapped arm coefficients, wrong perturbation seed) failed to match. Generation-zero equality with the pinned weights is therefore inferred from the end states, not observed in a saved snapshot. The replay checks weights only; the historical embedding and archive trajectory remains unavailable. ([replay record](reviews/optimizer-replay-2026-12-05.json))

Qwen/Qwen2.5-0.5B-Instruct: 24 layers, width 896, 14 query heads and 2 key/value heads; 494,032,768 unique parameter elements in 290 tensors. Architecture comes from the exported config; counts come from its safetensors headers. Initialization is checked separately by the optimizer replay.

## Recorded measurements

All values below come from persisted outcomes. Missing conditions remain missing. Population training accuracy is distinct from unperturbed master validation and held-out evaluation accuracy.

```json
{
  "methods": {
    "original": {
      "training_complete": true,
      "evaluation_seconds": 921.3584784999912,
      "complete": true,
      "fresh": {
        "n": 2048,
        "expected": 2048,
        "complete": true,
        "accuracy": 0.00244140625,
        "interval": [
          0.00048828125,
          0.0048828125
        ],
        "validity": 0.29736328125,
        "reward": 0.031933593749999996,
        "generated_tokens": 96593,
        "truncated": 531,
        "correct_expression_structures": 5
      },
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
        "fresh": {
          "responses": 2048,
          "correct": 5,
          "legal_wrong": 604,
          "correct_subtraction_only": 0,
          "legal_wrong_subtraction_only": 0,
          "bare_valid": 476,
          "truncated": 531,
          "legality_reward_share": 0.9235474006116208,
          "subtraction_solvable_problems": 759,
          "accuracy_subtraction_solvable": 0.0,
          "accuracy_not_subtraction_solvable": 0.003878975950349108
        },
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
      "evaluation_seconds": 1475.9445502000417,
      "complete": true,
      "fresh": {
        "n": 2048,
        "expected": 2048,
        "complete": true,
        "accuracy": 0.07373046875,
        "interval": [
          0.0625,
          0.0849609375
        ],
        "validity": 0.95751953125,
        "reward": 0.162109375,
        "generated_tokens": 37878,
        "truncated": 0,
        "correct_expression_structures": 151
      },
      "test": {
        "n": 2048,
        "expected": 2048,
        "complete": true,
        "accuracy": 0.06591796875,
        "interval": [
          0.05565185546875001,
          0.07666015625
        ],
        "validity": 0.95947265625,
        "reward": 0.15527343750000003,
        "generated_tokens": 37938,
        "truncated": 0,
        "correct_expression_structures": 135
      },
      "hard": {
        "n": 1024,
        "expected": 1024,
        "complete": true,
        "accuracy": 0.00390625,
        "interval": [
          0.0009765625,
          0.0078125
        ],
        "validity": 0.7255859375,
        "reward": 0.07607421875,
        "generated_tokens": 24438,
        "truncated": 0,
        "correct_expression_structures": 4
      },
      "probes": {
        "n": 16,
        "expected": 16,
        "complete": true,
        "accuracy": 0.1875,
        "interval": [
          0.0,
          0.375
        ],
        "validity": 0.9375,
        "reward": 0.2625,
        "generated_tokens": 272,
        "truncated": 0,
        "correct_expression_structures": 3
      },
      "sampled": {
        "complete_problems": 256,
        "expected": 256,
        "generated_tokens": 102435,
        "partial_problems": 0,
        "pass1": 0.022705078125,
        "pass8": 0.10664214257964258,
        "mean_unique_correct_structures": 0.19921875
      },
      "training": {
        "generation": 100,
        "generations": 100,
        "complete": true,
        "generated_tokens": 3121272,
        "responses": 144000
      },
      "templates": {
        "fresh": {
          "responses": 2048,
          "correct": 151,
          "legal_wrong": 1810,
          "correct_subtraction_only": 144,
          "legal_wrong_subtraction_only": 1389,
          "bare_valid": 0,
          "truncated": 0,
          "legality_reward_share": 0.5451807228915663,
          "subtraction_solvable_problems": 759,
          "accuracy_subtraction_solvable": 0.19499341238471674,
          "accuracy_not_subtraction_solvable": 0.0023273855702094647
        },
        "test": {
          "responses": 2048,
          "correct": 135,
          "legal_wrong": 1830,
          "correct_subtraction_only": 133,
          "legal_wrong_subtraction_only": 1388,
          "bare_valid": 0,
          "truncated": 0,
          "legality_reward_share": 0.5754716981132075,
          "subtraction_solvable_problems": 714,
          "accuracy_subtraction_solvable": 0.1876750700280112,
          "accuracy_not_subtraction_solvable": 0.0007496251874062968
        }
      },
      "training_observations": {
        "responses": 144000,
        "generated_tokens": 3121272,
        "truncated": 2632,
        "weight_diagnostic": {
          "generations_observed": 100,
          "candidates_observed": 3000,
          "candidates_positive_novelty": 225,
          "candidates_tiny_positive_novelty": 53,
          "generations_positive_novelty": 82,
          "generations_weight_changed": 79,
          "candidates_weight_changed": 182,
          "largest_absolute_weight_change": 0.0625
        },
        "treatment_strength": {
          "generations_observed": 100,
          "flat_quality_generations": 0,
          "generations_with_update": 100,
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
            0.0,
            0.00324006717764262,
            0.0014850278212397258,
            0.0,
            0.012106087099305917,
            0.005028156373530621,
            0.0002540779950387983,
            0.011347397074897923,
            0.0008698469593619786,
            0.00021675326235836447,
            0.0033586338761535106,
            0.00034776273798227083,
            0.005286045100664781,
            0.004326273665676447,
            0.003945567246246532,
            0.004421134903314354,
            0.003326731488152936,
            0.0037634533802577658,
            0.0032717053743355736,
            0.0006015946350276956,
            0.005034360815907201,
            0.00551087781429093,
            0.00499208016068747,
            0.0035788333358803773,
            0.0,
            0.005749676397987056,
            0.003936053955762687,
            0.007984801751588114,
            0.008022066215116995,
            0.007134553048941907,
            0.011726168618064643,
            0.0049538727718170545,
            0.0031748676244286412,
            0.01324711213696795,
            0.006355698220756836,
            0.004006437789495256,
            0.0,
            0.004467664005594038,
            0.0028232161109589416,
            0.0030032810623182794,
            0.003063141990756075,
            0.0032050318105591993,
            0.0037580295803706066,
            0.002798057787017093,
            0.0002541088061121684,
            0.0011686325820842493,
            0.002843710189314273,
            0.00041473398242926243,
            0.002483424930258298,
            0.005663623192125079,
            0.0028434789642719635,
            0.0,
            0.0030446291443023926,
            0.0012354376050671934,
            0.002838905360096345,
            0.0011682203925797259,
            0.0057775141804383605,
            0.0005507908327055022,
            0.0011782199511955723,
            0.0,
            0.0049057540024941395,
            0.005013692793213203,
            0.0014371518987779915,
            0.0005885357336443556,
            0.0,
            0.0012358844104900142,
            0.0,
            0.003437226602830243,
            0.0,
            0.0023602396538953494,
            0.0011675506005476243,
            2.0404266118717325e-09,
            0.001631141454811894,
            0.0011676324903759265,
            0.0019316753629460238,
            0.0011400257981504264,
            0.0,
            0.0011671393631259475,
            5.577307163073379e-05,
            0.0,
            2.7205691593356472e-09,
            0.0
          ],
          "mean_share": 0.0027947739696941075,
          "max_share": 0.01324711213696795,
          "min_cosine_to_task_only": 0.9999128185798889,
          "common_share_of_bonus": 0.26671509062935933
        }
      },
      "added_training_observations": {
        "generations": 81,
        "responses": 116640,
        "generated_tokens": 2322597,
        "truncated": 633,
        "weight_diagnostic": {
          "generations_observed": 81,
          "candidates_observed": 2430,
          "candidates_positive_novelty": 210,
          "candidates_tiny_positive_novelty": 52,
          "generations_positive_novelty": 72,
          "generations_weight_changed": 70,
          "candidates_weight_changed": 168,
          "largest_absolute_weight_change": 0.0625
        },
        "treatment_strength": {
          "generations_observed": 81,
          "flat_quality_generations": 0,
          "generations_with_update": 81,
          "max_bonus": 0.0625,
          "max_recorded_weight_error": 0.0,
          "share_by_generation": [
            0.00324006717764262,
            0.0014850278212397258,
            0.0,
            0.012106087099305917,
            0.005028156373530621,
            0.0002540779950387983,
            0.011347397074897923,
            0.0008698469593619786,
            0.00021675326235836447,
            0.0033586338761535106,
            0.00034776273798227083,
            0.005286045100664781,
            0.004326273665676447,
            0.003945567246246532,
            0.004421134903314354,
            0.003326731488152936,
            0.0037634533802577658,
            0.0032717053743355736,
            0.0006015946350276956,
            0.005034360815907201,
            0.00551087781429093,
            0.00499208016068747,
            0.0035788333358803773,
            0.0,
            0.005749676397987056,
            0.003936053955762687,
            0.007984801751588114,
            0.008022066215116995,
            0.007134553048941907,
            0.011726168618064643,
            0.0049538727718170545,
            0.0031748676244286412,
            0.01324711213696795,
            0.006355698220756836,
            0.004006437789495256,
            0.0,
            0.004467664005594038,
            0.0028232161109589416,
            0.0030032810623182794,
            0.003063141990756075,
            0.0032050318105591993,
            0.0037580295803706066,
            0.002798057787017093,
            0.0002541088061121684,
            0.0011686325820842493,
            0.002843710189314273,
            0.00041473398242926243,
            0.002483424930258298,
            0.005663623192125079,
            0.0028434789642719635,
            0.0,
            0.0030446291443023926,
            0.0012354376050671934,
            0.002838905360096345,
            0.0011682203925797259,
            0.0057775141804383605,
            0.0005507908327055022,
            0.0011782199511955723,
            0.0,
            0.0049057540024941395,
            0.005013692793213203,
            0.0014371518987779915,
            0.0005885357336443556,
            0.0,
            0.0012358844104900142,
            0.0,
            0.003437226602830243,
            0.0,
            0.0023602396538953494,
            0.0011675506005476243,
            2.0404266118717325e-09,
            0.001631141454811894,
            0.0011676324903759265,
            0.0019316753629460238,
            0.0011400257981504264,
            0.0,
            0.0011671393631259475,
            5.577307163073379e-05,
            0.0,
            2.7205691593356472e-09,
            0.0
          ],
          "mean_share": 0.0030176179912020395,
          "max_share": 0.01324711213696795,
          "min_cosine_to_task_only": 0.9999128185798889,
          "common_share_of_bonus": 0.27824199649489184
        }
      },
      "training_seconds": 18217.73824429512
    },
    "reward_only": {
      "training_complete": true,
      "evaluation_seconds": 1425.0720548000572,
      "complete": true,
      "fresh": {
        "n": 2048,
        "expected": 2048,
        "complete": true,
        "accuracy": 0.0771484375,
        "interval": [
          0.0654296875,
          0.0888671875
        ],
        "validity": 0.95849609375,
        "reward": 0.165283203125,
        "generated_tokens": 37659,
        "truncated": 0,
        "correct_expression_structures": 158
      },
      "test": {
        "n": 2048,
        "expected": 2048,
        "complete": true,
        "accuracy": 0.07177734375,
        "interval": [
          0.06103515625,
          0.08349609375
        ],
        "validity": 0.96484375,
        "reward": 0.16108398437500004,
        "generated_tokens": 37793,
        "truncated": 0,
        "correct_expression_structures": 147
      },
      "hard": {
        "n": 1024,
        "expected": 1024,
        "complete": true,
        "accuracy": 0.0087890625,
        "interval": [
          0.00390625,
          0.0146484375
        ],
        "validity": 0.7646484375,
        "reward": 0.08437499999999999,
        "generated_tokens": 24653,
        "truncated": 0,
        "correct_expression_structures": 9
      },
      "probes": {
        "n": 16,
        "expected": 16,
        "complete": true,
        "accuracy": 0.1875,
        "interval": [
          0.0,
          0.375
        ],
        "validity": 1.0,
        "reward": 0.26875000000000004,
        "generated_tokens": 276,
        "truncated": 0,
        "correct_expression_structures": 3
      },
      "sampled": {
        "complete_problems": 256,
        "expected": 256,
        "generated_tokens": 97843,
        "partial_problems": 0,
        "pass1": 0.024658203125,
        "pass8": 0.11948450854700854,
        "mean_unique_correct_structures": 0.21875
      },
      "training": {
        "generation": 100,
        "generations": 100,
        "complete": true,
        "generated_tokens": 3249607,
        "responses": 144000
      },
      "templates": {
        "fresh": {
          "responses": 2048,
          "correct": 158,
          "legal_wrong": 1805,
          "correct_subtraction_only": 150,
          "legal_wrong_subtraction_only": 1550,
          "bare_valid": 0,
          "truncated": 0,
          "legality_reward_share": 0.5332348596750369,
          "subtraction_solvable_problems": 759,
          "accuracy_subtraction_solvable": 0.20685111989459815,
          "accuracy_not_subtraction_solvable": 0.0007757951900698216
        },
        "test": {
          "responses": 2048,
          "correct": 147,
          "legal_wrong": 1829,
          "correct_subtraction_only": 142,
          "legal_wrong_subtraction_only": 1567,
          "bare_valid": 0,
          "truncated": 0,
          "legality_reward_share": 0.5544104274022431,
          "subtraction_solvable_problems": 714,
          "accuracy_subtraction_solvable": 0.20588235294117646,
          "accuracy_not_subtraction_solvable": 0.0
        }
      },
      "training_observations": {
        "responses": 144000,
        "generated_tokens": 3249607,
        "truncated": 2653,
        "weight_diagnostic": {
          "generations_observed": 100,
          "candidates_observed": 3000,
          "candidates_positive_novelty": 306,
          "candidates_tiny_positive_novelty": 58,
          "generations_positive_novelty": 85,
          "generations_weight_changed": 0,
          "candidates_weight_changed": 0,
          "largest_absolute_weight_change": 0.0
        },
        "treatment_strength": {
          "generations_observed": 100,
          "flat_quality_generations": 0,
          "generations_with_update": 100,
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
        "generations": 81,
        "responses": 116640,
        "generated_tokens": 2434805,
        "truncated": 560,
        "weight_diagnostic": {
          "generations_observed": 81,
          "candidates_observed": 2430,
          "candidates_positive_novelty": 293,
          "candidates_tiny_positive_novelty": 58,
          "generations_positive_novelty": 76,
          "generations_weight_changed": 0,
          "candidates_weight_changed": 0,
          "largest_absolute_weight_change": 0.0
        },
        "treatment_strength": {
          "generations_observed": 81,
          "flat_quality_generations": 0,
          "generations_with_update": 81,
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
      "training_seconds": 18496.86279273033,
      "training_seconds_before_restart": 4067.6375501155853
    }
  },
  "elapsed_seconds": 19017.62396979332,
  "calibration": {
    "generations": 100,
    "batch_size": 16,
    "source": "registered parent timing; no new calibration or weight updates",
    "observed_max_generation_seconds": 443.61523640000087,
    "checkpoint_seconds": 5.704658999999083,
    "estimated_generation_seconds": 449.31989539999995,
    "added_generations": 81,
    "predicted_training_seconds_per_arm": 36394.91152739999,
    "fraction_of_training_cap": 0.7776690497307691,
    "rule": "Fixed target 100; 81 added updates fit 80% of each 13-hour cap using the parent maximum plus checkpoint cost."
  },
  "logged_generation_work": [
    {
      "condition": "main",
      "phase": "evaluation",
      "responses": 9232,
      "generated_tokens": 202961
    },
    {
      "condition": "main",
      "phase": "train",
      "responses": 116640,
      "generated_tokens": 2322597
    },
    {
      "condition": "main",
      "phase": "validation",
      "responses": 1088,
      "generated_tokens": 20564
    },
    {
      "condition": "original",
      "phase": "evaluation",
      "responses": 2048,
      "generated_tokens": 96593
    },
    {
      "condition": "parent_main",
      "phase": "evaluation",
      "responses": 2048,
      "generated_tokens": 41626
    },
    {
      "condition": "parent_reward_only",
      "phase": "evaluation",
      "responses": 2048,
      "generated_tokens": 42417
    },
    {
      "condition": "reward_only",
      "phase": "evaluation",
      "responses": 9232,
      "generated_tokens": 198224
    },
    {
      "condition": "reward_only",
      "phase": "train",
      "responses": 116656,
      "generated_tokens": 2435230
    },
    {
      "condition": "reward_only",
      "phase": "validation",
      "responses": 1088,
      "generated_tokens": 21023
    }
  ]
}
```

## Failures, deviations and learnings

```json
{
  "failures": [],
  "protocol_amendments": [],
  "execution_repairs": [],
  "recovery_audit": {},
  "historical_audit_fields_note": "Excluded from this reanalysis. See the immutable original releases for historical assertions.",
  "pre_restart_continuation_code_revision": "66884b2e7dcbd3f1f633554674dcd61faf2954e2",
  "recovery_code_revision": "93a409e91387830d24c39c919e78123e94c29790",
  "recovery_summary": {
    "source_deadline": 1794163855.8075037,
    "source_generations": {
      "main": 100,
      "reward_only": 31
    },
    "pending_generation": 31,
    "saved_candidates": 19,
    "last_recorded_event": "2026-11-07T19:02:22.260+00:00",
    "reason": "User requested continuation after an OS restart; original allowance expired during the outage.",
    "source_status": "interrupted; original allowance expired; paired endpoint incomplete",
    "new_started_at": 1794432059.950738,
    "new_deadline": 1794468059.950738
  }
}
```

ExTra's pinned memory helper does not itself filter embedding insertion by correctness (see [source correspondence](../docs/source-conformance.md)). Explicit Boolean masking and separate score/append operations implement the intended experiment. FP32 master reconstruction avoids repeated BF16 perturbation subtraction. Tests exercise interrupted candidate replay, archive RNG restoration, deadline preservation and exact arithmetic. Study-specific learnings and deviations: an OS interruption stopped the initial continuation during control generation 31 (19 candidates saved) and that allowance expired ([interrupted record](experiment-continuation-interrupted.md)). Recovery resumed control training under a separately registered 10-hour allowance while reusing the completed main checkpoint unchanged. Extending training to 100 generations moved fresh accuracy from 0.24% to 7.37% (main) and 7.71% (control), while both arms converged on subtraction-only templates rewarded by the 0.1 legality credit and declined on non-subtraction-solvable problems relative to generation 19. Averaging the novelty bonus across 16 fixed probes kept the applied novelty norm to 0.28% of each main update on average (53 of 225 positive-novelty candidates had < 1e-5 float32 cosine rounding residue). Hyperparameters (`N=30`, `σ=0.001`, `α=0.0005`, `γ=1.0`, `memory=6`) follow [ES at Scale Appendix A.1](https://arxiv.org/html/2509.24372v3) and [ExTra Table 7](https://arxiv.org/html/2606.24994v1) as preregistered defaults, not claimed optima. Further runs require a new preregistration with larger novelty dose, independent seeds, and a placebo control.

## Limitations

One seed; synthetic arithmetic; embedding-proxy and probe-overfitting risks; no general-language benchmark; descriptive secondary analyses. Bootstrap intervals omit seed variability. CPU tests, reporting, audits and backups overlapped training, so timing is not an isolated systems benchmark.
