# Full-weight ES with LLM response novelty

This research project tests whether rewarding **correct but different answers** helps evolution strategies fine-tune a language model. It combines an adapted [ExTra](https://arxiv.org/abs/2606.24994) response-memory mechanism with full-weight optimization inspired by [ES at Scale](https://arxiv.org/abs/2509.24372). Each candidate is a small Gaussian perturbation of every unique model parameter; exact arithmetic grades its Countdown answers, and a frozen embedding model measures novelty among correct answers. The combination is an adaptation, not a reproduction of either paper.

**Motivation.** [ES at Scale](https://arxiv.org/abs/2509.24372) fine-tunes every weight of a language model with evolution strategies (ES), including on Countdown arithmetic. [ExTra](https://arxiv.org/abs/2606.24994) adds an exploration bonus to policy-gradient training of language models: a correct response earns more when its embedding lies far from earlier and sibling correct responses. [Novelty-seeking ES](https://arxiv.org/abs/1712.06560) used behavioural novelty to help ES explore in control tasks. This project asks whether ExTra's correctness-gated response bonus also helps full-weight ES on a language task.

**How it works.** Each generation, ES samples a population of seeded Gaussian perturbations of all weights of [Qwen2.5-0.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct). Every candidate answers the same arithmetic prompts, an exact verifier grades the answers, and task rewards are z-scored across the population. The main arm adds a bonus for correct probe answers whose [all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) embeddings lie far from correct answers held in memory or given by other candidates; the matched control uses task reward alone. The update moves the FP32 master weights along the reward-weighted perturbations. Final checkpoints are compared on held-out problems with each other and with the original model.

**What is new.** Among the works in the [literature audit](docs/literature.md), none adds an explicit response-novelty bonus inside full-weight ES for a language model. [Beyond the Best Guess](https://arxiv.org/abs/2608.12679) studies full-weight ES and solution coverage without a novelty reward, and novelty-seeking ES targets control policies. This study pairs the novelty arm with a reward-only ES control that shares perturbation seeds and prompts, preregisters the endpoint, and publishes its generation traces, raw evaluations, update coefficients and final checkpoints.

**Features:** resumable full-weight ES on one 8 GB laptop GPU, a correctness-gated novelty memory, an exact non-executing arithmetic verifier, paired bootstrap analysis, a read-only live dashboard, one command that regenerates every table, figure, paper, model card and website, and independent audits that replay the optimizer bit for bit. **Technologies:** Python 3.12, uv, PyTorch, Transformers, Sentence Transformers, NumPy, Matplotlib, ReportLab, the Hugging Face Hub and GitHub Pages.

**Results and releases:** [interactive pilot results](https://burnycoder.github.io/evolutionary-strategies-novelty-search-llm-training/) · [interactive continuation results](https://burnycoder.github.io/evolutionary-strategies-novelty-search-llm-training/continuation-seed0-gen100/) · [pilot paper](output/pdf/novelty-es-pilot.pdf) · [continuation paper](output/pdf/novelty-es-continuation-seed0-gen100.pdf) · [Hugging Face collection](https://huggingface.co/collections/BurnyCoder/evolution-strategies-with-llm-novelty-6aeef0a424ee9d502250b8ff) · [all experiments](reports/all-experiments.md)

## Highlights

Technical terms are explained in plain words and precisely in the [glossary](#glossary).

<!-- BEGIN GENERATED HIGHLIGHTS -->
- **Negative: the registered hypothesis was not supported.** On 2048 fresh problems at generation 100, novelty ES (main) scored 7.37% and reward-only ES 7.71%; main − control -0.34 pp [-1.03, +0.34]. The generation-19 pilot gave 1.12% and 1.12% (+0.00 pp [-0.24, +0.24]). Both studies follow one seed pair, since the continuation extends the pilot's arms, and the intervals resample problems, not training seeds.
- **Positive, with a caveat: both ES arms beat the original model.** Fresh greedy accuracy rose from 0.24% to 7.37% (main) and 7.71% (control); main − original +7.13 pp [+5.96, +8.30]. Part of the gain is format and brevity: the original model hit the 128-token cap on 531 of 2048 fresh responses, the trained arms on 0 (main) and 0 (control).
- **Negative: training converged on one answer pattern.** At generation 100, 144 of 151 correct main answers and 150 of 158 correct control answers use only subtraction. At generation 19 the counts were 1 of 23 and 1 of 23. On fresh problems without a subtraction-only solution, accuracy is 0.23% (main) and 0.08% (control).
- **Negative: harder five-number problems stay near zero.** Hard greedy accuracy at generation 100 is 0.10% (original), 0.88% (control), 0.39% (main).
- **Negative: the novelty term barely entered the update.** It supplied on average 0.28% (maximum 1.32%) of the norm of each applied main-arm coefficient vector in the continuation, and 0.18% in the pilot. With one seed pair, the endpoint contrast cannot separate a novelty effect from run-to-run divergence.
- **Positive: the training record replays bit for bit.** Re-applying every recorded update to the pinned base weights reproduced 4 of 4 saved final FP32 masters and 2 of 2 intermediate checkpoints; 6 of 6 negative controls failed to match, as they should.

**Generation-100 continuation, fresh set: where novelty ES is better or worse than the baseline and the control**

| Metric | Original (baseline) | Reward-only ES (control) | Novelty ES (main) | Main − control | Main − original |
| --- | --- | --- | --- | --- | --- |
| Fresh greedy accuracy (primary, 2048 problems) | 0.24% | 7.71% | 7.37% | -0.34 pp [-1.03, +0.34]: no detectable difference | +7.13 pp [+5.96, +8.30]: higher |
| Hard (five-number) greedy accuracy | 0.10% | 0.88% | 0.39% | -0.49 pp, no interval | +0.29 pp, no interval |
| Original-test pass@1, sampled | 0.12% | 2.47% | 2.27% | -0.20 pp, no interval | +2.15 pp, no interval |
| Original-test pass@8, sampled | 0.89% | 11.95% | 10.66% | -1.28 pp, no interval | +9.78 pp, no interval |
| Legal expressions, fresh | 29.74% | 95.85% | 95.75% | -0.10 pp, no interval | +66.02 pp, no interval |
| Responses hitting the token cap, fresh | 531 of 2048 | 0 of 2048 | 0 of 2048 | — | — |
| Correct answers that use only subtraction | 0 of 5 | 150 of 158 | 144 of 151 | — | — |
| Training-probe accuracy (training data, not held out) | 0.00% | 18.75% | 18.75% | +0.00 pp, no interval | +18.75 pp, no interval |

**Generation-19 pilot, test set: where novelty ES is better or worse than the baseline and the control**

| Metric | Original (baseline) | Reward-only ES (control) | Novelty ES (main) | Main − control | Main − original |
| --- | --- | --- | --- | --- | --- |
| Test greedy accuracy (primary, 2048 problems) | 0.29% | 1.12% | 1.12% | +0.00 pp [-0.24, +0.24]: no detectable difference | +0.83 pp [+0.44, +1.27]: higher |
| Hard (five-number) greedy accuracy | 0.10% | 0.10% | 0.00% | -0.10 pp, no interval | -0.10 pp, no interval |
| Original-test pass@1, sampled | 0.12% | 0.22% | 0.27% | +0.05 pp, no interval | +0.15 pp, no interval |
| Original-test pass@8, sampled | 0.89% | 1.67% | 2.06% | +0.39 pp, no interval | +1.17 pp, no interval |
| Legal expressions, test | 29.30% | 79.79% | 76.12% | -3.66 pp, no interval | +46.83 pp, no interval |
| Responses hitting the token cap, test | 529 of 2048 | 0 of 2048 | 0 of 2048 | — | — |
| Correct answers that use only subtraction | 0 of 6 | 1 of 23 | 1 of 23 | — | — |
| Training-probe accuracy (training data, not held out) | 0.00% | 0.00% | 0.00% | +0.00 pp, no interval | +0.00 pp, no interval |

Paired entries are problem-bootstrap 95% intervals conditional on one training seed. Entries marked "no interval" are descriptive. In the continuation, the original model's hard, probe and sampled results are reused from the pilot. No ablation, random-control or seed-sensitivity run has been executed; see the run matrix.
<!-- END GENERATED HIGHLIGHTS -->

The [independent scientific audit](reports/reviews/scientific-audit-2026-11-26.md) traces both primary comparisons to saved responses. Neither observed comparison favors novelty. The historical grader awarded some training rewards to responses with an extra answer delimiter. The audit quantifies the discrepancy and the uncertainty about training under a stricter rule. A later [NeurIPS-style review](reports/reviews/neurips-review-2026-12-05.md) re-derives every headline number without the project's own code, replays the recorded optimizer updates on the GPU, and measures how much the novelty term actually changed training. The [2026-12-06 independent CPU audit](reports/reviews/independent-audit-2026-12-06.md) re-verifies all raw records, datasets, CPU BF16/FP32 tensors, citations, visuals and UI from primary sources and documents mathematical and source-conformance corrections.

## The paper at a glance

**For an X/Twitter post.** The question, held-out accuracy of all three conditions in both studies, and the main findings, generated from the two result summaries:

![Summary card: question, held-out accuracy with 95% intervals for both studies, and the main findings](reports/figures/overview/x-post.png)

**As a conference poster.** Question, method, setup, results, diagnostics and limitations on one page:

![Poster: question and method, pipeline diagram, accuracy with intervals, novelty share per generation, answer forms, findings and limitations](reports/figures/overview/poster.png)

**Architecture.** One ES generation, as executed by [`training.py`](src/novelty_es/training.py) and [`optimizer.py`](src/novelty_es/optimizer.py):

![Pipeline architecture](reports/figures/architecture.png)

The same pipeline as a graph, including checkpoints, evaluation and reporting:

```mermaid
flowchart LR
  D[Disjoint witnessed arithmetic data] --> P[Same rotating prompts and fixed probes]
  M[FP32 master weights] --> N[Seeded full-weight Gaussian candidates]
  P --> G[BF16 model generation]
  N --> G
  G --> Q[Exact AST task reward]
  G --> E[Frozen MiniLM embeddings]
  E --> A[Correct historical and sibling answers]
  A --> F[Add correctness-gated novelty]
  Q --> Z[Population z-score of task reward]
  Z --> F
  F --> R[Weighted Gaussian update]
  R --> M
  M --> C[Atomic checkpoint and live metrics]
  M --> T[Held-out final evaluation]
  T --> O[Generated report, paper and website]
```

## Results visualized

**Training, generation by generation (animation).** Both arms of the continuation, from the recorded per-generation metrics. Left: population mean task reward. Middle: population exact accuracy on training prompts. Right: each perturbed candidate's task reward against its applied update weight. Within the control, the weight is a z-score of task reward, so its points lie on a straight line; the main arm's points leave their line only by the novelty bonus. These are training-prompt statistics, not held-out accuracy. The [pilot animation](reports/figures/training.gif) shows the first study.

![Animated training curves and per-candidate update weights for both continuation arms](reports/figures/continuation-seed0-gen100/training.gif)

**Held-out accuracy.** Pilot test set first, then the continuation's fresh set, with problem-bootstrap 95% intervals:

![Pilot test accuracy with problem-bootstrap intervals](reports/figures/accuracy.png)

![Continuation fresh-set accuracy with problem-bootstrap intervals](reports/figures/continuation-seed0-gen100/accuracy.png)

**Training curves.** Population means of perturbed candidates on training prompts in the continuation; not held-out performance:

![Continuation training curves: population mean task reward, novelty and accuracy](reports/figures/continuation-seed0-gen100/training.png)

**How much novelty entered each update.** The novelty share of each applied main-arm update, and the cosine between the two arms' updates:

![Novelty share of each update and cosine between the arms' updates, continuation](reports/figures/continuation-seed0-gen100/dynamics.png)

<details>
<summary>The same training and dose figures for the pilot</summary>

![Pilot training curves: population mean task reward, novelty and accuracy](reports/figures/training.png)

![Novelty share of each update and cosine between the arms' updates, pilot](reports/figures/dynamics.png)

</details>

**Interactive results.** The [pilot dashboard](https://burnycoder.github.io/evolutionary-strategies-novelty-search-llm-training/) and the [continuation dashboard](https://burnycoder.github.io/evolutionary-strategies-novelty-search-llm-training/continuation-seed0-gen100/) show evaluation progress, training measurements, held-out results with intervals, whether the novelty term was actually applied, and every condition's answer to the same primary-split problem. During training, `uv run novelty-es dashboard` serves the same view live and read-only at `http://127.0.0.1:8765`.

## Concrete examples: inputs, outputs and ground truth

<!-- BEGIN GENERATED EXAMPLES -->
The first 8 problems of each evaluation set, in their fixed file order, not chosen by outcome. The reference solution is the generator's private witness; any expression that uses each number once and reaches the target counts as correct. Values are computed exactly by the project's verifier. Every condition receives the same prompt; the first one reads:

```text
Use the numbers [44, 7, 29] exactly once each to make 80. You may use +, -, *, / and parentheses. Do not use other numbers or operations. Return only <answer>expression</answer>.
```

**Generation-100 continuation, fresh set.** Correct here: Original (baseline) 0 of 8, Reward-only ES (control) 1 of 8, Novelty ES (main) 1 of 8.

| # | Numbers → target | Reference solution | Original (baseline) | Reward-only ES (control) | Novelty ES (main) |
| --- | --- | --- | --- | --- | --- |
| 1 | [44, 7, 29] → 80 | `((7+29)+44)` | ✗ no legal answer: `(44 * (7 - 29)) / 44` | `44 - (7 - 29)` = 66 ✗ wrong | `44 - (7 - 29)` = 66 ✗ wrong |
| 2 | [26, 41, 14, 3] → 496 | `((41*14)-(26*3))` | ✗ no legal answer: `<answer>26 * (41 - 14) / 3 = 496</answer…` | `26 - (41 - 14 - 3)` = 2 ✗ wrong | `26 - (41 - 14) * 3` = -55 ✗ wrong |
| 3 | [46, 30, 38] → 54 | `(38-(30-46))` | ✗ no legal answer: `(38 * (30 - 46)) / 3` | `46 - (30 - 38)` = 54 ✓ correct | `46 - (30 - 38)` = 54 ✓ correct |
| 4 | [9, 27, 4, 38] → 78 | `((27+9)+(4+38))` | ✗ no legal answer; hit the 128-token cap: `To solve this problem, we need to find a…` | ✗ no legal answer: `<answer>9 - (27 - 38)</answer>` | ✗ no legal answer: `<answer>9 - (27 - 38)</answer>` |
| 5 | [39, 10, 38] → 11 | `(10+(39-38))` | `(39 - 10) * 38` = 1102 ✗ wrong | `39 - (10 - 38)` = 67 ✗ wrong | `39 - (10 - 38)` = 67 ✗ wrong |
| 6 | [19, 16, 50, 2] → 558 | `((50-19)*(16+2))` | ✗ no legal answer: `<answer>19 * (16 - 50) / 2 = 558</answer…` | `19 - (16 - 50) - 2` = 51 ✗ wrong | `19 - (16 - 50) * 2` = 87 ✗ wrong |
| 7 | [19, 38, 3] → 19 | `((38+19)/3)` | ✗ no legal answer: `(3 * (19 - 3)) / 2` | ✗ no legal answer: `<answer>19 - (38 - 19)</answer>` | `19 - (38 - 3)` = -16 ✗ wrong |
| 8 | [34, 48, 23, 2] → 107 | `(((2+48)+34)+23)` | `(48 - 34) * 2 * 23` = 644 ✗ wrong | `34 - (48 - 23 - 2)` = 11 ✗ wrong | `34 - (48 - 23 - 2)` = 11 ✗ wrong |

<details>
<summary>Generation-19 pilot, test set. Correct here: Original (baseline) 0 of 8, Reward-only ES (control) 0 of 8, Novelty ES (main) 0 of 8.</summary>

| # | Numbers → target | Reference solution | Original (baseline) | Reward-only ES (control) | Novelty ES (main) |
| --- | --- | --- | --- | --- | --- |
| 1 | [49, 11, 13] → 73 | `((13+11)+49)` | `49 * (11 - 13)` = -98 ✗ wrong | ✗ no legal answer: `<answer> (49 - 11) * (11 + 13) </answer>` | `(13 - 49) * 11` = -396 ✗ wrong |
| 2 | [21, 3, 42, 2] → 68 | `((2+21)+(3+42))` | ✗ no legal answer: `<answer>2 * (3 - 2) + 42 = 68</answer>` | `(2 * (3 - 21)) + 42` = 6 ✗ wrong | `(2 * (3 - 21)) + 42` = 6 ✗ wrong |
| 3 | [28, 47, 11] → 355 | `(47+(28*11))` | ✗ no legal answer: `(28 * (47 - 11)) / 3` | `(28 - (47 * 11))` = -489 ✗ wrong | `(28 - (47 * 11))` = -489 ✗ wrong |
| 4 | [48, 34, 24, 30] → 40 | `((30-48)+(34+24))` | `(30 * (48 - 34)) / 24` = 35/2 ✗ wrong | ✗ no legal answer: `<answer> (30 - 34) * 48 </answer>` | `(30 - 48) * 34 / 24` = -51/2 ✗ wrong |
| 5 | [45, 15, 23] → 83 | `(23+(15+45))` | ✗ no legal answer: `(23 * (15 - 45)) / 15` | `(45 - 15) * 23` = 690 ✗ wrong | `(45 - 15) * 23` = 690 ✗ wrong |
| 6 | [32, 10, 36, 40] → 360 | `(10*(40+(32-36)))` | `(36 * (10 - 32)) / 40` = -99/5 ✗ wrong | `(32 * (10 - 36) / 40)` = -104/5 ✗ wrong | `(36 * (40 - 32) / 10)` = 144/5 ✗ wrong |
| 7 | [33, 6, 43] → 82 | `(43+(6+33))` | ✗ no legal answer: `<answer>82 = (33 * 43 - 6) / 1</answer>` | `(33 - 6) * 43` = 1161 ✗ wrong | `(33 - 6) * 43` = 1161 ✗ wrong |
| 8 | [40, 9, 23, 18] → 463 | `(9+((23*18)+40))` | ✗ no legal answer; hit the 128-token cap: `To solve this problem, we need to find a…` | `(40 - (9 + 23) * 18)` = -536 ✗ wrong | `(18 - 9) * 40 + 23` = 383 ✗ wrong |

</details>
<!-- END GENERATED EXAMPLES -->

## In plain terms

Rewarding different correct answers did not measurably help in either run. Both trained models beat the original model partly because they answer briefly, while the original often runs out of tokens. By the end of the longer run, both had settled on one short answer pattern, subtracting the numbers, which solves only some puzzles. The novelty bonus was a very small part of each training step. With one training run per arm, the experiment cannot tell a small real effect from the ordinary difference between two training runs.

## For specialists

Neither paired comparison supports H1, and the problem-bootstrap intervals are conditional on one seed pair. The arms share perturbation seeds, so coefficient cosines approximate update-direction cosines. The direct novelty term ‖γN‖ is a small share of each coefficient vector, but the arms' update directions decorrelate once their task scores differ. The arms' coefficient difference is therefore almost entirely induced by their diverging task scores, so with one seed pair the endpoint contrast cannot separate a directed novelty effect from trajectory-to-trajectory variability. Gains over the original model mix arithmetic with a format and brevity shift; the original model often hits the 128-token cap. Subtraction-only templates are rare at the pilot's generation 19 but account for most correct answers of both arms at generation 100. The generated result blocks below give the exact numbers.

## Glossary

Each technical term used in this README, first in plain words, then precisely as this project implements it. Settings such as σ, α, γ, the population size and the token cap are in [`configs/pilot.json`](configs/pilot.json).

**Method**

| Term | In plain words | Precisely, in this project |
| --- | --- | --- |
| Evolution strategies (ES) | Try many slightly changed copies of the model and move toward the copies that scored better. | A black-box optimizer that estimates a search direction from the scores of random parameter perturbations, without backpropagation ([Salimans et al.](https://arxiv.org/abs/1703.03864), [ES at Scale](https://arxiv.org/abs/2509.24372)). |
| Full-weight | Every number in the model may change, not just a small add-on. | Perturbations and updates cover every unique parameter tensor of Qwen2.5-0.5B-Instruct, with tied weights updated once; no adapter such as [LoRA](https://arxiv.org/abs/2106.09685) is used. |
| Candidate, perturbation, σ | A candidate is one changed copy of the model; σ sets how large the change is. | Candidate *i* uses weights θ + σ ε*ᵢ*, where ε*ᵢ* is standard Gaussian noise with the shape of the weights ([`optimizer.py`](src/novelty_es/optimizer.py)). |
| Population, generation | The population is the set of copies tried together; a generation is one round of trying them and taking one step. | *N* candidates are scored per generation, and each generation ends with exactly one update. |
| Update, α, update weight (coefficient) | The model moves toward copies with a positive weight and away from copies with a negative one; α is the step size. | θ ← θ + (α / *N*) Σ*ᵢ* *wᵢ* ε*ᵢ*. The vector of *wᵢ* over the population is the coefficient vector; it is applied without a second normalization. |
| z-score (standardized task reward) | Rescale the scores so the average is zero and the spread is one; above-average copies get a positive weight. | *zᵢ* = (*rᵢ* − mean *r*) / (population standard deviation of *r* + 10⁻⁸); if every candidate has the same reward, all weights are zero, as in ES at Scale. |
| Shared seeds | Each random change is rebuilt from a number, so both training runs try exactly the same changes. | ε*ᵢ* is regenerated from an integer seed whose schedule depends only on the run seed and the generation, so the main and control arms share perturbations and prompts. |
| FP32 master weights, BF16 | A high-precision copy of the weights receives every step, while the model itself runs in a faster, less precise number format. | 32-bit float masters in system RAM are updated; each candidate is rebuilt from them and generates in bfloat16, so rounding error never accumulates across candidates. |
| Task reward, legality credit | One point for a correct answer, a small credit for a well-formed but wrong one, nothing otherwise. | A response earns 1 if correct, 0.1 if it is a legal expression that misses the target, and 0 otherwise ([`data.py`](src/novelty_es/data.py)). A candidate's task reward is the mean over its rotating prompts and probes. |
| Embedding | A list of numbers that places texts with similar meaning close together. | Frozen [all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) sentence embeddings, normalized to unit length so a dot product is a cosine similarity. |
| Novelty bonus | Extra reward for a correct answer that looks unlike the correct answers already seen. | For each correct probe answer: 1 minus its highest cosine similarity (clamped to `[−1, 1]`, giving a per-probe range `[0, 2]`) to that probe's memory and to the other candidates' correct answers in the same generation (`1` if there is nothing to compare with, `0` for an incorrect answer). A candidate's bonus is the mean over probes ([`novelty.py`](src/novelty_es/novelty.py), adapted from [ExTra](https://arxiv.org/abs/2606.24994)). |
| Correctness gate | Only correct answers can earn novelty, so being merely unusual does not pay. | The gate is the verifier's Boolean correctness, not reward > 0, so a legal but wrong answer earns the legality credit but no novelty. |
| Memory, siblings, seeded insertion | A short list of each probe's recent correct answers; siblings are the other copies in the same round. | A per-probe first-in-first-out buffer of correct-answer embeddings. All candidates are scored against the memory as it stood before the generation, then the generation's correct answers are appended in a seeded random order. |
| γ (novelty weight) | How much the novelty bonus counts relative to task reward. | The main arm uses *wᵢ* = *zᵢ* + γ *nᵢ*, the control uses *wᵢ* = *zᵢ*; nothing renormalizes the sum, following ExTra's order of normalizing first and adding novelty after. |
| Rotating prompts, probes | Practice questions that change every round, plus a fixed set of practice questions asked every round. | Each generation, every candidate answers the next batch of shuffled training problems and the same fixed probe problems, which are reserved from that pool ([`schedule.py`](src/novelty_es/schedule.py)). Novelty is measured on probe answers only. Probes are training data, so probe accuracy is not held out. |
| Arm, condition: main, control, baseline | One recipe, trained or not. | Main: ES with z-scored task reward plus novelty. Control: the same seeds, prompts and settings without novelty. Baseline: the original pretrained model with no updates. |
| Novelty share (dose) | The fraction of each step that came from the novelty bonus. | ‖γ *n*‖ / ‖*w*‖ for each applied main-arm coefficient vector. Independent Gaussian directions are nearly orthogonal in high dimension, so coefficient norms approximate parameter-space norms ([`analysis.py`](src/novelty_es/analysis.py)). |
| Update cosine, run-to-run divergence | How similar the two runs' steps are; once two runs differ, they drift apart for reasons unrelated to the recipe. | The cosine between the arms' coefficient vectors over shared seeds. After the first differing update, the arms evaluate different weights, so their task scores and coefficients diverge. |

**Data and evaluation**

| Term | In plain words | Precisely, in this project |
| --- | --- | --- |
| Countdown-style problem | Combine the given numbers with +, −, × and ÷ to reach a target. | A synthetic variant of the [Countdown numbers problem](https://people.cs.nott.ac.uk/pszgmh/countdown.pdf): three or four integers (five in the hard set), each used exactly once, with exact rational arithmetic. |
| Witness (reference solution) | One known solution kept by the generator, proving the problem can be solved. | The generator derives the target from a sampled expression tree over the numbers and stores that tree as `witness`; the model never sees it, and any other legal expression that reaches the target also counts. |
| Legal expression | A well-formed answer that uses exactly the given numbers, right or wrong. | It parses under the restricted Python AST grammar (positive integer literals, binary `+ − * /`, parentheses; no unary signs; `<= 8192` response chars, `<= 512` expression chars, `<= 64` AST nodes), contains each supplied number exactly once, evaluates without division by zero, and the response holds at most one complete answer block ([`data.py`](src/novelty_es/data.py)). |
| Held-out; test, fresh and hard sets | Questions never used in training, used only for grading. | Splits share no number multiset. Test is the pilot's primary set, fresh is a new set generated for the continuation and disjoint from every earlier split, and hard holds five-number problems. |
| Greedy and sampled decoding | Greedy always picks the most likely next word; sampled draws words at random by the model's probabilities. | Greedy decoding gives the primary accuracy. Sampled decoding, at the configured temperature and top-p, draws several answers per problem on a subset of the original test set, for pass@k. |
| pass@k | The chance that at least one of *k* tries is right. | The unbiased estimator 1 − C(*n* − *c*, *k*) / C(*n*, *k*) from *n* samples with *c* correct, averaged over problems ([Chen et al.](https://arxiv.org/abs/2107.03374)). |
| Token cap | The maximum answer length; longer answers are cut off. | Generation stops at `max_new_tokens`; a response cut off there usually contains no legal answer. |
| Subtraction-only template | An answer pattern that only subtracts, such as a − (b − c). | A post-hoc label for expressions whose canonical tree contains only subtraction. An exhaustive search finds which problems such an expression can solve at all. |
| Balanced-tag reading | A stricter grading that rejects answers with a stray answer tag. | The historical grader accepted exactly one `<answer>…</answer>` match even next to an extra delimiter. The audit regrades with one balanced tag pair required and reports every difference. |

**Statistics and protocol**

| Term | In plain words | Precisely, in this project |
| --- | --- | --- |
| Preregistration, H1, primary endpoint | Writing down the hypothesis, the main measurement and the analysis before any results exist. | H1 predicts that main minus control held-out greedy accuracy of the final checkpoint is positive; a difference at or below zero falsifies it ([preregistration](reports/preregistration.md)). |
| Paired problem bootstrap, 95% interval, pp | Re-draw the test problems many times to see how much the score difference could vary. pp (percentage points) is the plain difference between two percentages. | Problems are resampled with replacement, keeping each problem's outcomes for both conditions together; the interval runs from the 2.5th to the 97.5th percentile of the resampled mean differences ([`analysis.py`](src/novelty_es/analysis.py), [bootstrap](https://en.wikipedia.org/wiki/Bootstrapping_%28statistics%29)). |
| No detectable difference | The data cannot tell the two apart. | The 95% interval of the paired difference includes zero. This is not evidence that the two are equal. |
| Conditional on one training seed | The intervals capture luck in which problems were drawn, not luck in training. | Each arm was trained once. Training again with new seeds could give different models, and that variation is not in the intervals. |
| Exact McNemar test | A test that looks only at problems where exactly one of two models was right. | A two-sided exact binomial test on the discordant pairs of paired correct/incorrect outcomes ([McNemar](https://doi.org/10.1007/BF02295996)); reported post hoc. |
| Post hoc | An analysis chosen after seeing the data. | Not in the preregistration; reported as descriptive, not as a test of H1. |
| Baseline, control, ablation, placebo | Baseline: the starting point. Control: identical except for the tested ingredient. Ablation: remove one part to see its effect. Placebo: a fake version of the ingredient. | Here the baseline is the original model and the control is reward-only ES. No ablation or placebo has run; a placebo would shuffle novelty values across candidates. |
| Amendment A, centered ranks | A dated change to the registered recipe, made before training began. | It replaced centered-rank weights (rewards turned into ranks spread from −0.5 to 0.5, as in Salimans et al.) with z-scored task reward plus raw novelty, to follow ES at Scale and ExTra ([amendment](reports/preregistration.md#amendment-a-source-aligned-weighting-before-either-trained-condition)). |
| Calibration | Timing a few candidates to decide how many rounds fit in the time budget. | Measures candidate, update and checkpoint seconds, then freezes one common generation count for both arms ([`schedule.py`](src/novelty_es/schedule.py)). |

**Reproducibility**

| Term | In plain words | Precisely, in this project |
| --- | --- | --- |
| Atomic checkpoint, resumable run | Each save is all-or-nothing, so a crash never leaves a half-written file, and a stopped run continues where it left off. | Files are written to a temporary path, flushed with `fsync`, then moved into place with [`os.replace`](https://docs.python.org/3.12/library/os.html#os.replace). Checkpoints hold the masters, the memory, RNG states, the prompt cursor and the absolute deadline ([`runtime.py`](src/novelty_es/runtime.py)). |
| Optimizer replay, bitwise, negative controls | Recompute training from the logged steps and check that the result matches the saved model exactly, bit for bit. | Every recorded seed and coefficient is re-applied to the pinned base weights and compared with each saved FP32 master. Deliberately wrong inputs (swapped arm coefficients, a wrong seed, a change of one unit in the last place of one weight) must fail to match ([replay record](reports/reviews/optimizer-replay-2026-12-05.json)). |
| Pinned revision, SHA-256 manifest | Exact versions and fingerprints that show nothing changed. | Models are fixed by Hugging Face commit hash, and dataset files are checked against the SHA-256 hashes in the [data manifest](data/manifest.json). |

## Detailed results

### Longer continuation (fresh evaluation set)

<!-- BEGIN GENERATED CONTINUATION RESULTS -->
The directional improvement hypothesis was not supported in this seed: main accuracy did not exceed reward-only ES. The paired interval includes zero, so this does not establish a performance difference.

Both arms improved over their earlier checkpoints when evaluated on the same fresh problems. Both trained checkpoints score higher than the original model on this set. That contrast mixes arithmetic gains with learning the short answer format, since the original often reaches the token cap. The main-versus-control comparison is the registered test of added novelty, but with one seed pair and the small applied novelty term measured in the dose check it cannot settle whether novelty helps. Both also produce more legal expressions on the three/four-number fresh problems. Legality alone does not mean the target was reached. Both also increase expression validity on the five-number hard problems, though hard exact accuracy stays below 1%.

| Condition | Fresh greedy accuracy | 95% interval | Hard greedy accuracy | Original-test pass@1 | Original-test pass@8 | Status |
| --- | --- | --- | --- | --- | --- | --- |
| original | 0.24% | 0.05% - 0.49% | 0.10% | 0.12% | 0.89% | complete |
| main | 7.37% | 6.25% - 8.50% | 0.39% | 2.27% | 10.66% | complete |
| reward_only | 7.71% | 6.54% - 8.89% | 0.88% | 2.47% | 11.95% | complete |

Problem uncertainty conditional on one training seed; excludes seed variability. [Full report](reports/experiment-continuation-seed0-gen100.md).

Post-hoc dose check: the novelty term supplied on average 0.28% (maximum 1.32%) of the norm of each applied main-arm coefficient vector, and the largest per-candidate bonus was 0.0625 in z-score units. A share of 27% of the novelty term's norm was common to all candidates; unlike a history-only bonus (where that common mean carries 1/N of the expected update), within-generation sibling comparisons couple candidates so its expectation does not reduce to 1/N, while the uncentered mean still adds perturbation variance. Both arms use the same perturbation seeds, so coefficient cosines approximate update-direction cosines. The arms' coefficients first differ at generation 2; their cosine is 0.32 at generation 100 and 0.61 for the cumulative displacement. The direct novelty norm ‖γN‖ is 0.5% of the main-minus-control coefficient difference norm ‖W_main − W_control‖; the remaining discrepancy reflects diverging task z-scores once the trajectories separated. Almost all of the coefficient difference therefore comes from the arms' diverging task scores. One seed pair cannot tell whether that divergence reflects a systematic novelty effect or seed-specific trajectory variability. [Review](https://github.com/BurnyCoder/evolutionary-strategies-novelty-search-llm-training/blob/main/reports/reviews/neurips-review-2026-12-05.md).

Post-hoc answer-form check on the fresh set: 144 of 151 correct main answers and 150 of 158 correct control answers use only subtraction, as do 1389 of 1810 and 1550 of 1805 legal but wrong answers. Exhaustive search finds a subtraction-only solution for 759 of 2048 problems. Accuracy on those problems is 19.50% for main and 20.69% for control; on the rest it is 0.23% and 0.08%. On problems without a subtraction-only solution, the change from each arm's generation-19 checkpoint was main -1.40 pp [-2.17, -0.70]; reward_only -1.86 pp [-2.64, -1.16] (exploratory paired intervals). The original model reached the token cap on 531 of 2048 responses; the trained arms on 0 and 0. [Review](https://github.com/BurnyCoder/evolutionary-strategies-novelty-search-llm-training/blob/main/reports/reviews/neurips-review-2026-12-05.md).

The historical scorer accepted one complete answer block even when an extra delimiter appeared. Applying the balanced-tag reading to the saved training responses changes 39 novelty-arm and 37 control-arm rewards in this training stage (added generations 20–100), including 1 change to fixed-probe novelty eligibility (0 in the novelty arm, 1 in the control arm where γ = 0). On the saved final outputs the balanced-tag difference is -0.342 percentage points (paired 95% interval -1.025 to +0.342). The novelty checkpoint alone solved 21 problems and the control alone solved 28. The post-hoc two-sided exact McNemar p-value is 0.3916. Both decoding paths inherit a repetition penalty of 1.1. The measured checkpoints reflect the historical rewards. The outcomes of training with balanced tags are unknown. [Evidence](https://github.com/BurnyCoder/evolutionary-strategies-novelty-search-llm-training/blob/main/reports/reviews/scientific-audit-2026-11-26.md).
<!-- END GENERATED CONTINUATION RESULTS -->

### Pilot (original test set)

<!-- BEGIN GENERATED PILOT RESULTS -->
The directional improvement hypothesis was not supported in this seed: main accuracy did not exceed reward-only ES. The paired interval includes zero, so this does not establish a performance difference.

Both trained checkpoints score higher than the original model on this set. That contrast mixes arithmetic gains with learning the short answer format, since the original often reaches the token cap. The main-versus-control comparison is the registered test of added novelty, but with one seed pair and the small applied novelty term measured in the dose check it cannot settle whether novelty helps. Both also produce more legal expressions on the three/four-number test problems. Legality alone does not mean the target was reached. Both have lower expression validity on the five-number hard problems than the original model, so the validity improvement does not transfer uniformly.

| Condition | Test greedy accuracy | 95% interval | Hard greedy accuracy | Original-test pass@1 | Original-test pass@8 | Status |
| --- | --- | --- | --- | --- | --- | --- |
| original | 0.29% | 0.10% - 0.54% | 0.10% | 0.12% | 0.89% | complete |
| main | 1.12% | 0.68% - 1.61% | 0.00% | 0.27% | 2.06% | complete |
| reward_only | 1.12% | 0.68% - 1.61% | 0.10% | 0.22% | 1.67% | complete |

Problem uncertainty conditional on one training seed; excludes seed variability. [Full report](reports/experiment-pilot.md).

Post-hoc dose check: the novelty term supplied on average 0.18% (maximum 1.16%) of the norm of each applied main-arm coefficient vector, and the largest per-candidate bonus was 0.0625 in z-score units. A share of 20% of the novelty term's norm was common to all candidates; unlike a history-only bonus (where that common mean carries 1/N of the expected update), within-generation sibling comparisons couple candidates so its expectation does not reduce to 1/N, while the uncentered mean still adds perturbation variance. Both arms use the same perturbation seeds, so coefficient cosines approximate update-direction cosines. The arms' coefficients first differ at generation 2; their cosine is 0.86 at generation 19 and 0.92 for the cumulative displacement. The direct novelty norm ‖γN‖ is 1.0% of the main-minus-control coefficient difference norm ‖W_main − W_control‖; the remaining discrepancy reflects diverging task z-scores once the trajectories separated. Almost all of the coefficient difference therefore comes from the arms' diverging task scores. One seed pair cannot tell whether that divergence reflects a systematic novelty effect or seed-specific trajectory variability. [Review](https://github.com/BurnyCoder/evolutionary-strategies-novelty-search-llm-training/blob/main/reports/reviews/neurips-review-2026-12-05.md).

Post-hoc answer-form check on the test set: 1 of 23 correct main answers and 1 of 23 correct control answers use only subtraction, as do 14 of 1536 and 10 of 1611 legal but wrong answers. Exhaustive search finds a subtraction-only solution for 714 of 2048 problems. Accuracy on those problems is 0.28% for main and 0.28% for control; on the rest it is 1.57% and 1.57%. The original model reached the token cap on 529 of 2048 responses; the trained arms on 0 and 0. [Review](https://github.com/BurnyCoder/evolutionary-strategies-novelty-search-llm-training/blob/main/reports/reviews/neurips-review-2026-12-05.md).

The historical scorer accepted one complete answer block even when an extra delimiter appeared. Applying the balanced-tag reading to the saved training responses changes 9 novelty-arm and 11 control-arm rewards in this training stage (generations 1–19), including 0 changes to fixed-probe novelty eligibility. On the saved final outputs the balanced-tag difference is +0.000 percentage points (paired 95% interval -0.244 to +0.244). The novelty checkpoint alone solved 3 problems and the control alone solved 3. The post-hoc two-sided exact McNemar p-value is 1. Both decoding paths inherit a repetition penalty of 1.1. The measured checkpoints reflect the historical rewards. The outcomes of training with balanced tags are unknown. [Evidence](https://github.com/BurnyCoder/evolutionary-strategies-novelty-search-llm-training/blob/main/reports/reviews/scientific-audit-2026-11-26.md).
<!-- END GENERATED PILOT RESULTS -->

## Studies and run matrix

The first local GPU experiment is complete: one main-method seed, one matched reward-only ES seed, and the original pretrained instruction model without task-specific updates here. Model execution finished within the persisted overall deadline. [Amendment A](reports/preregistration.md#amendment-a-source-aligned-weighting-before-either-trained-condition) preceded the first training generation but followed calibration and partial baseline evaluation. Later multi-seed and scratch studies remain planned. The generated results above and [full report](reports/experiment-pilot.md) retain the positive and negative findings. Pilot downloads: [novelty model](https://huggingface.co/BurnyCoder/novelty-es-qwen2.5-0.5b-main-seed0), [reward-only model](https://huggingface.co/BurnyCoder/novelty-es-qwen2.5-0.5b-reward-only-seed0) and [raw evidence](https://huggingface.co/datasets/BurnyCoder/novelty-es-pilot-artifacts).

A [registered longer continuation](reports/preregistration-continuation.md) extends both existing arms to generation 100 under the same training method, with a fresh disjoint primary evaluation set ([fresh data manifest](data/continuation/manifest.json)). An OS interruption stopped its control training, and that attempt's deadline expired ([interrupted attempt record](reports/experiment-continuation-interrupted.md)). The separately [registered recovery](reports/preregistration-recovery.md) reused the completed main model and recorded recovery of the unfinished control state under a new bounded allowance, while retaining the interrupted evidence and original deadlines. The initial recovered control tensors were later overwritten, limiting independent verification. The fixed target and analysis do not depend on interim accuracy. See the [restoration and inspection commands](docs/continuation.md).

The [longer-training results](https://burnycoder.github.io/evolutionary-strategies-novelty-search-llm-training/continuation-seed0-gen100/), [paper](output/pdf/novelty-es-continuation-seed0-gen100.pdf), and [interpretation](reports/analysis-notes-continuation.md) cover the recovered comparison. Download the [novelty model](https://huggingface.co/BurnyCoder/novelty-es-qwen2.5-0.5b-main-seed0-gen100), [reward-only model](https://huggingface.co/BurnyCoder/novelty-es-qwen2.5-0.5b-reward-only-seed0-gen100), and [raw evidence](https://huggingface.co/datasets/BurnyCoder/novelty-es-continuation-seed0-gen100-artifacts). The [original receipt](reports/publication-continuation-seed0-gen100.json) and [continuation publication audit](reports/publication-audit-continuation-seed0-gen100.json) pin the first public revisions. The [scientific evidence map](reports/reviews/claim-map-2026-11-26.md) identifies which conclusions survive regrading; the [2026-12-05 claim map](reports/reviews/claim-map-2026-12-05.md) and [2026-12-06 independent CPU audit](reports/reviews/independent-audit-2026-12-06.md) recheck every public claim.

The run matrix lists every executed run and the planned ones. Values come from the frozen configurations and the result summaries.

<!-- BEGIN GENERATED RUN MATRIX -->
| Run | Study | Starting weights | Update weight per candidate | Generations | ES settings | Primary evaluation | Status |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Original (baseline) | both | Qwen/Qwen2.5-0.5B-Instruct @ `7ae5576`, pretrained | no task updates | 0 | — | test, 2048 problems; fresh, 2048 problems | complete |
| Novelty ES (main), seed 0 | pilot | original weights | z-scored task reward + γ × correct-only novelty | 0 → 19 | N=30, σ=0.001, α=0.0005, 32 rotating + 16 probe prompts, γ=1.0, memory 6 per probe | test, 2048 problems | complete |
| Reward-only ES (control), seed 0 | pilot | original weights | z-scored task reward | 0 → 19 | N=30, σ=0.001, α=0.0005, 32 rotating + 16 probe prompts | test, 2048 problems | complete |
| Novelty ES (main), seed 0 | continuation | pilot main at generation 19 | z-scored task reward + γ × correct-only novelty | 19 → 100 | N=30, σ=0.001, α=0.0005, 32 rotating + 16 probe prompts, γ=1.0, memory 6 per probe | fresh, 2048 problems | complete |
| Reward-only ES (control), seed 0 | continuation | pilot control at generation 19 | z-scored task reward | 19 → 100 | N=30, σ=0.001, α=0.0005, 32 rotating + 16 probe prompts | fresh, 2048 problems | complete via the registered recovery after an OS interruption |
| Placebo novelty | planned | — | z-scored task reward + γ × shuffled novelty values | — | — | to be registered | not started; needs a new registration |
| Material novelty dose | planned | — | larger registered γ or a per-probe bonus | — | — | to be registered | not started; needs a new registration |
| More seed pairs | planned | — | main and control with new seeds | — | — | to be registered | not started; needs a new registration |
| No-legality-credit ablation | planned | — | task reward without the legality credit | — | — | to be registered | not started; needs a new registration |
| Stronger untrained baselines | planned | — | longer token budget or a reasoning prompt; no updates | — | — | to be registered | not started; needs a new registration |
| Byte-level TinyStories scratch study | planned | — | separate study, frozen before it runs | — | — | to be registered | not started; needs a new registration |
<!-- END GENERATED RUN MATRIX -->

The baseline is the original model and the control is reward-only ES. No ablation, random control or seed-sensitivity run has been executed. Each planned run needs its own preregistration, frozen before any of its results exist ([roadmap](docs/roadmap.md), [plan](reports/plan.md)).

## Methodology

### Model, data and grading

Qwen2.5-0.5B-Instruct and all-MiniLM-L6-v2 are [pinned by commit](configs/pilot.json). The [synthetic generator and verifier](src/novelty_es/data.py) create witnessed problems and isolate number multisets across splits. Rejection sampling produces a nonuniform distribution. The verifier uses each supplied number exactly once, restricted Python syntax and exact rational arithmetic. The historical parser accepts a bare expression or one complete answer block and can overlook a stray delimiter in the surrounding text. The [pinned MiniLM configuration](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/blob/1110a243fdf4706b3f48f1d95db1a4f5529b4d41/sentence_bert_config.json) caps inputs at 256 WordPiece tokens including special tokens. Task fitness averages rotating training problems and fixed training probes. The historical Boolean correctness flag gates novelty. Both decoding modes inherit the [pinned Qwen repetition penalty](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct/blob/7ae557604adf67be50417f59c2c2f167def9a775/generation_config.json).

### Training

Each generation evaluates independent seeded Gaussian candidates. Task rewards are standardized across the population following ES at Scale. The main condition adds correctness-gated nearest-neighbor novelty afterwards, following ExTra's normalization order; the control uses standardized task reward alone. No second normalization or ranking removes the bonus. The coefficient γ = 1 is ExTra's reported default, which ExTra applies to each response's bonus. Here a candidate's bonus averages 16 fixed probes and is zero for incorrect probes, so the applied bonus stayed far below γ (see the generated dose check). No claim is made that γ = 1 suits ES. Candidate reconstruction starts from the FP32 master to avoid cumulative BF16 add/subtract drift. Checkpoints preserve weights, RNGs, archive, cursor, configuration and the original deadline. The same seed schedules support a paired comparison; validation never selects the primary checkpoint.

[Amendment A](reports/preregistration.md#amendment-a-source-aligned-weighting-before-either-trained-condition) supersedes the original centered-rank rule. It was published after calibration and partial original-model evaluation, before either trained condition began. The raw coefficients support use of the amended rule from the first generation. The records describe original-pretrained initialization. Generation-zero tensors were not retained; the [optimizer replay](reports/reviews/optimizer-replay-2026-12-05.json) reproduces the saved masters exactly from the pinned weights plus the recorded updates, so initialization is inferred from the end states rather than observed. The embedding/archive history is still unavailable. [Source correspondence](docs/source-conformance.md) distinguishes equations from numerical and task adaptations.

### Evaluation and analysis

The main endpoint is held-out greedy accuracy of the final scheduled checkpoint. The reward-only condition differs from the main arm only by the novelty term in the update coefficients. Once the first differing update separates the trajectories, the endpoint contrast combines any directed novelty effect with run-to-run divergence, which one seed pair cannot separate ([review](reports/reviews/neurips-review-2026-12-05.md)). The original checkpoint is a pretrained baseline with no task-specific updates here. Paired problem-bootstrap intervals describe uncertainty **conditional on one training seed**. They cannot establish robustness across seeds. Sampled pass@k always uses the original-test subset, including in the continuation; it is not fresh-set accuracy. Novelty reward, expression-tree diversity and harder-problem accuracy are secondary diagnostics. Results tables and figures are generated from recorded artifacts, including failures and negative findings.

## What happens when you run it

The default pipeline is `prepare → calibrate → original → main → reward-only → held-out evaluation → report`:

1. `prepare` checks the registered synthetic datasets against their SHA-256 manifest, or writes them if they are absent. `download` fetches the pinned model and embedding revisions without running them.
2. `run` starts the registered clock. Calibration measures candidate cost and freezes one common generation count for both arms. The original model is then evaluated.
3. The main arm trains. Each generation rebuilds every candidate from the FP32 master, generates BF16 answers to the shared rotating prompts and fixed probes, grades them, embeds the probe answers, scores correct ones against the frozen memory, computes the update weights and applies one update. Each committed generation is checkpointed atomically.
4. The reward-only arm repeats step 3 with the same seeds and prompts, without the novelty term.
5. Final evaluation scores each final checkpoint with greedy decoding and, on the original-test subset, with sampled decoding. Trained checkpoints are exported in Hugging Face format.
6. `report` (one study) or `report-all` (both studies) writes the Markdown reports, figures, papers, model cards, website snapshots and the generated blocks of this README from the saved records.

The training terminal and the timestamped `events.jsonl` in the run directory retain complete prompts, partial decodes and responses. `metrics.json` holds one row per committed generation, and `evaluation.json` holds every graded evaluation response. The same `run` command resumes an interrupted run with its original deadline. The [operations guide](docs/operations.md) maps every artifact.

## Features and technologies

- **Full-weight ES** over every unique parameter, with each candidate rebuilt from FP32 masters and generated in BF16 ([`optimizer.py`](src/novelty_es/optimizer.py), [`models.py`](src/novelty_es/models.py)).
- **Correctness-gated novelty memory** adapted from ExTra, scored against frozen memory before seeded insertion ([`novelty.py`](src/novelty_es/novelty.py)).
- **Exact arithmetic verifier** built on Python's [`ast`](https://docs.python.org/3.12/library/ast.html) and [`fractions`](https://docs.python.org/3.12/library/fractions.html) modules; generated expressions are never executed ([`data.py`](src/novelty_es/data.py)).
- **Disjoint synthetic splits** with hashed manifests ([data manifest](data/manifest.json), [fresh-set manifest](data/continuation/manifest.json)).
- **Resumable training** with atomic checkpoints, RNG states, archive, prompt cursor and the persisted absolute deadline ([`training.py`](src/novelty_es/training.py), [`runtime.py`](src/novelty_es/runtime.py)).
- **Read-only live dashboard** bound to localhost ([`dashboard.py`](src/novelty_es/dashboard.py)).
- **Paired statistics**: paired problem bootstrap, [pass@k](https://arxiv.org/abs/2107.03374) and an exact McNemar test ([`analysis.py`](src/novelty_es/analysis.py), [`scientific_audit.py`](src/novelty_es/scientific_audit.py)).
- **One-command reporting** of every table, figure, paper, card, website snapshot and README block ([`reporting.py`](src/novelty_es/reporting.py), [`overview.py`](src/novelty_es/overview.py)).
- **Independent verification**: `novelty-es verify`, a recomputation that imports nothing from the package, and a bitwise optimizer replay ([audit tools](#audit-tools-2026-12-05-extended-2026-12-06)).

Technologies: Python, PyTorch, Transformers, Sentence Transformers, NumPy, a standard-library local HTTP dashboard, Matplotlib, and ReportLab. Details, deviations and experiment outcomes live in `docs/` and `reports/` rather than duplicated prose. Documentation: [uv](https://docs.astral.sh/uv/), [PyTorch](https://pytorch.org/docs/stable/), [Transformers](https://huggingface.co/docs/transformers), [Sentence Transformers](https://sbert.net/), [Matplotlib](https://matplotlib.org/stable/), [ReportLab](https://docs.reportlab.com/), [Hugging Face Hub](https://huggingface.co/docs/huggingface_hub), [GitHub Pages](https://docs.github.com/pages).

## Installation and usage

Requires Python 3.12, [uv](https://docs.astral.sh/uv/), and a CUDA-capable GPU compatible with the locked PyTorch CUDA 13 build. The initial target is an RTX 5070 laptop with 8 GB VRAM. FP32 master weights stay in system RAM; inference uses BF16 and layer-sized perturbation buffers. The tested dependency versions are in `uv.lock`; no paid cloud service is used.

```powershell
git clone https://github.com/BurnyCoder/evolutionary-strategies-novelty-search-llm-training.git
cd evolutionary-strategies-novelty-search-llm-training
uv sync --locked
Copy-Item .env.example .env
uv run pytest -q
```

### Reproduce the reported results from published evidence

These commands read saved records only; they run no training or model inference. For inspection of the completed studies, follow the [pinned restoration workflow](docs/continuation.md), then:

```powershell
uv run novelty-es verify --pilot-dir artifacts/restored/pilot --continuation-dir artifacts/restored/continuation --data-dir data --fresh-dir data/continuation --output-root output/verification
uv run novelty-es report-all --pilot-dir artifacts/restored/pilot --continuation-dir artifacts/restored/continuation --output-root output/regenerated
uv run novelty-es dashboard --run-dir artifacts/restored/pilot
```

Run the dashboard in a second terminal at `http://127.0.0.1:8765`. The training terminal and JSONL files retain complete prompts and outputs. `.env`, caches, private credentials, intermediate weights and raw run directories are ignored by Git. Models, resumable FP32 checkpoints, complete generation traces and raw evaluations are published separately to one Hugging Face collection. See the [operations guide](docs/operations.md) for checkpoints, recovery, and artifact paths. The [generated report](reports/experiment-pilot.md) and [interactive results](https://BurnyCoder.github.io/evolutionary-strategies-novelty-search-llm-training/) show all conditions and evaluation coverage.

### Run a new study

The completed studies ran with the commands below. Their allowances have expired, so a new run needs its own preregistration and allowance before it starts ([AGENTS.md](AGENTS.md), [restoration instructions](docs/continuation.md)). Publish and test the core before starting `run`.

```powershell
uv run novelty-es prepare
uv run novelty-es download
uv run novelty-es dashboard
uv run novelty-es run
# The same command resumes the same run and absolute deadline after interruption.
uv run novelty-es report
```

## Audit tools (2026-12-05, extended 2026-12-06)

```powershell
uv run python scripts/replay_updates.py --pilot-dir artifacts/restored/pilot --continuation-dir artifacts/restored/continuation --calibration artifacts/pilot/calibration.pt --output reports/reviews/optimizer-replay-2026-12-05.json
uv run python scripts/recompute_headlines.py --pilot-dir artifacts/restored/pilot --continuation-dir artifacts/restored/continuation --data-dir data --fresh-dir data/continuation --output reports/reviews/independent-checks-2026-12-05.json
uv run python scripts/audit_upstream.py --countdown-output reports/reviews/countdown-reward-differences-2026-12-05.json
uv run python scripts/compare_bootstraps.py --pilot-dir artifacts/restored/pilot --continuation-dir artifacts/restored/continuation --output reports/reviews/bootstrap-agreement-2026-12-06.json
```

The replay needs the GPU and PyTorch build recorded in `experiment.json` for bitwise agreement; it performs element-wise updates only, with no model inference. The recomputation imports nothing from `novelty_es`. The bootstrap comparison runs all five copies of the registered paired bootstrap in the repository, including the one in the recomputation, on the raw records, and compares them with the recorded intervals. `report-all` then writes the [review](reports/reviews/neurips-review-2026-12-05.md) from these records. The calibration file exists only in the original run directory.

## Protocol, evidence and sources

- [Preregistration](reports/preregistration.md): hypothesis, data hashes, primary metric, falsification, timing, controls and analysis.
- [Literature and source audit](docs/literature.md): LLM-specific alternatives, reuse, licenses and paper/code discrepancies.
- [Source correspondence](docs/source-conformance.md): matching equations, retained differences and differential checks against pinned upstream code.
- The [historical initialization audits](reports/initialization-audits.json) and [historical final audit](reports/final-audit.json) record the original checks. Generation-zero snapshots are missing; the [optimizer replay](reports/reviews/optimizer-replay-2026-12-05.json) re-applies the recorded updates to the pinned weights and compares the result bitwise with every saved master, so initialization is inferred from end states. The [scientific review](reports/reviews/scientific-audit-2026-11-26.md) identifies which tensors survive.
- [Hugging Face research collection](https://huggingface.co/collections/BurnyCoder/evolution-strategies-with-llm-novelty-6aeef0a424ee9d502250b8ff): model exports and the raw evidence release.
- [Publication receipts](reports/publication.json) ([continuation](reports/publication-continuation-seed0-gen100.json)) and [remote integrity checks](reports/publication-audit.json) ([continuation](reports/publication-audit-continuation-seed0-gen100.json)): immutable Hub revisions, exact file hashes and verified publication timing.
- [Independent CPU audit (2026-12-06)](reports/reviews/independent-audit-2026-12-06.md) ([machine-readable record](reports/reviews/independent-audit-2026-12-06.json)): zero-import CPU recomputation, 4-model FP32/BF16 tensor check, upstream line audit and claim fixes.
- [Amended training configuration](configs/pilot.json), [data manifest](data/manifest.json), [fresh-set manifest](data/continuation/manifest.json), [roadmap](docs/roadmap.md).

**Built on.** Each item links to its source; the [literature audit](docs/literature.md) records what was reused and what differs.

- [ExTra](https://arxiv.org/abs/2606.24994) ([code](https://github.com/allen4747/extra), Apache-2.0): correct-response embedding memory and post-normalization novelty, adapted here.
- [ES at Scale](https://arxiv.org/abs/2509.24372) ([code](https://github.com/VsonicV/es-at-scale)): full-weight Gaussian ES for language models and population z-scored rewards.
- [Novelty-seeking ES, Conti et al.](https://arxiv.org/abs/1712.06560) ([code](https://github.com/uber-research/deep-neuroevolution)): archive-based novelty in ES for control tasks.
- [Beyond the Best Guess](https://arxiv.org/abs/2608.12679): full-weight ES and solution coverage, which motivates the reward-only ES control.
- [Qwen2.5-0.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct) and [all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2): the trained model and the frozen embedding model.
- [Hutton, The Countdown Problem](https://people.cs.nott.ac.uk/pszgmh/countdown.pdf): the classical task that the synthetic variant departs from.
- [Chen et al., pass@k estimator](https://arxiv.org/abs/2107.03374): the pass@k estimator used for sampled decoding.

## To-do

- [ ] Placebo arm with shuffled novelty values, to measure run-to-run divergence directly.
- [ ] Register a larger novelty weight or a per-probe bonus so novelty is a material share of each update.
- [ ] Add independent seed pairs before any claim about seed robustness.
- [ ] Ablate the 0.1 legality credit and add stronger untrained baselines (longer token budget, reasoning prompt).
- [ ] Save per-generation embedding archives so every novelty distance can be recomputed.
- [ ] Freeze and implement the separate byte-level TinyStories study before running it ([roadmap](docs/roadmap.md)).

## License and attribution

See [NOTICE](NOTICE) for adapted code attribution and [LICENSE](LICENSE) for source terms.
