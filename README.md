# Full-weight ES with LLM response novelty

The [independent scientific audit](reports/reviews/scientific-audit-2026-11-26.md) traces both primary comparisons to saved responses. Neither observed comparison favors novelty. The historical grader awarded some training rewards to responses with an extra answer delimiter. The audit quantifies the discrepancy and the uncertainty about training under a stricter rule. A later [NeurIPS-style review](reports/reviews/neurips-review-2026-12-05.md) re-derives every headline number without the project's own code. It also replays the recorded optimizer updates on the GPU and measures how much the novelty term actually changed training.

**In plain terms.** Rewarding different correct answers did not measurably help in either run. Both trained models beat the original model partly because they answer briefly, while the original often runs out of tokens. By the end of the longer run, both had settled on one short answer pattern, subtracting the numbers, which solves only some puzzles. The novelty bonus was a very small part of each training step. With one training run per arm, the experiment cannot tell a small real effect from the ordinary difference between two training runs.

**For specialists.** Neither paired comparison supports H1, and the problem-bootstrap intervals are conditional on one seed pair. The arms share perturbation seeds, so coefficient cosines approximate update-direction cosines. The direct novelty term ‖γN‖ is a small share of each coefficient vector, but the arms' update directions decorrelate once their task scores differ. The arms' coefficient difference is therefore almost entirely induced by their diverging task scores, so with one seed pair the endpoint contrast cannot separate a directed novelty effect from trajectory-to-trajectory variability. Gains over the original model mix arithmetic with a format and brevity shift; the original model often hits the 128-token cap. Subtraction-only templates are rare at the pilot's generation 19 but account for most correct answers of both arms at generation 100. The generated result blocks below give the exact numbers.

This research project tests whether rewarding **correct but different answers** helps evolution strategies fine-tune a language model. It combines an adapted [ExTra](https://arxiv.org/abs/2606.24994) response-memory mechanism with full-weight optimization inspired by [ES at Scale](https://arxiv.org/abs/2509.24372). Each candidate is a small Gaussian perturbation of every unique model parameter; exact arithmetic grades its Countdown answers, and a frozen embedding model measures novelty among correct answers. The combination is an adaptation, not a reproduction of either paper.

The first local GPU experiment is complete: one main-method seed, one matched reward-only ES seed, and the original pretrained instruction model without task-specific updates here. Model execution finished within the persisted overall deadline. [Amendment A](reports/preregistration.md#amendment-a-source-aligned-weighting-before-either-trained-condition) preceded the first training generation but followed calibration and partial baseline evaluation. Later multi-seed and scratch studies remain planned. The generated results below and [full report](reports/experiment-pilot.md) retain the positive and negative findings.

A [registered longer continuation](reports/preregistration-continuation.md) extends both existing arms to generation 100 under the same training method, with a fresh disjoint primary evaluation set. An OS interruption stopped its control training, and that attempt's deadline expired. The separately [registered recovery](reports/preregistration-recovery.md) reused the completed main model and recorded recovery of the unfinished control state under a new bounded allowance, while retaining the interrupted evidence and original deadlines. The initial recovered control tensors were later overwritten, limiting independent verification. The fixed target and analysis do not depend on interim accuracy. See the [restoration and inspection commands](docs/continuation.md).

The [longer-training results](https://burnycoder.github.io/evolutionary-strategies-novelty-search-llm-training/continuation-seed0-gen100/), [paper](output/pdf/novelty-es-continuation-seed0-gen100.pdf), and [interpretation](reports/analysis-notes-continuation.md) cover the recovered comparison. Download the [novelty model](https://huggingface.co/BurnyCoder/novelty-es-qwen2.5-0.5b-main-seed0-gen100), [reward-only model](https://huggingface.co/BurnyCoder/novelty-es-qwen2.5-0.5b-reward-only-seed0-gen100), and [raw evidence](https://huggingface.co/datasets/BurnyCoder/novelty-es-continuation-seed0-gen100-artifacts). The [original receipt](reports/publication-continuation-seed0-gen100.json) pins the first public revisions. The [scientific evidence map](reports/reviews/claim-map-2026-11-26.md) identifies which conclusions survive regrading; the [2026-12-05 claim map](reports/reviews/claim-map-2026-12-05.md) rechecks every public claim.

<!-- BEGIN GENERATED CONTINUATION RESULTS -->
The directional improvement hypothesis was not supported in this seed: main accuracy did not exceed reward-only ES. The paired interval includes zero, so this does not establish a performance difference.

Both arms improved over their earlier checkpoints when evaluated on the same fresh problems. Both trained checkpoints score higher than the original model on this set. That contrast mixes arithmetic gains with learning the short answer format, since the original often reaches the token cap. The main-versus-control comparison is the registered test of added novelty, but with one seed pair and the small applied novelty term measured below it cannot settle whether novelty helps. Both also produce more legal expressions on the three/four-number test problems. Legality alone does not mean the target was reached.

| Condition | Fresh greedy accuracy | 95% interval | Hard greedy accuracy | Original-test pass@1 | Original-test pass@8 | Status |
| --- | --- | --- | --- | --- | --- | --- |
| original | 0.24% | 0.05% - 0.49% | 0.10% | 0.12% | 0.89% | complete |
| main | 7.37% | 6.25% - 8.50% | 0.39% | 2.27% | 10.66% | complete |
| reward_only | 7.71% | 6.54% - 8.89% | 0.88% | 2.47% | 11.95% | complete |

Problem uncertainty conditional on one training seed; excludes seed variability. [Full report](reports/experiment-continuation-seed0-gen100.md).

Post-hoc dose check: the novelty term supplied on average 0.28% (maximum 1.32%) of the norm of each applied main-arm coefficient vector, and the largest per-candidate bonus was 0.0625 in z-score units. A share of 27% of the novelty term's norm was common to all candidates; in ES that shared part carries only 1/N of the novelty term's expected update and otherwise adds variance. Both arms use the same perturbation seeds, so coefficient cosines approximate update-direction cosines. The arms' coefficients first differ at generation 2; their cosine is 0.32 at generation 100 and 0.61 for the cumulative displacement. The direct novelty term is 0.5% of the main-minus-control coefficient difference; the rest comes from different task scores once the trajectories separated. Almost all of the coefficient difference therefore comes from the arms' diverging task scores. One seed pair cannot tell whether that divergence reflects a systematic novelty effect or seed-specific trajectory variability. [Review](https://github.com/BurnyCoder/evolutionary-strategies-novelty-search-llm-training/blob/main/reports/reviews/neurips-review-2026-12-05.md).

Post-hoc answer-form check on the fresh set: 144 of 151 correct main answers and 150 of 158 correct control answers use only subtraction, as do 1389 of 1810 and 1550 of 1805 legal but wrong answers. Exhaustive search finds a subtraction-only solution for 759 of 2048 problems. Accuracy on those problems is 19.50% for main and 20.69% for control; on the rest it is 0.23% and 0.08%. On problems without a subtraction-only solution, the change from each arm's generation-19 checkpoint was main -1.40 pp [-2.17, -0.70]; reward_only -1.86 pp [-2.64, -1.16] (exploratory paired intervals). The original model reached the token cap on 531 of 2048 responses; the trained arms on 0 and 0. [Review](https://github.com/BurnyCoder/evolutionary-strategies-novelty-search-llm-training/blob/main/reports/reviews/neurips-review-2026-12-05.md).

The historical scorer accepted one complete answer block even when an extra delimiter appeared. Applying the balanced-tag reading to the saved training responses changes 39 novelty-arm and 37 control-arm rewards in this training stage, including 1 changes to fixed-probe novelty eligibility. On the saved final outputs the balanced-tag difference is -0.342 percentage points (paired 95% interval -1.025 to +0.342). The novelty checkpoint alone solved 21 problems and the control alone solved 28. The post-hoc two-sided exact McNemar p-value is 0.3916. Both decoding paths inherit a repetition penalty of 1.1. The measured checkpoints reflect the historical rewards. The outcomes of training with balanced tags are unknown. [Evidence](https://github.com/BurnyCoder/evolutionary-strategies-novelty-search-llm-training/blob/main/reports/reviews/scientific-audit-2026-11-26.md).
<!-- END GENERATED CONTINUATION RESULTS -->

<!-- BEGIN GENERATED PILOT RESULTS -->
The directional improvement hypothesis was not supported in this seed: main accuracy did not exceed reward-only ES. The paired interval includes zero, so this does not establish a performance difference.

Both trained checkpoints score higher than the original model on this set. That contrast mixes arithmetic gains with learning the short answer format, since the original often reaches the token cap. The main-versus-control comparison is the registered test of added novelty, but with one seed pair and the small applied novelty term measured below it cannot settle whether novelty helps. Both also produce more legal expressions on the three/four-number test problems. Legality alone does not mean the target was reached. Both have lower expression validity on the five-number test problems than the original model, so the validity improvement does not transfer uniformly.

| Condition | Test greedy accuracy | 95% interval | Hard greedy accuracy | Original-test pass@1 | Original-test pass@8 | Status |
| --- | --- | --- | --- | --- | --- | --- |
| original | 0.29% | 0.10% - 0.54% | 0.10% | 0.12% | 0.89% | complete |
| main | 1.12% | 0.68% - 1.61% | 0.00% | 0.27% | 2.06% | complete |
| reward_only | 1.12% | 0.68% - 1.61% | 0.10% | 0.22% | 1.67% | complete |

Problem uncertainty conditional on one training seed; excludes seed variability. [Full report](reports/experiment-pilot.md).

Post-hoc dose check: the novelty term supplied on average 0.18% (maximum 1.16%) of the norm of each applied main-arm coefficient vector, and the largest per-candidate bonus was 0.0625 in z-score units. A share of 20% of the novelty term's norm was common to all candidates; in ES that shared part carries only 1/N of the novelty term's expected update and otherwise adds variance. Both arms use the same perturbation seeds, so coefficient cosines approximate update-direction cosines. The arms' coefficients first differ at generation 2; their cosine is 0.86 at generation 19 and 0.92 for the cumulative displacement. The direct novelty term is 1.0% of the main-minus-control coefficient difference; the rest comes from different task scores once the trajectories separated. Almost all of the coefficient difference therefore comes from the arms' diverging task scores. One seed pair cannot tell whether that divergence reflects a systematic novelty effect or seed-specific trajectory variability. [Review](https://github.com/BurnyCoder/evolutionary-strategies-novelty-search-llm-training/blob/main/reports/reviews/neurips-review-2026-12-05.md).

Post-hoc answer-form check on the test set: 1 of 23 correct main answers and 1 of 23 correct control answers use only subtraction, as do 14 of 1536 and 10 of 1611 legal but wrong answers. Exhaustive search finds a subtraction-only solution for 714 of 2048 problems. Accuracy on those problems is 0.28% for main and 0.28% for control; on the rest it is 1.57% and 1.57%. The original model reached the token cap on 529 of 2048 responses; the trained arms on 0 and 0. [Review](https://github.com/BurnyCoder/evolutionary-strategies-novelty-search-llm-training/blob/main/reports/reviews/neurips-review-2026-12-05.md).

The historical scorer accepted one complete answer block even when an extra delimiter appeared. Applying the balanced-tag reading to the saved training responses changes 9 novelty-arm and 11 control-arm rewards in this training stage, including 0 changes to fixed-probe novelty eligibility. On the saved final outputs the balanced-tag difference is +0.000 percentage points (paired 95% interval -0.244 to +0.244). The novelty checkpoint alone solved 3 problems and the control alone solved 3. The post-hoc two-sided exact McNemar p-value is 1. Both decoding paths inherit a repetition penalty of 1.1. The measured checkpoints reflect the historical rewards. The outcomes of training with balanced tags are unknown. [Evidence](https://github.com/BurnyCoder/evolutionary-strategies-novelty-search-llm-training/blob/main/reports/reviews/scientific-audit-2026-11-26.md).
<!-- END GENERATED PILOT RESULTS -->

![Pilot test accuracy with problem-bootstrap intervals](reports/figures/accuracy.png)

![Continuation fresh-set accuracy with problem-bootstrap intervals](reports/figures/continuation-seed0-gen100/accuracy.png)

![Novelty share of each update and cosine between the arms' updates, continuation](reports/figures/continuation-seed0-gen100/dynamics.png)

![Pipeline architecture](reports/figures/architecture.png)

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

## Protocol and evidence

- [Preregistration](reports/preregistration.md): hypothesis, data hashes, primary metric, falsification, timing, controls and analysis.
- [Literature and source audit](docs/literature.md): LLM-specific alternatives, reuse, licenses and paper/code discrepancies.
- [Source correspondence](docs/source-conformance.md): matching equations, retained differences and differential checks against pinned upstream code.
- The [historical initialization audits](reports/initialization-audits.json) and [historical final audit](reports/final-audit.json) record the original checks. Generation-zero snapshots are missing; the [optimizer replay](reports/reviews/optimizer-replay-2026-12-05.json) re-applies the recorded updates to the pinned weights and compares the result bitwise with every saved master, so initialization is inferred from end states. The [scientific review](reports/reviews/scientific-audit-2026-11-26.md) identifies which tensors survive.
- [Hugging Face research collection](https://huggingface.co/collections/BurnyCoder/evolution-strategies-with-llm-novelty-6aeef0a424ee9d502250b8ff): model exports and the raw evidence release.
- [Publication receipt](reports/publication.json) and [remote integrity checks](reports/publication-audit.json): immutable Hub revisions, exact file hashes and verified publication timing.
- [Amended training configuration](configs/pilot.json), [data manifest](data/manifest.json), [roadmap](docs/roadmap.md).

The main endpoint is held-out greedy accuracy of the final scheduled checkpoint. The reward-only condition differs from the main arm only by the novelty term in the update coefficients. Once the first differing update separates the trajectories, the endpoint contrast combines any directed novelty effect with run-to-run divergence, which one seed pair cannot separate ([review](reports/reviews/neurips-review-2026-12-05.md)). The original checkpoint is a pretrained baseline with no task-specific updates here. Paired problem-bootstrap intervals describe uncertainty **conditional on one training seed**. They cannot establish robustness across seeds. Sampled pass@k always uses the original-test subset, including in the continuation; it is not fresh-set accuracy. Novelty reward, expression-tree diversity and harder-problem accuracy are secondary diagnostics. Results tables and figures are generated from recorded artifacts, including failures and negative findings.

## Installation

Requires Python 3.12, [uv](https://docs.astral.sh/uv/), and a CUDA-capable GPU compatible with the locked PyTorch CUDA 13 build. The initial target is an RTX 5070 laptop with 8 GB VRAM. FP32 master weights stay in system RAM; inference uses BF16 and layer-sized perturbation buffers. The tested dependency versions are in `uv.lock`; no paid cloud service is used.

```powershell
git clone https://github.com/BurnyCoder/evolutionary-strategies-novelty-search-llm-training.git
cd evolutionary-strategies-novelty-search-llm-training
uv sync --locked
Copy-Item .env.example .env
uv run pytest -q tests/test_scientific_audit.py tests/test_verification.py tests/test_analysis.py tests/test_reporting.py
```

For inspection of the completed studies, follow the [pinned restoration workflow](docs/continuation.md), then:

```powershell
uv run novelty-es verify --pilot-dir artifacts/restored/pilot --continuation-dir artifacts/restored/continuation --data-dir data --fresh-dir data/continuation --output-root output/verification
uv run novelty-es report-all --pilot-dir artifacts/restored/pilot --continuation-dir artifacts/restored/continuation --output-root output/regenerated
uv run novelty-es dashboard --run-dir artifacts/restored/pilot
```

Run the dashboard in a second terminal at `http://127.0.0.1:8765`. The training terminal and JSONL files retain complete prompts and outputs. `.env`, caches, private credentials, intermediate weights and raw run directories are ignored by Git. Models, resumable FP32 checkpoints, complete generation traces and raw evaluations are published separately to one Hugging Face collection. See the [operations guide](docs/operations.md) for checkpoints, recovery, and artifact paths. The [generated report](reports/experiment-pilot.md) and [interactive results](https://BurnyCoder.github.io/evolutionary-strategies-novelty-search-llm-training/) show all conditions and evaluation coverage.

## Method and reproducibility

Qwen2.5-0.5B-Instruct and all-MiniLM-L6-v2 are [pinned by commit](configs/pilot.json). The [synthetic generator and verifier](src/novelty_es/data.py) create witnessed problems and isolate number multisets across splits. Rejection sampling produces a nonuniform distribution. The verifier uses each supplied number exactly once, restricted Python syntax and exact rational arithmetic. The historical parser accepts a bare expression or one complete answer block and can overlook a stray delimiter in the surrounding text. The [pinned MiniLM configuration](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/blob/1110a243fdf4706b3f48f1d95db1a4f5529b4d41/sentence_bert_config.json) caps inputs at 256 WordPiece tokens including special tokens. Task fitness averages rotating training problems and fixed training probes. The historical Boolean correctness flag gates novelty. Both decoding modes inherit the [pinned Qwen repetition penalty](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct/blob/7ae557604adf67be50417f59c2c2f167def9a775/generation_config.json).

Each generation evaluates independent seeded Gaussian candidates. Task rewards are standardized across the population following ES at Scale. The main condition adds correctness-gated nearest-neighbor novelty afterwards, following ExTra's normalization order; the control uses standardized task reward alone. No second normalization or ranking removes the bonus. The coefficient γ = 1 is ExTra's reported default, which ExTra applies to each response's bonus. Here a candidate's bonus averages 16 fixed probes and is zero for incorrect probes, so the applied bonus stayed far below γ (see the generated dose check). No claim is made that γ = 1 suits ES. Candidate reconstruction starts from the FP32 master to avoid cumulative BF16 add/subtract drift. Checkpoints preserve weights, RNGs, archive, cursor, configuration and the original deadline. The same seed schedules support a paired comparison; validation never selects the primary checkpoint.

[Amendment A](reports/preregistration.md#amendment-a-source-aligned-weighting-before-either-trained-condition) supersedes the original centered-rank rule. It was published after calibration and partial original-model evaluation, before either trained condition began. The raw coefficients support use of the amended rule from the first generation. The records describe original-pretrained initialization. Generation-zero tensors were not retained; the [optimizer replay](reports/reviews/optimizer-replay-2026-12-05.json) reproduces the saved masters exactly from the pinned weights plus the recorded updates, so initialization is inferred from the end states rather than observed. The embedding/archive history is still unavailable. [Source correspondence](docs/source-conformance.md) distinguishes equations from numerical and task adaptations.

Technologies: Python, PyTorch, Transformers, Sentence Transformers, NumPy, a standard-library local HTTP dashboard, Matplotlib, and ReportLab. The default pipeline is `prepare → calibrate → original → main → reward-only → held-out evaluation → report`. Details, deviations and experiment outcomes live in `docs/` and `reports/` rather than duplicated prose. See [NOTICE](NOTICE) for adapted code attribution and [LICENSE](LICENSE) for source terms.

## Audit tools (2026-12-05, extended 2026-12-06)

```powershell
uv run python scripts/replay_updates.py --pilot-dir artifacts/restored/pilot --continuation-dir artifacts/restored/continuation --calibration artifacts/pilot/calibration.pt --output reports/reviews/optimizer-replay-2026-12-05.json
uv run python scripts/recompute_headlines.py --pilot-dir artifacts/restored/pilot --continuation-dir artifacts/restored/continuation --data-dir data --fresh-dir data/continuation --output reports/reviews/independent-checks-2026-12-05.json
uv run python scripts/audit_upstream.py --countdown-output reports/reviews/countdown-reward-differences-2026-12-05.json
uv run python scripts/compare_bootstraps.py --pilot-dir artifacts/restored/pilot --continuation-dir artifacts/restored/continuation --output reports/reviews/bootstrap-agreement-2026-12-06.json
```

The replay needs the GPU and PyTorch build recorded in `experiment.json` for bitwise agreement; it performs element-wise updates only, with no model inference. The recomputation imports nothing from `novelty_es`. The bootstrap comparison runs all five copies of the registered paired bootstrap in the repository, including the one in the recomputation, on the raw records, and compares them with the recorded intervals. `report-all` then writes the [review](reports/reviews/neurips-review-2026-12-05.md) from these records. The calibration file exists only in the original run directory.

## Next steps

- [ ] Placebo arm with shuffled novelty values, to measure run-to-run divergence directly.
- [ ] Register a larger novelty weight or a per-probe bonus so novelty is a material share of each update.
- [ ] Add independent seed pairs before any claim about seed robustness.
- [ ] Ablate the 0.1 legality credit and add stronger untrained baselines (longer token budget, reasoning prompt).
- [ ] Save per-generation embedding archives so every novelty distance can be recomputed.
