# Independent CPU-Only Fact-Check and Evidence Audit (2026-12-06)

Author: Libor "Burny" Burian · Hypercurious Lab · `burian.lib@gmail.com`  
Audit date: `2026-12-06` · Generated UTC: `2026-12-06T20:13:31.677095+00:00`  
Machine-readable receipt: [independent-audit-2026-12-06.json](independent-audit-2026-12-06.json) · Zero-package-import script: [independent_cpu_audit.py](../../scripts/independent_cpu_audit.py)

## 1. Scope, Protocol, and Limits

- **Independent from prior audits:** Prior audit memos ([scientific-audit-2026-11-26.md](scientific-audit-2026-11-26.md), [claim-map-2026-12-05.md](claim-map-2026-12-05.md), [neurips-review-2026-12-05.md](neurips-review-2026-12-05.md)) were treated strictly as claims to test rather than authorities. All raw datasets, restored run evaluations, training metrics, full `events.jsonl` logs, FP32 checkpoints, exported BF16 `safetensors`, code, math, papers, model/dataset cards, interactive UI, documentation, upstream repositories, and external URLs were checked independently from primary sources.
- **Strict CPU-only execution (`CUDA_VISIBLE_DEVICES=""`):** Zero GPU kernels, zero model inference, zero training, and zero resumed runs were executed. Every numerical verification in [independent-audit-2026-12-06.json](independent-audit-2026-12-06.json) was computed by [independent_cpu_audit.py](../../scripts/independent_cpu_audit.py) with zero imports from `novelty_es`.
- **Retained limits:** Generation-zero weights and the full per-generation embedding/archive history remain unretained in archived artifacts; the 2026-12-05 GPU [optimizer replay](optimizer-replay-2026-12-05.json) was not re-run (GPU prohibited) and does not restore the embedding/archive trajectory. Frozen records ([preregistration.md](../preregistration.md), [preregistration-continuation.md](../preregistration-continuation.md), [preregistration-recovery.md](../preregistration-recovery.md), [publication.json](../publication.json), [publication-continuation-seed0-gen100.json](../publication-continuation-seed0-gen100.json), [data/manifest.json](../../data/manifest.json), and [data/continuation/manifest.json](../../data/continuation/manifest.json)) were preserved untouched.

## 2. Independent Dataset and Witness Verification

All five frozen splits matched their manifest SHA-256 hashes, passed exact rational witness evaluation (`13,824` / `13,824`), and exhibited `0` multiset collisions across all splits. Exhaustive subtraction-only solvability checks found `714` subtraction-solvable problems in `test` and `759` in `fresh`.

| Split | Count | SHA-256 matches manifest | Exact witnesses valid | SHA-256 (prefix) |
| --- | ---: | :---: | ---: | --- |
| `train` | 8,192 | `True` | 8,192/8,192 | `e9da161d8527e235...` |
| `validation` | 512 | `True` | 512/512 | `f32637cfe3d69c14...` |
| `test` | 2,048 | `True` | 2,048/2,048 | `3c633196fd0aad95...` |
| `hard` | 1,024 | `True` | 1,024/1,024 | `8ae74795b99bbf3a...` |
| `fresh` | 2,048 | `True` | 2,048/2,048 | `9708e05330938a72...` |

## 3. CPU-Only FP32 Master vs. Exported BF16 Safetensors Audit

Across all four archived trained models (`1,160` tensors total, `494,032,768` unique parameter elements per model), casting the saved CPU FP32 master tensors in `checkpoint.pt` to `bfloat16` matched the exported `model.safetensors` tensors with `0` mismatches and `0` key differences. All four exported `generation_config.json` files inherit `repetition_penalty = 1.1` from [Qwen/Qwen2.5-0.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct/blob/7ae557604adf67be50417f59c2c2f167def9a775/generation_config.json), and all four `config.json` files confirm 24 layers, hidden size 896, 14 query heads, 2 KV heads, and `tie_word_embeddings = true`.

| Study & arm | Gen | Tensors (master/export) | BF16 exact mismatches | `repetition_penalty` | Archive probes / embeddings |
| --- | ---: | ---: | ---: | ---: | ---: |
| `pilot` / `main` | 19 | 290 / 290 | 0 | 1.1 | 4 / 17 |
| `pilot` / `reward_only` | 19 | 290 / 290 | 0 | 1.1 | 3 / 15 |
| `continuation` / `main` | 100 | 290 / 290 | 0 | 1.1 | 8 / 34 |
| `continuation` / `reward_only` | 100 | 290 / 290 | 0 | 1.1 | 8 / 33 |

## 4. Independently Recomputed Evaluations and Paired Statistics

Every raw response across all evaluation sets (greedy `test`, `fresh`, `hard`, `probes`, and 16-sample `sampled` over 256 `test` problems) matched stored historical labels with `0` mismatches and `0` balanced-tag evaluation discrepancies.

### 4.1 Evaluation accuracy, validity, truncation, and sampled metrics

| Study | Arm | Primary split accuracy (correct/n) | Legal valid | Truncated | Sub-only correct | Sub-only legal-wrong | Hard accuracy (valid) | Sampled pass@1 / pass@8 / structs |
| --- | --- | --- | ---: | ---: | ---: | ---: | --- | --- |
| `pilot` (`test`) | `original` | 0.29% (6/2048) | 29.30% | 529 | 0 | 0 | 0.10% (10.64%) | 0.12% / 0.89% / 0.0156 |
| `pilot` (`test`) | `main` | 1.12% (23/2048) | 76.12% | 0 | 1 | 14 | 0.00% (2.05%) | 0.27% / 2.06% / 0.0391 |
| `pilot` (`test`) | `reward_only` | 1.12% (23/2048) | 79.79% | 0 | 1 | 10 | 0.10% (3.52%) | 0.22% / 1.67% / 0.0312 |
| `continuation` (`fresh`) | `original` | 0.24% (5/2048) | 29.74% | 531 | 0 | 0 | 0.10% (10.64%) | 0.12% / 0.89% / 0.0156 |
| `continuation` (`fresh`) | `main` | 7.37% (151/2048) | 95.75% | 0 | 144 | 1389 | 0.39% (72.56%) | 2.27% / 10.66% / 0.1992 |
| `continuation` (`fresh`) | `reward_only` | 7.71% (158/2048) | 95.85% | 0 | 150 | 1550 | 0.88% (76.46%) | 2.47% / 11.95% / 0.2188 |

Continuation also evaluated the gen-19 parent checkpoints on `fresh` (`parent_main`: 1.17%, 24/2048; `parent_reward_only`: 1.27%, 26/2048) and re-evaluated the gen-100 arms on `test` (`main`: 6.59%, 135/2048; `reward_only`: 7.18%, 147/2048).

### 4.2 Paired comparisons (10,000 problem-bootstrap replicates, seed `20261107`, exact two-sided McNemar)

| Study | Comparison | Difference | 95% problem-bootstrap CI | Discordant (A-only / B-only) | Exact McNemar `p` |
| --- | --- | ---: | --- | :---: | ---: |
| pilot (`test`) | main - reward_only (primary) | +0.00 pp | [-0.24 pp, +0.24 pp] | 3 / 3 | `1.0000` |
| pilot (`test`) | main - original | +0.83 pp | [+0.44 pp, +1.27 pp] | 19 / 2 | `0.0002` |
| pilot (`test`) | reward_only - original | +0.83 pp | [+0.39 pp, +1.27 pp] | 19 / 2 | `0.0002` |
| continuation (`fresh`) | main - reward_only (primary) | -0.34 pp | [-1.03 pp, +0.34 pp] | 21 / 28 | `0.3916` |
| continuation (`fresh`) | main - original | +7.13 pp | [+5.96 pp, +8.30 pp] | 151 / 5 | `1.633e-38` |
| continuation (`fresh`) | reward_only - original | +7.47 pp | [+6.30 pp, +8.69 pp] | 158 / 5 | `1.591e-40` |
| continuation (`fresh`) | main - parent_main | +6.20 pp | [+4.93 pp, +7.42 pp] | 149 / 22 | `2.266e-24` |
| continuation (`fresh`) | reward_only - parent_reward_only | +6.45 pp | [+5.18 pp, +7.71 pp] | 157 / 25 | `1.408e-24` |
| continuation (`test`) | main - reward_only (secondary) | -0.59 pp | [-1.17 pp, -0.05 pp] | 12 / 24 | `0.0652` |

Continuation difference-in-changes on `fresh` (`(main - parent_main) - (reward_only - parent_reward_only)`): -0.24 pp, 95% problem-bootstrap CI `[-0.98 pp, +0.49 pp]`.

## 5. Training Coefficient Audit, FP32 Cosine Rounding Residue, and Balanced-Tag Events Audit

| Metric | Pilot (19 gens) | Continuation (100 gens) |
| --- | ---: | ---: |
| Max reconstructed candidate-weight error | `0.0e+00` | `0.0e+00` |
| Cumulative train tokens (`main` / `reward_only`) | 798,675 / 814,802 | 3,121,272 / 3,249,607 |
| Main candidates with novelty > 0 (total) | 15 | 225 |
| — Material novelty (`>= 1e-5`) | 14 | 172 |
| — Tiny FP32 cosine rounding residue (`0 < n < 1e-5`) | 1 | 53 |
| Main weight-changed candidates (gens) | 14 (9 gens) | 182 (79 gens) |
| — Weight changes caused by `< 1e-5` residue (~1 ULP) | 0 | 10 |
| Mean / max novelty norm share | 0.18% / 1.16% | 0.28% / 1.32% |
| Max single-candidate novelty bonus | 0.0625 | 0.0625 |
| Common-shift share of novelty norm | 20.16% | 26.67% |
| First differing weight generation | gen 2 | gen 2 |
| Final-generation / cumulative weight cosine | 0.8564 / 0.9161 | 0.3204 / 0.6088 |
| Direct novelty-vector share of `w_main - w_ctrl` | 0.97% | 0.47% |
| Deduplicated `events.jsonl` train responses | 54,720 | 233,280 |
| Balanced-tag train reward changes (`main` / `reward_only`) | 9 / 11 | 39 / 37 |
| Balanced-tag fixed-probe gate changes (`main` / `reward_only`) | 0 / 0 | 0 / 1 |

Two subtle empirical facts emerged from independent verification:

1. **Control-only fixed-probe gate change:** Across all `54,720` pilot and `233,280` continuation deduplicated training responses, balanced-tag regrading altered `0` pilot and `0` continuation fixed-probe novelty-eligibility gates in `main`. The sole continuation fixed-probe gate change occurred in `reward_only` gen 79 cand 20 (`train-03770`), where `gamma = 0` so novelty did not enter candidate weights.
2. **FP32 cosine rounding residue:** Identical L2-normalized float32 embeddings can satisfy `1 - e·e ≈ 1.79e-7`, yielding per-candidate probe averages around `1.12e-8` (`< 1e-5`). In the pilot, `1` of `15` positive-novelty main candidates was `< 1e-5` residue and underflowed in float32 addition (`14` weight changes). In the continuation, `53` of `225` positive-novelty main candidates were `< 1e-5` residue: `43` underflowed and `10` shifted float32 weights by ~1 ULP (`172` material + `10` tiny = `182` weight-changed candidates across `79` generations).

## 6. Upstream Source Code, Paper, and External Link Fact-Check

- **ES at Scale (`VsonicV/es-at-scale` at commit `574a9d134da1ffce2a8bb812019899e5c96b588a`):** Direct inspection of [`archive/es_fine-tuning_countdown.py#L329-L330`](https://github.com/VsonicV/es-at-scale/blob/574a9d134da1ffce2a8bb812019899e5c96b588a/archive/es_fine-tuning_countdown.py#L329-L330) proved that `rewards_tensor` is a NumPy array (`np.array(rewards, dtype=np.float32)`), so `.std()` uses `ddof=0`—matching [`es_trainer.py#L389`](https://github.com/VsonicV/es-at-scale/blob/574a9d134da1ffce2a8bb812019899e5c96b588a/es_at_scale/trainer/es_trainer.py#L389), [`reward_shaping.py`](https://github.com/VsonicV/es-at-scale/blob/574a9d134da1ffce2a8bb812019899e5c96b588a/es_at_scale/utils/reward_shaping.py), and our [`optimizer.py`](../../src/novelty_es/optimizer.py). Prior repository docs ([docs/source-conformance.md](../../docs/source-conformance.md) and [claim-map-2026-12-05.md](claim-map-2026-12-05.md)) had fabricated a `torch.std` (`ddof=1`, `1.7%`) discrepancy. Also verified [`countdown_grader.py#L78-L111`](https://github.com/VsonicV/es-at-scale/blob/574a9d134da1ffce2a8bb812019899e5c96b588a/es_at_scale/reward_function/countdown_grader.py#L78-L111), [`train.py#L71`](https://github.com/VsonicV/es-at-scale/blob/574a9d134da1ffce2a8bb812019899e5c96b588a/es_at_scale/train.py#L71), and [`LICENSE.txt`](https://github.com/VsonicV/es-at-scale/blob/574a9d134da1ffce2a8bb812019899e5c96b588a/LICENSE.txt) (Academic Public License, noncommercial research scope permitted).
- **ExTra ([arXiv:2606.24994](https://arxiv.org/abs/2606.24994), `allen4747/extra` at `ea53e68036356f8f276e261e886fbbc102633be3`, Apache-2.0):** Verified Sec. 4.1, Eqs. 1–2, Appendices B.3 & D.1, Table 7, and [`curiosity_memory.py`](https://github.com/allen4747/extra/blob/ea53e68036356f8f276e261e886fbbc102633be3/verl/recipe/extra/curiosity_memory.py), [`extra_core_algos.py`](https://github.com/allen4747/extra/blob/ea53e68036356f8f276e261e886fbbc102633be3/verl/recipe/extra/extra_core_algos.py), and [`extra_ray_trainer.py`](https://github.com/allen4747/extra/blob/ea53e68036356f8f276e261e886fbbc102633be3/verl/recipe/extra/extra_ray_trainer.py).
- **Base model, embedder, and papers:** Verified Qwen2.5-0.5B-Instruct [`generation_config.json`](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct/blob/7ae557604adf67be50417f59c2c2f167def9a775/generation_config.json), `all-MiniLM-L6-v2` [`sentence_bert_config.json`](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/blob/1110a243fdf4706b3f48f1d95db1a4f5529b4d41/sentence_bert_config.json), all 25 cited arXiv papers, [`PMC9447366`](https://pmc.ncbi.nlm.nih.gov/articles/PMC9447366/), [PMLR v306 `lee26ay`](https://proceedings.mlr.press/v306/lee26ay.html), and [Vershynin *High-Dimensional Probability*](https://www.math.uci.edu/~rvershyn/papers/HDP-book/HDP-1.pdf) (Theorem 3.1.1 & Remark 3.2.5).
- **External URL reachability:** 133 of 134 unique external HTTPS URLs across tracked files returned HTTP 200. The sole HTTP 403 was Taylor & Francis automated bot blocking on Hoenig & Heisey (2001) DOI [`10.1198/000313001300339897`](https://doi.org/10.1198/000313001300339897), which was independently verified as valid via the [Crossref API](https://api.crossref.org/works/10.1198/000313001300339897).

## 7. Confirmed Errors Found and Fixed in This Audit

| # | Category | Affected files | Error found | Fix applied |
| ---: | --- | --- | --- | --- |
| 1 | Math error | [`optimizer.py`](../../src/novelty_es/optimizer.py), [`reporting.py`](../../src/novelty_es/reporting.py), [`source-conformance.md`](../../docs/source-conformance.md) | Claimed `E[c * sum_i eps_i] = (1/N) * E[sum_i b_i eps_i]` assuming `eps_i ⊥ b_j` for `j != i`. False because `CorrectMemory.score` couples siblings within a generation (counterexample: `N=2, P=1`, empty history, identical correct embeddings gives `0`; general `N` gives `(1 - Np)/(N(1 - p))`). | Replaced with exact algebra of the common-shift mean term and the counterexample in code docstrings, PDF papers, experiment reports, and conformance docs. |
| 2 | Fabricated upstream claim | [`source-conformance.md`](../../docs/source-conformance.md), [`claim-map-2026-12-05.md`](claim-map-2026-12-05.md) | Claimed ES at Scale `archive/es_fine-tuning_countdown.py#L330` uses `torch.std` (`ddof=1`, ~1.7% difference). Direct source inspection showed L329 uses `np.array(..., dtype=np.float32)` (`ddof=0`). | Corrected `source-conformance.md` and `optimizer.py` docstring; added a dated errata banner to historical `claim-map-2026-12-05.md`. |
| 3 | Code bug (label swap) | [`overview.py`](../../src/novelty_es/overview.py) | Line 91 unpacked `ORDER = ('original', 'reward_only', 'main')` as `original, main, control`, swapping `main` and `reward_only` truncation counts in `build_overview_data()`. | Corrected unpacking to `original, control, main` and fixed `plot_poster()` mean line to use continuation dose `mean_share`. |
| 4 | Code bugs (config & verification) | [`models.py`](../../src/novelty_es/models.py), [`novelty.py`](../../src/novelty_es/novelty.py), [`analysis.py`](../../src/novelty_es/analysis.py), [`verification.py`](../../src/novelty_es/verification.py), [`evidence_trace.py`](../../src/novelty_es/evidence_trace.py), [`replay.py`](../../src/novelty_es/replay.py), [`restart.py`](../../src/novelty_es/restart.py), [`cli.py`](../../src/novelty_es/cli.py) | `models.py` hardcoded `top_p=1.0` instead of `sampled_top_p`; `novelty.py` allowed `capacity < 1`; `analysis.py:_cosine` produced `1.0000000000000002`; `verification.py` lacked `seed` param and flat-quality guard; `evidence_trace.py` defaulted `first_divergence` to `0` and assumed list `eos_token_id`; `replay.py` used float `!=` (missing `-0.0/+0.0`); `restart.py` bypassed Windows retry helper; `cli.py prepare` did not check `data/continuation/manifest.json`. | Fixed all eight defects and added unit/regression tests. |
| 5 | Continuation copy bleeds & chronology | [`reporting.py`](../../src/novelty_es/reporting.py), [`audit_reporting.py`](../../src/novelty_es/audit_reporting.py) | Continuation report, PDF, and cards leaked `'pilot'`/`'test'`/`'measured below'`/`'1 changes'`, inverted `initial_code_revision` (`93a409e9`) vs. `training_code_revision` (`66884b2e`), leaked unverified `recovery.preserved_exactly` when `include_historical_assertions=False`, omitted `data_seed` in bootstrap calls, and duplicated `interval_scope` in HF dataset cards. | Fixed stage-aware phrasing, renamed continuation revision keys chronologically (`pre_restart_continuation_code_revision` before `recovery_code_revision`), stripped `preserved_exactly` when assertions are disabled, propagated `data_seed`, deduplicated dataset cards, and added arm-specific probe-gate & `< 1e-5` FP32 cosine noise disclosures. |
| 6 | PDF layout & citations | [`reporting.py`](../../src/novelty_es/reporting.py) | Stretched `architecture.png` aspect ratio, hardcoded `γ = 1.0`, uncaptioned figures, unnumbered references missing inline `[11]–[18]`, missing continuation reuse disclosure under the diagnostic table, orphaned 3-line pilot page 8, and unguarded `evidence_url`. | Preserved true aspect ratio (`6.6 x 2.74 in`), used `config['novelty_weight']`, added figure captions 1–4, numbered references `[1]–[18]` with inline links, added continuation budget note, tightened spacing to eliminate the orphan page, guarded `evidence_url`, and updated the paper-only AI statement to credit Codex, Claude Code, and Antigravity. |
| 7 | Interactive UI & dashboard | [`web/index.html`](../../web/index.html), [`dashboard.py`](../../src/novelty_es/dashboard.py) | `dynamicsChart` x-ticks were misaligned with gen 1, negative cosines were clamped via `Math.max(0, ...)`, continuation displayed `'test problem'` instead of `'fresh problem'`, and live dashboard mode omitted `narrative` (leaving broken `#review-link`). | Fixed x-tick mapping (`i/(maxX-1)`), preserved negative cosines with dashed zero line and null breaks, made problem heading split-aware, added live `_build_narrative(summary)`, and formatted UTC ISO deadline and `repetition_penalty`. |
| 8 | Documentation & metadata links | [`README.md`](../../README.md), [`AGENTS.md`](../../AGENTS.md), [`docs/`](../../docs/continuation.md), [`reports/`](../all-experiments.md) | `AGENTS.md` referenced stale `'rank'` tests; `experiment-continuation-interrupted.md` was orphaned; `docs/source-conformance.md` link was promised but absent; `experiment-*.md` / `all-experiments.md` / cards omitted author/affiliation or key web citations; `neurips_review.py` misdescribed `calibration_validation` timing and threshold logic. | Updated all docs/generators, linked `source-conformance.md`, `experiment-continuation-interrupted.md`, `independent-audit-2026-12-06.md`, glossary, and full web citations, and ensured zero hand-typed empirical numbers. |

## 8. Verified-Accurate Claims (No Scientific Reversal)

All headline empirical outcomes remained unchanged after independent recomputation:

- **Pilot (`test`, 19 gens):** `main` and `reward_only` tied at 1.12% (23/2048), up +0.83 pp over `original` (0.29%, exact McNemar `p = 0.0002213`), with paired difference +0.00 pp (95% CI `[-0.24 pp, +0.24 pp]`, `p = 1.0000`).
- **Continuation (`fresh`, 100 gens):** `main` scored 7.37% (151/2048) vs. `reward_only` 7.71% (158/2048); paired difference -0.34 pp (95% CI `[-1.03 pp, +0.34 pp]`, exact McNemar `p = 0.3916`), inconclusive on seed 0.
- **Answer-form convergence:** Both gen-100 arms converged to subtraction-only expressions on the majority of correct (`144/151` `main`, `150/158` `reward_only`) and legal-wrong (`1389/1810` `main`, `1550/1805` `reward_only`) `fresh` answers.
