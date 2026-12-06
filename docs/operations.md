# Inspecting the completed pilot and historical execution

For the current correction/reproduction workflow, use the [read-only restoration, verification and staged reporting commands](continuation.md). No new training, resumed training or inference is part of this audit. The launch, resume and original publication tools below describe historical behavior; the existing allowances have expired.

Run commands from the repository root. `uv sync --locked` installs the locked dependencies; Python is constrained to the 3.12 series. Copy `.env.example` to `.env`; the local cache path does not replace your Hugging Face authentication location. Project logging does not intentionally include authentication tokens; keep credentials out of published artifacts.

`uv run novelty-es prepare` verifies existing data hashes or constructs the registered synthetic data if absent. `uv run novelty-es download` downloads the pinned model and embedding revisions without running them. Tests use small local stand-ins and synthetic tensors rather than the research language models: `uv run pytest`.

`uv run novelty-es dashboard` serves read-only local metrics on `127.0.0.1:8765`. Start this in a separate terminal. `uv run novelty-es run` starts the calibration clock, freezes the common generation count from measured timings, evaluates the original checkpoint, trains the main and reward-only arms, evaluates final checkpoints, and generates reports. The same run command resumes the same directory and deadline. Do not run two writers on the same directory. The CLI refuses dirty source before a new experiment.

## Artifact map

| Path under `artifacts/pilot` | Role |
|---|---|
| `experiment.json` | Registered and effective configuration, provenance, absolute deadline, phase state and failures |
| `calibration.json` | Measured costs and frozen common generation count |
| `events.jsonl` | Timestamped complete prompts, partial decoding texts, complete responses and phase events |
| `{condition}/checkpoint.pt` | Last fully committed generation, FP32 masters, RNG state, archive, cursor and counters |
| `{condition}/pending.pt` | Completed candidates in the unfinished generation |
| `{condition}/metrics.json` | Committed generation curves |
| `{condition}/evaluation.json` | Raw per-problem and per-sample outcomes, resumable at batch boundaries |
| `{condition}/model/` | Hugging Face-compatible final export and generated model card |
| `summary.json` | Canonical estimates, intervals, completion flags and selected fixed examples |

Both `main` and `reward_only` compute probe embeddings. Archive histories differ because they arise from different policies; the cost categories and candidate/prompt schedules are matched. Generation counts, not realized wall time or output token lengths, are matched. All comparisons disclose token and runtime differences.

Interrupted generations restore the last master and replay only unfinished candidates before applying the update once. A crash during checkpoint serialization leaves the previous checkpoint valid. A reboot does not restore a process automatically: restart `uv run novelty-es run`; downtime still consumes the original allowance. For a long unattended run, keep the laptop powered and prevent sleep using the operating system's normal power settings.

`uv run novelty-es report` regenerates Markdown, figures, the interactive static page, model-card text and `output/pdf/novelty-es-pilot.pdf`. The PDF must be visually inspected before final delivery. `uv run novelty-es publish` uploads model exports and a narrowly allowlisted set of raw evidence to one Hugging Face collection. GitHub publication uses normal meaningful commits and feature pull requests. GitHub Pages deploys `docs/site` through the included workflow.

The evidence release includes the final FP32 `checkpoint.pt` files, original/amended configuration records, raw traces and audits. It excludes active `pending.pt` files and incidental local files; the recovery release also retains the interrupted attempt's pending files under `restart-parent/`. Publication hashes the explicit evidence set into `artifact-manifest.json` and records immutable Hub commit IDs in `published.json`; the latter receipt should accompany the GitHub result release. The manifest excludes itself and the later receipt. The generated dataset card explains the file roles and limitations. See the [Hub upload API](https://huggingface.co/docs/huggingface_hub/en/package_reference/hf_api#huggingface_hub.HfApi.upload_folder) and [dataset-card format](https://huggingface.co/docs/hub/datasets-cards).

After upload, `uv run python scripts/verify_publication.py` checks the immutable Hub revisions, exact remote file sets, sizes, hashes and research-collection membership. Large files are checked against server SHA-256 metadata; small files are downloaded at the recorded revision and hashed directly. It records the upload receipts and verification time in `reports/publication.json` and `reports/publication-audit.json`, including whether publication verification remained within both the final-phase and absolute allowances.

The historical `scripts/verify_results.py` writes `final-audit.json` into a run and requires earlier initialization-audit flags. It is retained for provenance, not used as the independent verification entry point. Use `novelty-es verify` or the zero-import CPU-only [`scripts/independent_cpu_audit.py`](../scripts/independent_cpu_audit.py) with explicit source/output paths instead. Generation-zero tensors were overwritten by later checkpoints, so their equality cannot be observed. `scripts/replay_updates.py` instead re-applies every recorded coefficient vector with its seeds to the pinned weights and compares the result bitwise with the saved masters ([record](../reports/reviews/optimizer-replay-2026-12-05.json)). Final export equality can be checked directly on CPU ([2026-12-06 CPU audit](../reports/reviews/independent-audit-2026-12-06.md)).

Reports distinguish positive novelty from a bonus that actually changes candidate update weights in FP32. This is a descriptive calculation on the observed populations, documented in [analysis notes](../reports/analysis-notes.md); it does not replay an alternative training trajectory. Token counts distinguish committed training/evaluation rows from all final response events in the trace, including logged abandoned work. Missing evaluation denominators and the limitations of degenerate bootstrap intervals remain explicit.

Extra local storage is available at `D:\AI\evolutionary-strategies-novelty-search-llm-training`. The active pilot keeps its existing paths; completed, stable artifacts can be copied there with SHA-256 verification. Do not move active checkpoints or open them for a long backup copy while the training writer may atomically replace them. Use the extra disk for subsequent model archives and larger studies after the first report is published.

## Failure handling

Out-of-memory batch fallback is permitted only by the registered mechanical rule. Other failures are recorded and investigated; no silent seed changes or schedule extensions. Unfinished conditions may have partial evaluations but cannot support the registered final-checkpoint comparison. Model execution is local and uses `trust_remote_code=False`. Checkpoints are loaded with PyTorch's weights-only mechanism and must come from this project. No generated expression is evaluated as Python code.

## Implementation sources

The [literature audit](literature.md) records mathematical and licensing provenance. API references appear in module docstrings. Atomic replacement uses Python `os.replace`; deterministic noise uses explicit PyTorch generators; inference and chat templates use the pinned Transformers release; normalized embeddings use Sentence Transformers. Rendering uses Matplotlib and ReportLab. The dashboard uses the Python standard library with an explicit route allowlist and a loopback-only bind.
