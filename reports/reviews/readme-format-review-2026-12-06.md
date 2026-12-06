# README format review, 2026-12-06

Scope: one bounded review of the restructured `README.md` against the README section of the project specification. It checks the new generated overview ([`overview.py`](../../src/novelty_es/overview.py)) and confirms that no earlier README content was lost. No training, resumed training or model inference was run. Every new number comes from `novelty-es report-all`, which reads the per-study summaries, the frozen configurations, the hashed datasets and each run's `metrics.json`.

## Format checklist

| Specification item | Where it is now |
| --- | --- |
| Short description: how it works, motivation, method, novelty, features, technologies | Opening paragraphs |
| Links to sources the work builds on | Inline links, plus "Built on" under "Protocol, evidence and sources"; all URLs come from the [literature audit](../../docs/literature.md) |
| Highlights of positive and negative results | Generated `HIGHLIGHTS` block, each bullet labelled positive or negative |
| Whole paper as an X/Twitter image | [`x-post.png`](../figures/overview/x-post.png), generated |
| Whole paper as a conference poster | [`poster.png`](../figures/overview/poster.png), generated |
| Architecture diagrams and graph visualization | Architecture PNG and the mermaid graph |
| Images and video | Accuracy, training and dose figures, plus one generated training animation per study (`training.gif`) |
| Interactive visualizations | Links to both GitHub Pages dashboards and the live loopback dashboard. A README cannot run scripts. |
| Side-by-side better/worse comparisons | Generated per-study tables: condition columns, main−control and main−original contrasts |
| Concrete inputs and outputs against ground truth | Generated `EXAMPLES` block. The first problems in fixed file order, with the prompt, the private witness, each condition's answer, its exact value and a verdict. |
| Layman and expert explanations | "In plain terms" and "For specialists" |
| Methodology (model, data, training, evaluation) and usage | "Methodology" and "Installation and usage" |
| Eval table for methods, baselines, controls, ablations | Generated result blocks and comparison tables. Executed: baseline (original model) and control (reward-only ES). The text states that no ablation, random-control or seed-sensitivity run exists. |
| Data flow when running | "What happens when you run it", checked against [`pilot.py`](../../src/novelty_es/pilot.py) and the [operations guide](../../docs/operations.md) |
| Features and technologies | "Features and technologies" |
| Run matrix (also required by the work order) | Generated `RUN MATRIX` block. Planned rows are marked "to be registered". |
| Install, setup, replication | Install block, the read-only reproduction commands, and the historical run commands restored from commit `888673f` |
| To-do list | "To-do", now including the roadmap's TinyStories item |
| No AI statement in the README | None present; the statement stays in the papers |

## Content preservation

Every old sentence, link, figure and command block was checked against the new README, outside generated blocks, with a sentence-level comparison. The only differences are intentional:
- Two bold paragraph labels became headings.
- "results below" became "results above", because the result blocks moved.
- "Method and reproducibility" was renamed "Methodology".
- The pipeline sentence moved into the data-flow section.

No link was removed. No GIF or video existed in the repository or its history, and none appeared in the README, so the animations are new rather than kept.

## Issues found and fixed during this review

- The first card and poster drafts overlapped wrapped text, because line heights were estimated. Text blocks are now placed under the measured extent of the previous block. Long tick and bar labels were shortened, and a duplicated diagram title was removed.
- The animation's last panel title was clipped. It was shortened.
- "One seed pair per study" could be read as two independent seed pairs. The continuation extends the pilot's arms, and the wording now says so.
- The planned rows of the run matrix named evaluation sets that no registration fixes. They now say "to be registered".
- The README said the project "publishes every response, coefficient and checkpoint". Only the final checkpoints are published; generation-zero tensors are missing. The sentence now lists generation traces, raw evaluations, update coefficients and final checkpoints.
- The novelty description said "remembered correct answers". It now matches the implementation and ExTra: correct answers held in memory or given by sibling candidates.
- The comparison caption said the original model's hard accuracy and pass@k are "reused from the pilot". It now names the continuation and adds probe results, matching the [restoration notes](../../docs/continuation.md).

## Found after this review

- The pull-request review ([PR #33](https://github.com/BurnyCoder/evolutionary-strategies-novelty-search-llm-training/pull/33)) found that `report-all` raised `KeyError` when a study had a summary but no held-out results, for example an unfinished continuation control. `write_overview` now writes an explicit "Overview not generated" note into the three blocks, skips the summary figures and returns. A test with an unfinished control covers this.

## Checks

- `tests/test_overview.py` passes; the full suite is recorded in [progress](../progress.md). The tests check four things:
  - the marker helper;
  - byte equality of the committed result blocks with a refresh from the committed summaries;
  - the absence of hand-typed percentages outside generated blocks;
  - the generated tables, examples, figures and animations.
- A staged `report-all` with `SOURCE_DATE_EPOCH` set to 2026-12-06 left every existing report, summary, figure, paper, site file and release card byte-identical; only the README and the four new figures differ. No Hugging Face card changed, so no Hub publication is needed.
- `scripts/verify_scientific_release.py`, run against the staged release with the 2026-12-05 verification record, matched both studies.
- `scripts/check_citations.py` found no missing local link. Every external URL in the README returned HTTP 200 on 2026-12-06.

## Remaining limits

- The examples show the first fixed-order problems. They show behaviour, not representative accuracy; the tables give the accuracy.
- The card, the poster and the comparison tables restate single-seed results. Their captions keep the problem-bootstrap scope.
