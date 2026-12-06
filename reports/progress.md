# Audit progress, 2026-11-26

Both primary comparisons, the change contrast, secondary measures and grading discrepancies have been reconstructed from the saved responses. The complete input hashes, surviving tensor exports and public chronology have been verified. The [scientific review](reviews/scientific-audit-2026-11-26.md) and [claim map](reviews/claim-map-2026-11-26.md) document the counterfactual and reproducibility limits.

The [papers](reviews/paper-layout-2026-11-26.json), [static and live dashboards](reviews/dashboard-2026-11-26.json), [local tests](reviews/tests-2026-11-26.json) and [CI runs](reviews/ci-2026-11-26.json) passed their checks. The [Hub receipt](reviews/publication-2026-11-26.json) records the dated files and predecessor object signatures. The [deployment receipt](reviews/deployment-2026-11-26.json) gives the checked public GitHub and Pages hashes.

The [first Pages workflow](https://github.com/BurnyCoder/evolutionary-strategies-novelty-search-llm-training/actions/runs/45821799712) initially found zero matching upload artifacts. Its retry found two. A [fresh deployment of the same merge](https://github.com/BurnyCoder/evolutionary-strategies-novelty-search-llm-training/actions/runs/45822169417) succeeded. Both hosted dashboards served their staged HTML and data.

# NeurIPS-style review, 2026-12-05

Done: an independent audit that treats earlier audits as claims to check.
- Separately written code (`scripts/recompute_headlines.py`, with no project imports) recomputes every primary count, interval, exact test and pass@k, the training coefficients and the leakage checks from raw records.
- A GPU replay of all recorded optimizer updates compares the pinned base weights plus the recorded updates with every saved master. All matched bit for bit and all negative controls failed ([replay record](reviews/optimizer-replay-2026-12-05.json)).
- Post-hoc analyses add the novelty dose, arm divergence and answer forms to every report, paper, card and the site.
- The pinned ES at Scale Countdown reward is compared on fixed answers.

The [generated review](reviews/neurips-review-2026-12-05.md) and [claim map](reviews/claim-map-2026-12-05.md) hold the results. No training, resumed training or model inference was run. The only GPU work was element-wise replay of recorded updates.

Errors this audit found in its own first drafts, all fixed before publication:
- The first draft said both arms converged to subtraction-only templates. That holds only at generation 100; at the pilot's generation 19 such answers are rare. Answer-form sentences are now decided per study from the recorded counts.
- The first leakage count included calibration-validation prompts. Those prompts time generation from the unperturbed master after the synthetic calibration update is saved, so no update uses them. They are now reported separately from training exposure.
- The first replay calibration check used float64 centered ranks. Revision `ddcd928` computed them in float32, and only the verbatim expression reproduces the saved state.
- The first common-bonus wording said a shared bonus carries no expected signal. Because the shared part is the population mean of the candidates' own bonuses, it carries 1/N of the expected novelty update.
- A cited book URL now serves only a link-update notice, so the stable first-edition URL is cited instead. The first architecture diagram had arrows crossing boxes and was redrawn.

Regenerating both releases changed no previously recorded value; only new analyses and the report date differ. `novelty-es verify` found the source files unchanged and the reused evaluations matching ([record](reviews/verification-2026-12-05.json)). The release verifier matched every staged estimate, interval, example and resource count, and the hashes of the committed papers ([record](reviews/presentations-2026-12-05.json)).

Published: [pull request 29](https://github.com/BurnyCoder/evolutionary-strategies-novelty-search-llm-training/pull/29) was merged after CI passed. The [Hub receipt](reviews/publication-2026-12-05.json) records the six documentation-only commits, with matching remote hashes and every predecessor file unchanged. The [deployment receipt](reviews/deployment-2026-12-05.json) shows that both served dashboards match the merge commit byte for byte; the push-triggered Pages deploy failed transiently and a fresh dispatch of the same commit succeeded. The [citation check](reviews/citations-2026-12-05.json) finds no missing local link. The only unreachable URL is the Hoenig & Heisey DOI, which returns 403 to scripts; Crossref resolves it to *The American Statistician* 55:19–24 (2001).

Planned studies (placebo novelty, larger registered γ, more seed pairs, no-legality-credit ablation) are not started and need new registrations.

# Plan-completion check, 2026-12-06

Every step of the 2026-12-05 plan was checked against the repository, the papers and the published copies. Two items were missing and are now done:
- The plan asked that the in-repository bootstrap implementations be shown to agree. [`scripts/compare_bootstraps.py`](../scripts/compare_bootstraps.py) runs all five copies on the raw records. Every one gives the recorded interval exactly ([record](reviews/bootstrap-agreement-2026-12-06.json)).
- The plan asked for shared axes in the divergence figure. Both dynamics panels now share one generation axis.

The replay sentence also now names the intermediate checkpoints it matched. Both releases were regenerated with `SOURCE_DATE_EPOCH` set to 2026-12-06. Only the report date, the replay sentence, the review's statistics paragraph and revision note, and the dynamics figures changed; no recorded value changed. The release verifier matched every staged estimate, interval, example, resource count and committed paper hash ([record](reviews/presentations-2026-12-06.json)). It reused the 2026-12-05 `novelty-es verify` record, because neither the inputs nor the verification code changed. No training, resumed training or model inference was run.

Intentional deviations from the plan text:
- The figure file is `dynamics.png`, not `divergence.png`: one figure shows both the dose and the divergence.
- `audit_reporting.DATE` stays 2026-11-26, and the evidence-gap wording in `verification.py` was kept because it is still accurate.

Published: [pull request 31](https://github.com/BurnyCoder/evolutionary-strategies-novelty-search-llm-training/pull/31) was merged after CI passed. The [Hub receipt](reviews/publication-2026-12-06.json) records six documentation-only commits that add `corrections/2026-12-06/`, with matching remote hashes and every predecessor file unchanged. The [deployment receipt](reviews/deployment-2026-12-06.json) shows that both served dashboards match the merge commit byte for byte. As on 2026-12-05, the push-triggered Pages deploy failed transiently and a fresh dispatch of the same commit succeeded. The local citation check found no missing link.

# README format revision, 2026-12-06

Done: the README now follows the specification's README order. The new sections are:
- motivation, method and novelty;
- generated highlights with per-study better/worse tables;
- an X/Twitter summary card and a conference poster;
- training animations;
- fixed-order concrete examples with the private witness;
- a generated run matrix;
- the run data flow, features, sources and to-do.

Every earlier paragraph, link, figure and command is kept, and the historical run commands are restored. `novelty-es report-all` generates every new number through [`overview.py`](../src/novelty_es/overview.py). No training, resumed training or model inference was run.

Checks:
- The full test suite passed, including the new [`test_overview.py`](../tests/test_overview.py).
- A staged regeneration changed only the README and added four figures.
- The release verifier matched both studies, and the citation check found no missing link.
- The [review record](reviews/readme-format-review-2026-12-06.md) lists the issues found and fixed.

Hugging Face cards did not change, so nothing was published to the Hub. GitHub Pages content did not change.

Follow-up: the README now has a [glossary](../README.md#glossary). Each technical term it uses gets a plain-language and a precise definition, checked against the implementing code and linked to its source. It contains no empirical numbers.
