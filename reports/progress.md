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

Remaining: regenerate both releases, inspect the papers and site, merge, then publish dated Hub cards and receipts. Planned studies (placebo novelty, larger registered γ, more seed pairs, no-legality-credit ablation) are not started and need new registrations.
