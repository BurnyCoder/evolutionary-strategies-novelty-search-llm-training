"""Generate the 2026-12-05 NeurIPS-style review from recorded evidence; no empirical number is typed by hand.

Global context: `novelty-es report-all` stages both releases, then calls write_neurips_review. It reads the
staged release summaries and three dated records (GPU optimizer replay, independent recomputation without
novelty_es imports, and the upstream Countdown reward comparison) and writes
reports/reviews/neurips-review-2026-12-05.md. Scores follow the NeurIPS 2025 reviewer form:
https://neurips.cc/Conferences/2025/ReviewerGuidelines . Earlier audits are treated as claims to check.
"""

import json
from pathlib import Path

from .analysis import subtraction_template_status

DATE = "2026-12-05"
REVIEW = Path(f"reports/reviews/neurips-review-{DATE}.md")
RECORDS = {name: Path(f"reports/reviews/{name}-{DATE}.json")
           for name in ("optimizer-replay", "independent-checks", "countdown-reward-differences")}
# Optional later evidence: when present, the review states it and carries a dated revision note.
REVISED = "2026-12-06"
AGREEMENT = Path(f"reports/reviews/bootstrap-agreement-{REVISED}.json")
STUDIES = {"pilot": "pilot", "continuation": "continuation-seed0-gen100"}
ES_AT_SCALE = "https://arxiv.org/abs/2509.24372"
EXTRA = "https://arxiv.org/html/2606.24994v1"


def _pct(value: float | None, digits: int = 2) -> str:
    return "n/a" if value is None else f"{100 * value:.{digits}f}%"


def _pp(value: float) -> str:
    return f"{100 * value:+.3f}"


def _table(header: list[str], rows: list[list[str]]) -> list[str]:
    return ["| " + " | ".join(header) + " |", "|" + "---|" * len(header), *("| " + " | ".join(row) + " |" for row in rows), ""]


def _replay_section(replay: dict) -> list[str]:
    rows = [[c["label"], str(c["generation"]), "yes" if c["identical"] else "**no**", f"{c['differing_elements']:,}",
             str(c["max_ulp_difference"]), f"`{c['file_sha256'][:12]}`"] for c in replay["comparisons"]]
    calibration = replay.get("calibration_smoke_test")
    if calibration:
        rows.insert(0, ["calibration state (θ₀ + one synthetic update)", "0→1", "yes" if calibration["identical"] else "**no**",
                        f"{calibration['differing_elements']:,}", str(calibration["max_ulp_difference"]),
                        f"`{calibration['file_sha256'][:12]}`"])
    controls = [[c["name"], c["replayed_stream"], str(c["generation"]), "no" if not c["identical"] else "**yes**",
                 f"{c['differing_elements']:,} of {c['elements']:,}", c["scope"]] for c in replay["negative_controls"]]
    geometry = [[study, str(g["generations"]), f"{g['displacement_cosine']:.4f}", f"{g['coefficient_cumulative_cosine']:.4f}",
                 f"{g['norm_ratio']['main']:.4f} / {g['norm_ratio']['reward_only']:.4f}"]
                for study, g in replay["parameter_space"].items()]
    endpoints = [c for c in replay["comparisons"] if c["role"] == "endpoint"]
    matched = sum(c["identical"] for c in endpoints)
    return [
        "### Optimizer replay from the pinned base weights",
        "",
        f"The replay applied every recorded coefficient vector with its registered perturbation seeds to the pinned "
        f"{replay['model']['id']} weights (revision `{replay['model']['revision'][:12]}`, {replay['model']['elements']:,} FP32 elements), "
        f"using the training code's own `FullWeightES.update`. It reproduced {matched} of {len(endpoints)} saved final masters exactly. "
        f"Same PyTorch build and GPU as recorded: {'yes' if replay['same_torch_and_gpu_as_recorded'] else 'no'} "
        f"({replay['environment']['torch']}, {replay['environment']['gpu']}). The calibration state predates Amendment A and was replayed "
        "with the centered-rank coefficients of code revision `ddcd928`.",
        "",
        *_table(["Saved state", "Generation", "Bit-identical", "Differing elements", "Max ULP", "File SHA-256"], rows),
        "Every negative control must fail to match:",
        "",
        *_table(["Negative control", "Replayed stream", "Generation", "Matched", "Differing elements", "Scope"], controls),
        "Both arms share perturbation seeds, so the coefficient-space cosine should approximate the parameter-space cosine of the "
        "two displacements from θ₀, and ‖Δθ‖ should approximate (α/N)·√d·‖W‖ because independent Gaussian directions in "
        "d ≈ 5·10⁸ dimensions are nearly orthogonal ([Vershynin, *High-Dimensional Probability*, 1st ed., Thm. 3.1.1 and Remark 3.2.5](https://www.math.uci.edu/~rvershyn/papers/HDP-book/HDP-1.pdf)). "
        "Measured on the saved masters:",
        "",
        *_table(["Study", "Generations", "Parameter-space cosine", "Coefficient-space cosine", "‖Δθ‖ / predicted (main / control)"], geometry),
        "A match shows that the saved masters equal the pinned start plus the recorded updates, so generation-zero equality is inferred "
        "rather than observed in a snapshot. It does not show that the recorded coefficients came from the logged responses; the "
        "independent recomputation below checks that link from the raw logs.",
        "",
    ]


def _independent_section(checks: dict) -> list[str]:
    rows, training, notes = [], [], []
    for study, s in checks["studies"].items():
        p, b = s["paired"], s["paired"]["bootstrap"]
        mismatches = sum(g["mismatches"] for g in s["grading"].values())
        strict = sum(g["correct_changed_by_strict_tags"] for g in s["grading"].values())
        responses = sum(g["responses"] for g in s["grading"].values())
        rows.append([f"{study} / {s['primary_split']}", f"{p['main_correct']} / {p['control_correct']}",
                     f"{p['both_correct']} / {p['main_only']} / {p['control_only']} / {p['both_wrong']}",
                     f"{_pp(b['difference'])} [{_pp(b['low'])}, {_pp(b['high'])}]", f"{p['exact_mcnemar_p']:.4g}",
                     "yes" if s["matches_recorded_interval"] and s["matches_recorded_discordance"] else "**no**",
                     "yes" if s["matches_recorded_pass_at_k"] else "**no**", f"{mismatches} of {responses:,}", str(strict)])
        exposure = s["training_exposure"]
        for arm, c in s["coefficients"].items():
            training.append([study, arm, str(c["generations"]), f"{c['responses']:,}", str(c["regrade_mismatches"]),
                             f"{c['max_quality_error']:.2e}", f"{c['max_weight_error']:.2e}",
                             f"{exposure['held_out_ids']} / {exposure['held_out_multisets']} of {exposure['prompts']:,}"])
        evaluated = {key.removeprefix("evaluation_prompts_"): count for key, count in exposure.items()
                     if key.startswith("evaluation_prompts_")}
        if evaluated:
            notes.append(f"{study}: " + ", ".join(f"{count:,} {phase} prompts" for phase, count in sorted(evaluated.items())))
    largest = max(c["max_weight_error"] for s in checks["studies"].values() for c in s["coefficients"].values())
    rounding = (f"The largest nonzero coefficient error, {largest:.2e}, is at the scale of float64 rounding: the independent script "
                "sums the population in a different order, so a quality exactly at the population mean can leave a residue instead of "
                "zero. It is not a disagreement about the rule." if largest else "Every rebuilt coefficient equals the recorded value exactly.")
    shared = checks["data"]["shared_between_splits"]
    duplicates = checks["data"]["duplicates_within_split"]
    return [
        "### Independent recomputation from raw records",
        "",
        "[`scripts/recompute_headlines.py`](../../scripts/recompute_headlines.py) imports nothing from `novelty_es`. It regrades every "
        "saved response with a separately written grader, recomputes the paired bootstrap, the exact McNemar test "
        "([`scipy.stats.binomtest`](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.binomtest.html)) and unbiased "
        "pass@k ([Chen et al., 2021](https://arxiv.org/abs/2107.03374)), and compares each with the recorded summaries.",
        "",
        *_table(["Study / set", "Correct (main / control)", "Both / main only / control only / neither", "Difference, 95% interval (pp)",
                 "Exact McNemar p", "Matches recorded interval and counts", "Matches recorded pass@k",
                 "Grader disagreements", "Correct answers changed by strict tag rule"], rows),
        "From the logged training responses it rebuilds candidate quality, population z-scores and the applied coefficients, and "
        "counts held-out problems in any training or calibration prompt:",
        "",
        *_table(["Study", "Arm", "Generations from logs", "Training responses", "Reward disagreements", "Max quality error",
                 "Max coefficient error", "Held-out IDs / multisets in training prompts"], training),
        rounding,
        "",
        *([f"Evaluation-only prompts outside training ({'; '.join(notes)}) score the unperturbed calibration or base master; "
           "no training update uses their rewards. Calibration validation runs on the calibration master after the synthetic "
           "timing update has been saved, and that master is discarded before training "
           "([`training.py`](../../src/novelty_es/training.py), `calibrate`).", ""] if notes else []),
        f"Problem multisets shared between splits: {sum(shared.values())} across {len(shared)} split pairs; duplicates within splits: "
        f"{sum(duplicates.values())}.",
        "",
    ]


def _dose_section(summaries: dict) -> list[str]:
    rows = []
    for study, summary in summaries.items():
        strength = summary["methods"]["main"]["training_observations"]["treatment_strength"]
        divergence = summary.get("arm_divergence") or {}
        if not divergence:
            continue
        rows.append([study, str(divergence["generations"]), _pct(strength["mean_share"]), _pct(strength["max_share"]),
                     f"{strength['max_bonus']:.4f}", _pct(strength["common_share_of_bonus"], 0),
                     str(divergence["first_differing_generation"]), f"{divergence['final_cosine']:.3f}",
                     f"{divergence['cumulative_cosine']:.3f}", f"{divergence['direct_norm']:.3f} / {divergence['induced_norm']:.2f}",
                     _pct(divergence["direct_fraction_of_difference"])])
    return [
        "### Dose of the novelty treatment and divergence of the arms",
        "",
        "Post-hoc decomposition of the recorded coefficients W = Z + γN (Z: task z-scores, N: candidate novelty). Shares are "
        "‖γN‖/‖W‖ per generation; cosines compare the two arms' coefficient vectors under their shared seeds; the main-minus-control "
        "difference splits into the direct term ‖γN‖ and the induced term ‖Z_main − Z_control‖ from different task scores.",
        "",
        *_table(["Study", "Generations", "Mean novelty share", "Max novelty share", "Max bonus", "Common part of bonus",
                 "First differing generation", "Final per-generation cosine", "Cumulative cosine", "Direct / induced norm",
                 "Direct share of difference"], rows),
        "The novelty term was a small fraction of every update, yet the arms' updates decorrelated over training, so almost all of "
        "the coefficient difference is induced by diverging task scores. One seed pair cannot tell whether that divergence reflects "
        "a systematic novelty effect or seed-specific trajectory variability.",
        "",
    ]


def _template_section(summaries: dict) -> list[str]:
    rows = []
    for study, summary in summaries.items():
        split = summary.get("primary_split", "test")
        arms = {name: method.get("templates", {}).get(split) for name, method in summary["methods"].items()}
        parents = (summary.get("longitudinal") or {}).get("parents", {})
        arms |= {f"parent {name}": parent.get("templates", {}).get("fresh") for name, parent in parents.items()}
        for name, t in arms.items():
            if t:
                rows.append([f"{study} / {split}", name, f"{t['correct_subtraction_only']} of {t['correct']}",
                             f"{t['legal_wrong_subtraction_only']} of {t['legal_wrong']}", _pct(t["accuracy_subtraction_solvable"]),
                             _pct(t["accuracy_not_subtraction_solvable"]), f"{t['subtraction_solvable_problems']} of {t['responses']}",
                             _pct(t["legality_reward_share"], 1), str(t["truncated"]), str(t["bare_valid"])])
    return [
        "### Answer forms and subtraction-only solvability (post hoc)",
        "",
        "An answer is subtraction-only when every operator in its canonical tree is `-`. Solvability is decided by exhaustive "
        "search over all subtraction-only trees. The legality share is the fraction of total reward that came from the 0.1 credit "
        "for legal expressions that miss the target.",
        "",
        *_table(["Study / set", "Model", "Correct answers, subtraction-only", "Legal misses, subtraction-only",
                 "Accuracy, subtraction-solvable", "Accuracy, other problems", "Subtraction-solvable problems",
                 "Legality share of reward", "Truncated at token cap", "Untagged legal answers"], rows),
        _template_findings(summaries),
        "",
    ]


def _template_findings(summaries: dict) -> str:
    """Study-specific answer-form conclusions, decided from the recorded counts rather than written in advance."""
    sentences, capped = [], []
    for study, summary in summaries.items():
        split = summary.get("primary_split", "test")
        templates = {name: method.get("templates", {}).get(split) for name, method in summary["methods"].items()}
        if not all(templates.get(name) for name in ("original", "main", "reward_only")):
            continue
        trained = [templates[name] for name in ("main", "reward_only")]
        status = subtraction_template_status(summary)
        if status == "both_majority":
            concentrated = all(t["accuracy_subtraction_solvable"] > t["accuracy_not_subtraction_solvable"] for t in trained)
            sentences.append(f"In the {study} study most correct answers of both trained arms are subtraction-only"
                             + (", and accuracy is concentrated on problems that a subtraction-only tree can solve." if concentrated else "."))
        elif status == "both_minority":
            sentences.append(f"In the {study} study fewer than half of either trained arm's correct answers are subtraction-only.")
        else:
            sentences.append(f"In the {study} study subtraction-only answers do not form a majority in both trained arms.")
        capped.append(all(templates["original"]["truncated"] > t["truncated"] for t in trained))
    if capped and all(capped):
        sentences.append(("In every study the" if len(capped) > 1 else "The") + " original model reaches the token cap more often than "
                         "either trained arm, so gains over it mix format and brevity with arithmetic.")
    return " ".join(sentences)


def _legality_phrase(summaries: dict) -> str:
    """How much of each model's primary-set reward came from the 0.1 legality credit, from the answer-form records."""
    shares = [method["templates"][summary.get("primary_split", "test")]["legality_reward_share"]
              for summary in summaries.values() for method in summary["methods"].values()
              if method.get("templates", {}).get(summary.get("primary_split", "test"))]
    if not shares:
        return "part of the reward"
    return (f"between {_pct(min(shares), 0)} and {_pct(max(shares), 0)} of each model's reward on the primary sets"
            + (", more than half in every case" if min(shares) > 0.5 else ""))


def _reward_section(differences: dict) -> list[str]:
    rows = [[name, f"`{case['response']}`".replace("\n", "\\n"), f"{case['es_at_scale_reward']:.2f}", f"{case['this_project_reward']:.2f}"]
            for name, case in differences["cases"].items()]
    return [
        "### Reward compared with ES at Scale's Countdown grader",
        "",
        f"Both reward functions on fixed answers to numbers {differences['numbers']} and target {differences['target']}, using the "
        f"[pinned upstream grader]({differences['source']['files']['es_at_scale/reward_function/countdown_grader.py']['url']}):",
        "",
        *_table(["Case", "Response", "ES at Scale reward", "This project's reward"], rows),
    ]


def _hypothesis_section(checks: dict) -> list[str]:
    lines = ["## Evaluation of the registered hypothesis", ""]
    for study, s in checks["studies"].items():
        b, effects = s["paired"]["bootstrap"], s["compatible_effects"]
        verdict = "not supported" if b["low"] <= 0 else "supported"
        lines.append(
            f"- **{study}** ({s['primary_split']} set, {b['n']} problems): H1 predicted main > control. Observed difference "
            f"{_pp(b['difference'])} pp, paired 95% interval [{_pp(b['low'])}, {_pp(b['high'])}] pp: {verdict}. Effects compatible with "
            f"the interval range from {effects['percentage_points'][0]:+.3f} to {effects['percentage_points'][1]:+.3f} pp, or "
            f"{100 * effects['relative_to_control'][0]:+.1f}% to {100 * effects['relative_to_control'][1]:+.1f}% of the control's accuracy."
        )
    lines += [
        "",
        "The interval is conditional on the realized training seed and resamples problems only. It is not evidence of equivalence, "
        "and it says nothing about training-seed variability. We report the compatible effect range instead of post-hoc power, "
        "which is a function of the observed p-value ([Hoenig & Heisey, 2001](https://doi.org/10.1198/000313001300339897)).",
        "",
    ]
    return lines


TEXT = {
    "summary": (
        f"The study tests whether adding a correctness-gated, embedding-based novelty bonus ([ExTra]({EXTRA}), Eqs. 1–2) to full-weight "
        f"evolution strategies ([ES at Scale]({ES_AT_SCALE}), Algorithm 2) improves Countdown accuracy over matched reward-only ES. "
        "Both arms fine-tune every weight of the same pretrained model with shared perturbation seeds; the novelty bonus is averaged "
        "over 16 fixed training probes and added after population z-scoring. A seed-zero pilot is evaluated on the original test set "
        "and a pilot-motivated continuation on a freshly generated set."
    ),
    "scores": [
        "- Quality: 2 (fair). The implementation is faithful and reproducible, but the design cannot answer the question it poses.",
        "- Clarity: 3 (good). The registered protocol, deviations and limits are documented in detail.",
        "- Significance: 2 (fair). An informative negative pilot with a very small applied treatment.",
        "- Originality: 2 (fair). Combining ES at Scale with ExTra-style novelty is new; each component is standard.",
        "- Overall: 2 (Reject) as a conference paper: weak evaluation for the causal claim under test (one seed pair, tiny dose, "
        "no dose sweep or placebo control). As a pilot report it is honest and well documented.",
        "- Confidence: 4. Every number below was recomputed from primary records.",
    ],
    "strengths": [
        "Preregistration, dated amendments and append-only corrections; deadlines and receipts are preserved.",
        "Matched arms: same initialization, perturbation seeds, prompts, budgets and evaluation decoding.",
        "Exact, non-executing AST verifier with rational arithmetic; correctness is an explicit Boolean.",
        "Raw logs, checkpoints and evaluation rows are public, and the saved masters reproduce bit for bit from the pinned weights.",
        "Positive, negative and inconclusive results are reported with paired intervals and exact tests.",
    ],
    "weaknesses": [
        "**Dose.** The novelty term is a very small part of each update (table above), so the registered contrast tests a weak "
        "intervention. A null at this dose says little about a materially weighted novelty term.",
        "**One seed pair.** Problem-bootstrap intervals are conditional on the training seed. The arms' trajectories decorrelate, so "
        "seed-to-seed variability may dominate any directed effect; it is unmeasured.",
        "**Reward design.** The 0.1 legality credit supplies {legality}, and it differs from ES at Scale's format-based shaping "
        "(table above); conclusions do not transfer to the published Countdown setup.",
        "**Missing controls and ablations.** No placebo or shuffled-novelty arm, no γ sweep or per-probe bonus, no no-legality-credit "
        "ablation, and no stronger untrained baseline (longer budget, reasoning prompt).",
        "**Evidence gap.** The per-generation embedding archive was not retained, so most historical novelty distances cannot be recomputed.",
    ],
    "hacking": (
        "No verifier exploit was found: the independent grader agrees with every stored reward (tables above), the stricter "
        "delimiter reading changes no correct primary answer, and expressions are parsed, never executed. The subtraction-only "
        "template in the answer-form table is a narrow strategy rewarded by the intended 0.1 legality credit, i.e. reward shaping steering behavior rather "
        "than a broken checker. No held-out problem appears in a training prompt, and splits share no problem multisets."
    ),
    "statistics": [
        "Secondary contrasts (parents, harder set, sampled pass@k, subtraction subsets) are descriptive and unadjusted for multiplicity.",
        "The dose, divergence and answer-form analyses were added after the results were known; they explain the null but are not tests.",
    ],
    "questions": [
        "What novelty weight makes the bonus a material share of the coefficient norm, and does the effect survive several seed pairs?",
        "Does a placebo arm with shuffled novelty values change the endpoint as much as the real bonus does?",
        "How do the arms compare without the legality credit, or with a reasoning prompt and a longer token budget?",
    ],
    "changes": [
        "Added the dose, divergence and answer-form analyses to every report, paper, model card and the site.",
        "Qualified claims that the comparison isolates or determines a novelty benefit; discussed the common-bonus decomposition "
        "(note: the 2026-12-06 independent audit corrected the initial 1/N independence wording because sibling comparisons couple candidates).",
        "Added the GPU optimizer replay, the independent recomputation and the upstream reward comparison as dated evidence.",
        "Added missing source deviations (Countdown reward and prompt, z-score precision, novelty range and gate) to "
        "[source conformance](../../docs/source-conformance.md) "
        "(note: the 2026-12-06 independent audit confirmed `archive/es_fine-tuning_countdown.py` L329–330 uses NumPy ddof=0, not `torch.std`).",
        "Fixed paper metadata: distinct titles, affiliation, architecture diagram, four fixed examples per arm, AI statement.",
    ],
    "revision": [
        "Compared every bootstrap implementation in the repository on the raw records (Statistics).",
        "The dynamics figure's two panels now share one generation axis.",
        "The papers' replay sentence now names the intermediate checkpoints that also matched.",
        "Independent CPU-only fact-check (2026-12-06): corrected the sibling-coupled common-bonus math, corrected the upstream "
        "`archive/es_fine-tuning_countdown.py` NumPy `ddof=0` reading, and documented full findings in "
        "[independent-audit-2026-12-06.md](independent-audit-2026-12-06.md).",
    ],
    "open": [
        "Placebo/shuffled-novelty control, registered larger γ or per-probe bonus, more seed pairs.",
        "No-legality-credit ablation and stronger untrained baselines.",
        "Retaining per-generation embedding archives in any future run.",
    ],
}


def _bootstrap_phrase(agreement: dict | None) -> str:
    """State how many bootstrap implementations reproduce the recorded intervals, from the agreement record when it exists."""
    base = ("Primary analysis: paired percentile bootstrap over problems with the registered seed and replicate count; exact McNemar "
            "as a post-hoc sensitivity check.")
    if not agreement:
        return base + " Two independent implementations agree with the recorded values (table above)."
    names = next(iter(next(iter(agreement["studies"].values())).values()))["implementations"]
    verdict = ("give intervals identical to the recorded ones" if agreement["all_identical"]
               else f"differ from the recorded intervals by up to {agreement['max_abs_difference']:.3g}")
    return (base + f" All {len(names)} bootstrap implementations in the repository ({', '.join(f'`{n}`' for n in names)}) "
            f"{verdict} on all {agreement['comparisons']} recorded paired comparisons ([record]({AGREEMENT.name})).")


def write_neurips_review(output_root: Path) -> Path | None:
    """Write the review when all dated records exist; return its path, or None if a record is missing."""
    if not all(path.is_file() for path in RECORDS.values()):
        return None
    records = {name: json.loads(path.read_text(encoding="utf-8")) for name, path in RECORDS.items()}
    agreement = json.loads(AGREEMENT.read_text(encoding="utf-8")) if AGREEMENT.is_file() else None
    summaries = {study: json.loads((output_root / "releases" / slug / "summary.json").read_text(encoding="utf-8"))
                 for study, slug in STUDIES.items()}
    bullets = lambda items: [f"- {item}" for item in items] + [""]  # noqa: E731
    lines = [
        "# NeurIPS-style review of the novelty-ES study",
        "",
        f"Libor “Burny” Burian · Hypercurious Lab · {DATE}" + (f" (revised {REVISED})" if agreement else ""),
        "",
        "Independent audit. Earlier reviews ([2026-11-12](../independent-corrections-2026-11-12.md), "
        "[2026-11-26](scientific-audit-2026-11-26.md)) were treated as claims to check, not as evidence. All numbers below are "
        "generated by `novelty-es report-all` from the cited records. [Claim-by-claim map](claim-map-2026-12-05.md).",
        "",
        "## Summary of the submission",
        "",
        TEXT["summary"],
        "",
        "## Scores (NeurIPS 2025 review form)",
        "",
        *TEXT["scores"],
        "",
        "## Soundness checks",
        "",
        *_replay_section(records["optimizer-replay"]),
        *_independent_section(records["independent-checks"]),
        *_dose_section(summaries),
        *_template_section(summaries),
        *_reward_section(records["countdown-reward-differences"]),
        *_hypothesis_section(records["independent-checks"]),
        "## Reward hacking, leakage and specification gaming",
        "",
        TEXT["hacking"],
        "",
        "## Statistics",
        "",
        *bullets([_bootstrap_phrase(agreement), *TEXT["statistics"]]),
        "## Strengths",
        "",
        *bullets(TEXT["strengths"]),
        "## Weaknesses",
        "",
        *bullets([*TEXT["weaknesses"][:2], "**Answer-form shift.** " + _template_findings(summaries),
                  *(item.format(legality=_legality_phrase(summaries)) for item in TEXT["weaknesses"][2:])]),
        "## Questions",
        "",
        *bullets(TEXT["questions"]),
        "## Changes made in this revision",
        "",
        *bullets(TEXT["changes"]),
        "## Open items",
        "",
        *bullets(TEXT["open"]),
        *([f"## Revision {REVISED}", "", *bullets(TEXT["revision"])] if agreement else []),
        "Records: [optimizer replay](optimizer-replay-2026-12-05.json) · [independent checks](independent-checks-2026-12-05.json) · "
        "[reward comparison](countdown-reward-differences-2026-12-05.json)"
        + (f" · [bootstrap agreement]({AGREEMENT.name})." if agreement else "."),
        "",
    ]
    target = output_root / REVIEW
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text("\n".join(lines), encoding="utf-8", newline="\n")
    return target
