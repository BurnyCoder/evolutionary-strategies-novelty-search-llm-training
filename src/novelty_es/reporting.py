"""Regenerate every result table/figure from persisted observations, never typed scores.

Matplotlib: https://matplotlib.org/stable/users/explain/quick_start.html .
ReportLab: https://docs.reportlab.com/reportlab/userguide/ch6_paragraphs/ .
This module can report partial experiments without presenting them as completed.
"""

from __future__ import annotations

import html
import json
import os
import shutil
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import MaxNLocator, PercentFormatter

from .analysis import (
    arm_divergence,
    novelty_intervention,
    paired_bootstrap,
    pass_at_k,
    subtraction_solvable,
    subtraction_template_status,
    template_composition,
    treatment_strength,
)
from .audit_reporting import QWEN, REVIEW_URL, audit_description
from .dashboard import dashboard_state, read_json
from .runtime import atomic_json
from .verification import export_description, separate_output

REPOSITORY = "https://github.com/BurnyCoder/evolutionary-strategies-novelty-search-llm-training"
NEURIPS_REVIEW_URL = f"{REPOSITORY}/blob/main/reports/reviews/neurips-review-2026-12-05.md"
INDEPENDENT_AUDIT_URL = f"{REPOSITORY}/blob/main/reports/reviews/independent-audit-2026-12-06.md"
REPLAY_EVIDENCE = Path("reports/reviews/optimizer-replay-2026-12-05.json")
AFFILIATION = "Hypercurious Lab · burian.lib@gmail.com"


def report_date() -> datetime:
    """Honour SOURCE_DATE_EPOCH so regenerated releases carry a stable, explicit date.

    Convention: https://reproducible-builds.org/docs/source-date-epoch/ .
    """
    epoch = os.environ.get("SOURCE_DATE_EPOCH")
    return datetime.fromtimestamp(int(epoch), timezone.utc) if epoch else datetime.now(timezone.utc)


def _templates(evaluation: dict, splits: tuple[str, ...]) -> dict:
    """Answer-form composition for complete greedy splits whose rows carry the graded fields."""
    needed = {"numbers", "target", "correct", "valid", "reward", "structure", "response", "truncated"}
    return {split: template_composition(rows) for split in splits
            if (rows := evaluation["sets"].get(split)) and all(needed <= row.keys() for row in rows)}


def logged_generation_work(path: Path) -> list[dict]:
    """Count final response events, including logged retries and abandoned batches.

    Stream the trace to avoid loading full prompts and partial texts into RAM.
    These are emitted-token counts, not padding or hardware-operation counts.
    """
    groups = defaultdict(lambda: {"responses": 0, "generated_tokens": 0})
    if path.exists():
        with path.open(encoding="utf-8") as handle:
            for line in handle:
                try:
                    event = json.loads(line)
                except json.JSONDecodeError:
                    if line.endswith("\n"):
                        raise
                    break  # A running writer may have an unfinished final line.
                if event.get("event") == "response":
                    key = (event.get("condition", "calibration"), event.get("phase", "unknown"))
                    groups[key]["responses"] += 1
                    groups[key]["generated_tokens"] += event["generated_tokens"]
    return [{"condition": key[0], "phase": key[1], **values} for key, values in sorted(groups.items())]


def _split_summary(rows: list[dict], expected: int, replicates: int, seed: int = 20261107) -> dict:
    """Summarize observed rows and retain denominator/completeness separately."""
    if not rows:
        return {"n": 0, "expected": expected, "complete": False}
    ids = [row["problem_id"] for row in rows]
    if len(set(ids)) != len(ids):
        raise ValueError("Duplicate greedy evaluation problem IDs")
    accuracy = np.array([row["correct"] for row in rows], dtype=float)
    interval = paired_bootstrap(accuracy, np.zeros_like(accuracy), replicates, seed=seed)
    return {
        "n": len(rows),
        "expected": expected,
        "complete": len(rows) == expected,
        "accuracy": float(accuracy.mean()),
        "interval": [interval["low"], interval["high"]],
        "validity": float(np.mean([row["valid"] for row in rows])),
        "reward": float(np.mean([row["reward"] for row in rows])),
        "generated_tokens": sum(row["generated_tokens"] for row in rows),
        "truncated": sum(row["truncated"] for row in rows),
        "correct_expression_structures": len({(row["problem_id"], row["structure"]) for row in rows if row["correct"]}),
    }


def _paired_evaluations(first: dict, second: dict, replicates: int, split: str = "test", seed: int = 20261107) -> dict:
    """Align exact evaluation-problem identities before paired resampling."""
    a = {row["problem_id"]: row["correct"] for row in first["sets"][split]}
    b = {row["problem_id"]: row["correct"] for row in second["sets"][split]}
    if a.keys() != b.keys():
        raise ValueError("Paired problem IDs do not align")
    ordered = sorted(a)
    return paired_bootstrap([a[key] for key in ordered], [b[key] for key in ordered], replicates, seed=seed)


def summarize(directory: Path, *, include_historical_assertions: bool = True) -> dict:
    """Build a machine-readable audit and registered comparison from raw evaluations."""
    experiment = read_json(directory / "experiment.json", {})
    config = experiment.get("config", read_json(Path("configs/pilot.json"), {}))
    manifest = experiment.get("dataset_manifest", read_json(Path("data/manifest.json"), {}))
    bootstrap_seed = config.get("data_seed", 20261107)
    primary_split = config.get("primary_split", "test")
    greedy_splits = ("fresh", "test", "hard", "probes") if primary_split == "fresh" else ("test", "hard", "probes")
    raw_recovery = experiment.get("recovery")
    recovery_meta = (
        {k: v for k, v in raw_recovery.items() if k != "preserved_exactly"}
        if (raw_recovery and not include_historical_assertions)
        else raw_recovery
    )
    summary = {
        "methods": {},
        "examples": {},
        "primary": None,
        "primary_split": primary_split,
        "continuation": experiment.get("continuation"),
        "recovery": recovery_meta,
        "baseline_comparisons": {},
        "model_id": config["model_id"],
        "export": export_description(directory / "main/model"),
        "seed": config["seed"],
        "initializations": {
            name: read_json(
                Path(config.get("continuation", {}).get("parent_directory", directory)) / name / "initialization-audit.json", {}
            ) for name in ("main", "reward_only") if include_historical_assertions
        },
        "historical_audit_fields": "initializations, recovery_audit and restart_replay_audit preserve older assertions; see the independent correction evidence for current checks.",
        "novelty_weight": config["novelty_weight"],
        "finding": "No completed paired primary endpoint is available.",
        "generated_at": report_date().isoformat(),
        "interval_scope": "Problem uncertainty conditional on one training seed; excludes seed variability.",
        "interval_caveat": (
            "Percentile bootstrap intervals can collapse at observed boundaries or when paired outcomes are identical. "
            "A zero-width interval does not prove zero population error or equivalence on unseen problems."
        ),
    }
    evaluations, trajectories = {}, {}
    for condition in ("original", "main", "reward_only"):
        training = experiment.get("conditions", {}).get(condition, {})
        evaluation = read_json(directory / condition / "evaluation.json", {
            "training_complete": condition == "original" or training.get("complete", False),
            "seconds": 0.0, "sets": {},
        })
        evaluations[condition] = evaluation
        method = {
            "training_complete": evaluation["training_complete"],
            "evaluation_seconds": evaluation["seconds"],
            "complete": False,
        }
        if condition != "original" and training:
            target = config.get("continuation", {}).get("target_generation", experiment.get("calibration", {}).get("generations"))
            method["training_complete"] = bool(method["training_complete"] and training.get("complete")
                and training.get("generation") == training.get("generations") and (target is None or training.get("generation") == target))
        for split in greedy_splits:
            expected = config["probe_count"] if split == "probes" else manifest["splits"][split]["count"]
            method[split] = _split_summary(
                evaluation["sets"].get(split, []), expected, config["bootstrap_replicates"], seed=bootstrap_seed
            )
        groups = defaultdict(list)
        for row in evaluation["sets"].get("sampled", []):
            groups[row["problem_id"]].append(row)
        for rows in groups.values():
            indices = [row["sample"] for row in rows]
            if len(set(indices)) != len(indices) or any(
                type(index) is not int or not 0 <= index < config["samples_per_problem"] for index in indices
            ):
                raise ValueError("Repeated or out-of-range sampled response indices")
        if len(groups) > config["sampled_problem_count"]:
            raise ValueError("Unexpected sampled problem coverage")
        complete_groups = [rows for rows in groups.values() if len(rows) == config["samples_per_problem"]]
        sampled = {
            "complete_problems": len(complete_groups),
            "expected": config["sampled_problem_count"],
            "generated_tokens": sum(row["generated_tokens"] for rows in groups.values() for row in rows),
            "partial_problems": len(groups) - len(complete_groups),
        }
        if complete_groups:
            counts = [sum(row["correct"] for row in rows) for rows in complete_groups]
            sampled.update(
                pass1=float(np.mean([pass_at_k(config["samples_per_problem"], c, 1) for c in counts])),
                pass8=float(np.mean([pass_at_k(config["samples_per_problem"], c, 8) for c in counts])),
                mean_unique_correct_structures=float(
                    np.mean([len({row["structure"] for row in rows if row["correct"]}) for rows in complete_groups])
                ),
            )
        method["sampled"] = sampled
        method["complete"] = bool(
            method["training_complete"]
            and all(method[s]["complete"] for s in greedy_splits)
            and sampled["complete_problems"] == sampled["expected"]
        )
        method["training"] = training
        method["templates"] = _templates(evaluation, (primary_split, "test") if primary_split != "test" else ("test",))
        generations = read_json(directory / condition / "metrics.json", [])
        trajectories[condition] = generations
        coefficient = config["novelty_weight"] if condition == "main" else 0.0
        method["training_observations"] = {
            "responses": sum(row["responses"] for row in generations),
            "generated_tokens": sum(row["generated_tokens"] for row in generations),
            "truncated": sum(row["truncated"] for row in generations),
            "weight_diagnostic": novelty_intervention(generations, coefficient),
            "treatment_strength": treatment_strength(generations, coefficient),
        }
        start_generation = experiment.get("continuation", {}).get("parent_generation", 0)
        added = generations[start_generation:]
        method["added_training_observations"] = {
            "generations": len(added),
            **{key: sum(row[key] for row in added) for key in ("responses", "generated_tokens", "truncated")},
            "weight_diagnostic": novelty_intervention(added, coefficient),
            "treatment_strength": treatment_strength(added, coefficient),
        }
        phase = experiment.get("phases", {}).get(condition, {})
        method["training_seconds"] = phase.get("finished_at", time.time()) - phase["started_at"] if phase else 0.0
        if condition == "reward_only" and experiment.get("recovery"):
            recovery = experiment["recovery"]
            last = datetime.fromisoformat(recovery["last_recorded_event"]).timestamp()
            method["training_seconds_before_restart"] = last - recovery["source_phases"][condition]["started_at"]
            method["training_seconds"] += method["training_seconds_before_restart"]
        summary["methods"][condition] = method
        # Fixed first problems expose matched successes and failures without selection by outcome.
        summary["examples"][condition] = evaluation["sets"].get(primary_split, [])[:16]
    if all(
        name in summary["methods"]
        and summary["methods"][name]["training_complete"]
        and summary["methods"][name][primary_split]["complete"]
        for name in ("main", "reward_only")
    ):
        primary = _paired_evaluations(
            evaluations["main"], evaluations["reward_only"], config["bootstrap_replicates"], primary_split, seed=bootstrap_seed
        )
        summary["primary"] = primary
        a = {row["problem_id"]: row["correct"] for row in evaluations["main"]["sets"][primary_split]}
        b = {row["problem_id"]: row["correct"] for row in evaluations["reward_only"]["sets"][primary_split]}
        summary["discordance"] = {
            "both_correct": sum(a[key] and b[key] for key in a),
            "main_only": sum(a[key] and not b[key] for key in a),
            "control_only": sum(not a[key] and b[key] for key in a),
            "both_wrong": sum(not a[key] and not b[key] for key in a),
        }
        if primary["difference"] <= 0:
            summary["finding"] = (
                "The directional improvement hypothesis was not supported in this seed: main accuracy did not exceed reward-only ES."
            )
            if primary["high"] < 0:
                summary["finding"] += " The paired problem interval supports a lower accuracy for the main checkpoint at this seed."
            else:
                summary["finding"] += " The paired interval includes zero, so this does not establish a performance difference."
        elif primary["low"] > 0:
            summary["finding"] = (
                f"The paired {primary_split}-problem interval supports an improvement conditional on this seed. Robustness across training seeds remains untested."
            )
        else:
            summary["finding"] = (
                "The point estimate favors the main method, but the paired interval includes zero; this study is inconclusive."
            )
        diagnostic = summary["methods"]["main"]["training_observations"]["weight_diagnostic"]
        if diagnostic["generations_observed"] and not diagnostic["generations_weight_changed"]:
            summary["finding"] += (
                " Adding novelty changed no main-condition update coefficients on the recorded populations; "
                "this study did not exercise an active novelty intervention."
            )
    # Post-hoc 2026-12-05 audit: shared seeds make coefficient geometry comparable across arms.
    main_rows, control_rows = trajectories.get("main", []), trajectories.get("reward_only", [])
    summary["arm_divergence"] = (
        arm_divergence(main_rows, control_rows, config["novelty_weight"])
        if main_rows and len(main_rows) == len(control_rows) else None
    )
    # These comparisons were planned against the original model, but remain secondary.
    if summary["methods"]["original"][primary_split]["complete"]:
        for condition in ("main", "reward_only"):
            method = summary["methods"][condition]
            if method["training_complete"] and method[primary_split]["complete"]:
                summary["baseline_comparisons"][condition] = _paired_evaluations(
                    evaluations[condition],
                    evaluations["original"],
                    config["bootstrap_replicates"],
                    primary_split,
                    seed=bootstrap_seed,
                )
    if "continuation" in experiment:
        summary["longitudinal"] = longitudinal_summary(directory, evaluations, summary, config)
    summary["failures"] = experiment.get("failures", [])
    summary["protocol_amendments"] = experiment.get("protocol_amendments", [])
    summary["execution_repairs"] = experiment.get("execution_repairs", [])
    summary["recovery_audit"] = read_json(directory / "recovery-audit.json", {}) if include_historical_assertions else {}
    summary["restart_replay_audit"] = read_json(directory / "restart-replay-audit.json", {}) if include_historical_assertions else {}
    if not include_historical_assertions:
        summary["historical_audit_fields"] = "Excluded from this reanalysis. See the immutable original releases for historical assertions."
    summary["logged_generation_work"] = logged_generation_work(directory / "events.jsonl")
    summary["elapsed_seconds"] = (
        experiment.get("finished_at", time.time()) - experiment["started_at"] if "started_at" in experiment else 0
    )
    return summary


def longitudinal_summary(directory: Path, evaluations: dict, summary: dict, config: dict) -> dict:
    """Pair four outcomes per fresh problem for the registered change contrast."""
    bootstrap_seed = config.get("data_seed", 20261107)
    result = {"parents": {}, "changes": {}, "difference_in_differences": None, "old_test_difference": None,
              "subtraction_subsets": {}}
    parents, gains = {}, {}
    for name in ("main", "reward_only"):
        parent = read_json(directory / f"parent_{name}/evaluation.json", {"sets": {}})
        rows = parent["sets"].get("fresh", [])
        expected = summary["methods"][name]["fresh"]["expected"]
        result["parents"][name] = _split_summary(rows, expected, config["bootstrap_replicates"], seed=bootstrap_seed)
        result["parents"][name]["templates"] = _templates(parent, ("fresh",))
        parents[name] = parent
        if summary["primary"] and result["parents"][name]["complete"]:
            result["changes"][name] = _paired_evaluations(
                evaluations[name], parent, config["bootstrap_replicates"], "fresh", seed=bootstrap_seed
            )
            before = {row["problem_id"]: int(row["correct"]) for row in rows}
            after = {row["problem_id"]: int(row["correct"]) for row in evaluations[name]["sets"]["fresh"]}
            gains[name] = {key: after[key] - before[key] for key in sorted(before)}
            # Post-hoc, exploratory subgroup split by exhaustive subtraction-only solvability (2026-12-05 audit).
            if all({"numbers", "target"} <= row.keys() for row in rows):
                solvable = {row["problem_id"]: subtraction_solvable(row["numbers"], row["target"]) for row in rows}
                result["subtraction_subsets"][name] = {
                    label: paired_bootstrap(
                        [after[key] for key in sorted(before) if solvable[key] == flag],
                        [before[key] for key in sorted(before) if solvable[key] == flag],
                        config["bootstrap_replicates"],
                        seed=bootstrap_seed,
                    )
                    for label, flag in (("solvable", True), ("not_solvable", False))
                    if any(value == flag for value in solvable.values())
                }
    if len(gains) == 2:
        if gains["main"].keys() != gains["reward_only"].keys():
            raise ValueError("Longitudinal problem IDs do not align")
        result["difference_in_differences"] = paired_bootstrap(
            list(gains["main"].values()), list(gains["reward_only"].values()), config["bootstrap_replicates"], seed=bootstrap_seed
        )
    if all(summary["methods"][name]["training_complete"] and summary["methods"][name]["test"]["complete"]
           for name in ("main", "reward_only")):
        result["old_test_difference"] = _paired_evaluations(
            evaluations["main"], evaluations["reward_only"], config["bootstrap_replicates"], seed=bootstrap_seed
        )
    return result


def _percent(value) -> str:
    """Render absent observations as missing, not numerical zero."""
    return "missing" if value is None else f"{100 * value:.2f}%"


def result_table(summary: dict) -> list[list[str]]:
    """One canonical table feeds Markdown, PDF and model cards."""
    split = summary.get("primary_split", "test")
    table = [["Condition", f"{split.title()} greedy accuracy", "95% interval", "Hard greedy accuracy",
              "Original-test pass@1", "Original-test pass@8", "Status"]]
    for name, method in summary["methods"].items():
        interval = method[split].get("interval")
        table.append(
            [
                name,
                _percent(method[split].get("accuracy")),
                " - ".join(map(_percent, interval)) if interval else "missing",
                _percent(method["hard"].get("accuracy")),
                _percent(method["sampled"].get("pass1")),
                _percent(method["sampled"].get("pass8")),
                "complete" if method["complete"] else "incomplete",
            ]
        )
    return table


def markdown_table(table: list[list[str]]) -> str:
    """Render generated numerical rows consistently across repository artifacts."""
    lines = ["| " + " | ".join(table[0]) + " |", "| " + " | ".join(["---"] * len(table[0])) + " |"]
    lines.extend("| " + " | ".join(row) + " |" for row in table[1:])
    return "\n".join(lines)


def comparison_table(summary: dict) -> list[list[str]]:
    """State paired test differences in percentage points with explicit comparison roles."""
    table = [["Comparison", "Difference (pp)", "Paired 95% interval (pp)", "Problems"]]
    comparisons = {"Main - reward-only (primary)": summary["primary"]}
    comparisons.update({f"{name} - original (secondary)": result for name, result in summary["baseline_comparisons"].items()})
    longitudinal = summary.get("longitudinal", {})
    comparisons.update({f"{name}: final - parent (secondary)": value for name, value in longitudinal.get("changes", {}).items()})
    if longitudinal:
        comparisons["Difference in changes (secondary)"] = longitudinal["difference_in_differences"]
        comparisons["Old-test main - control (secondary)"] = longitudinal["old_test_difference"]
    for name, result in comparisons.items():
        if result:
            table.append([
                name, f"{100 * result['difference']:.3f}",
                f"[{100 * result['low']:.3f}, {100 * result['high']:.3f}]", str(result["n"]),
            ])
    return table


def diagnostic_table(summary: dict) -> list[list[str]]:
    """Keep probe performance and validity visible alongside the held-out endpoint."""
    split = summary.get("primary_split", "test")
    table = [["Condition", "Training-probe accuracy", f"{split.title()} validity", "Hard validity",
              "Cumulative train tokens", "Stored eval tokens", "Phase wall hours"]]
    for name, method in summary["methods"].items():
        tokens = sum(method[s].get("generated_tokens", 0) for s in ("fresh", "test", "hard", "probes", "sampled") if s in method)
        table.append(
            [
                name,
                _percent(method["probes"].get("accuracy")),
                _percent(method[split].get("validity")),
                _percent(method["hard"].get("validity")),
                str(method["training_observations"]["generated_tokens"]),
                str(tokens),
                f"{method['training_seconds'] / 3600:.3f}",
            ]
        )
    return table


def model_description(summary: dict) -> str:
    """Read architecture and tensor counts directly from the restored model export."""
    audit = summary.get("export")
    if not audit:
        return f"{summary['model_id']}; export unavailable, so architecture/counts were not reverified."
    architecture = audit["architecture"]
    return (
        f"{summary['model_id']}: {architecture['num_hidden_layers']} layers, width {architecture['hidden_size']}, "
        f"{architecture['num_attention_heads']} query heads and {architecture['num_key_value_heads']} key/value heads; "
        f"{audit['parameter_elements']:,} unique parameter elements in {audit['unique_tensors']} tensors. "
        "Architecture comes from the exported config; counts come from its safetensors headers. "
        + ("Initialization is checked separately by the optimizer replay." if replay_description() else
           "This does not establish historical generation-zero tensor equality.")
    )


def diversity_table(summary: dict) -> list[list[str]]:
    """Expose within-problem sampled diversity separately from single greedy successes."""
    split = summary.get("primary_split", "test")
    table = [["Condition", f"{split.title()} greedy correct structures", "Original-test sampled problems",
              "Mean correct structures / original-test sampled problem"]]
    for name, method in summary["methods"].items():
        value = method["sampled"].get("mean_unique_correct_structures")
        table.append([
            name, str(method[summary.get("primary_split", "test")].get("correct_expression_structures", "missing")),
            str(method["sampled"]["complete_problems"]), "missing" if value is None else f"{value:.4f}",
        ])
    return table


def measurement_scope(summary: dict, *, for_card: bool = False) -> str:
    """Shared split/resource disclosure for every generated presentation surface."""
    continued = bool(summary.get("continuation"))
    resource_note = (
        ""
        if for_card
        else (
            "Probes are training examples. Stored evaluation tokens include reused original-model outcomes; "
            "parent fresh evaluations are separate from the three-condition diagnostic table. "
            "Training tokens are cumulative committed-candidate tokens. Phase wall hours include overhead; "
            "for the continuation they cover added work only, and control time excludes offline downtime and the unknown unlogged outage tail. "
            "These are not GPU compute-hour measurements. "
            if continued
            else "Probes are training examples. Training tokens are committed-candidate tokens; stored evaluation tokens cover persisted evaluation rows. "
            "Phase wall hours include checkpointing and overhead, not isolated GPU compute-hour measurements. "
        )
    )
    reuse_card_note = (
        "The continuation reuses the original model's older test, hard, probe and sampled evaluations from the pinned pilot. "
        if (for_card and continued)
        else ""
    )
    return (
        "Accuracy columns use one greedy response per problem. Hard is the five-number split. "
        "pass@1, pass@8 and sampled diversity ([Chen et al., 2021](https://arxiv.org/abs/2107.03374)) always use the fixed original-test subset, "
        + ("including in this continuation. " if continued else "not a separate benchmark. ")
        + reuse_card_note
        + resource_note
        + "MiniLM receives complete response strings but truncates at its [pinned 256 WordPiece-token limit]"
        "(https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/blob/1110a243fdf4706b3f48f1d95db1a4f5529b4d41/sentence_bert_config.json). "
        "The historical verifier accepts restricted [Python expression syntax](https://docs.python.org/3.12/reference/expressions.html), either bare or in one complete answer block. "
        "It can ignore surrounding prose and extra unmatched delimiters. "
        + summary["interval_scope"]
    )


def correction_note(slug: str, audit: dict | None = None) -> str:
    """Link dated documentation revisions to the original immutable publication receipt."""
    receipt = "publication.json" if slug == "pilot" else f"publication-{slug}.json"
    root = "https://github.com/BurnyCoder/evolutionary-strategies-novelty-search-llm-training"
    published = read_json(Path("reports") / receipt, {})
    raw = (f"[Immutable raw measurements]({published['artifacts']}/tree/{published['revisions']['artifacts']}). "
           if published else "")
    if audit:
        return (audit_description(audit) + f" [Independent scientific audit and row-level evidence]({REVIEW_URL}). "
                + f"[Independent review, 2026-12-05]({NEURIPS_REVIEW_URL}). "
                + f"[Independent CPU audit, 2026-12-06]({INDEPENDENT_AUDIT_URL}). "
                + raw + f"[Pinned decoding defaults]({QWEN}).")
    return ("Documentation correction dated 2026-11-12; raw evidence and weights are unchanged. "
            + raw +
            f"[Predecessor revisions]({root}/blob/cf0a402/reports/{receipt}). "
            f"[Independent corrections and evidence gaps]({root}/blob/main/reports/independent-corrections-2026-11-12.md). "
            "Old audit verdicts are retained as historical records, not independent proof. "
            "Generation-zero tensors and a complete historical embedding/archive trajectory are unavailable.")


def replace_generated_block(path: Path, label: str, body: str) -> bool:
    """Swap the text between `<!-- BEGIN/END GENERATED {label} -->`; hand-written text around it is untouched.

    Returns False, leaving the file unchanged, when the file or either marker is missing.
    """
    if not path.exists():
        return False
    text = path.read_text(encoding="utf-8")
    start, end = f"<!-- BEGIN GENERATED {label} -->", f"<!-- END GENERATED {label} -->"
    if start not in text or end not in text:
        return False
    before, after = text.split(start, 1)[0], text.split(end, 1)[1]
    path.write_text(before + start + body + end + after, encoding="utf-8", newline="\n")
    return True


def refresh_readme(path: Path, summary: dict, table: list[list[str]]) -> None:
    """Replace only the explicitly marked result block from the same recorded summary."""
    label = "CONTINUATION" if summary.get("continuation") else "PILOT"
    slug = "continuation-seed0-gen100" if summary.get("continuation") else "pilot"
    result = (
        f"\n{summary['finding']}\n\n{outcome_description(summary)}\n\n{markdown_table(table)}\n\n"
        f"{summary['interval_scope']} [Full report](reports/experiment-{slug}.md).\n"
    )
    for extra in (dynamics_description(summary), template_description(summary)):
        if extra:
            result += f"\n{extra} [Review]({NEURIPS_REVIEW_URL}).\n"
    if audit := summary.get("scientific_audit"):
        result += f"\n{audit_description(audit)} [Evidence]({REVIEW_URL}).\n"
    replace_generated_block(path, f"{label} RESULTS", result)


def outcome_description(summary: dict) -> str:
    """Explain observed benefits and failures without changing endpoints or selecting models."""
    methods = summary["methods"]
    split = summary.get("primary_split", "test")
    if not all(methods[name]["training_complete"] and methods[name][split]["complete"] for name in methods):
        return f"The paired final-checkpoint {split} comparison is still incomplete."
    original = methods["original"]
    trained = [methods[name] for name in ("main", "reward_only")]
    sentences = []
    changes = summary.get("longitudinal", {}).get("changes", {})
    if len(changes) == 2 and all(change["difference"] > 0 for change in changes.values()):
        sentences.append("Both arms improved over their earlier checkpoints when evaluated on the same fresh problems.")
    if all(method[split]["accuracy"] > original[split]["accuracy"] for method in trained):
        sentences.append(
            "Both trained checkpoints score higher than the original model on this set. "
            "That contrast mixes arithmetic gains with learning the short answer format, since the original often reaches the token cap. "
            "The main-versus-control comparison is the registered test of added novelty, but with one seed pair and the small applied novelty term "
            "measured in the dose check it cannot settle whether novelty helps."
        )
    if all(method[split]["validity"] > original[split]["validity"] for method in trained):
        sentences.append(f"Both also produce more legal expressions on the three/four-number {split} problems. Legality alone does not mean the target was reached.")
    if all(method["hard"]["complete"] for method in methods.values()):
        if all(method["hard"]["accuracy"] == 0 for method in trained):
            sentences.append("Neither trained checkpoint solves a five-number hard problem in this evaluation.")
        if all(method["hard"]["validity"] < original["hard"]["validity"] for method in trained):
            sentences.append("Both have lower expression validity on the five-number hard problems than the original model, so the validity improvement does not transfer uniformly.")
        elif all(method["hard"]["validity"] > original["hard"]["validity"] for method in trained):
            sentences.append("Both also increase expression validity on the five-number hard problems, though hard exact accuracy stays below 1%.")
    return " ".join(sentences) or "The tables retain all observed outcomes; no broader performance claim follows from this single seed."


def intervention_description(summary: dict) -> str:
    """Describe whether the bonus changes update weights, without implying a trajectory replay."""
    sentences = [
        f"Descriptive diagnostic: compare the main arm's Z(Q) + {summary['novelty_weight']} N with Z(Q) on its recorded populations. "
        "The control computes novelty but applies coefficient zero, so its novelty-induced weight changes are zero. "
        "This local comparison does not simulate the counterfactual training trajectory."
    ]
    for name, method in summary["methods"].items():
        diagnostic = method["training_observations"]["weight_diagnostic"]
        if diagnostic["generations_observed"]:
            tiny = diagnostic.get("candidates_tiny_positive_novelty", 0)
            tiny_note = (
                f" (of which {tiny} had tiny < 1e-5 float32 cosine rounding residue from identical normalized embeddings)"
                if tiny
                else ""
            )
            sentences.append(
                f"{name}: positive novelty in {diagnostic['candidates_positive_novelty']} of "
                f"{diagnostic['candidates_observed']} candidates{tiny_note}; changed update weights in "
                f"{diagnostic['generations_weight_changed']} of {diagnostic['generations_observed']} generations "
                f"({diagnostic['candidates_weight_changed']} candidate weights)."
            )
    if dynamics := dynamics_description(summary):
        sentences.append(dynamics)
    return " ".join(sentences)


def dynamics_description(summary: dict) -> str:
    """Quantify how strongly novelty entered the update and how far the arms' updates diverged.

    Added by the 2026-12-05 audit as a post-hoc, descriptive analysis of recorded coefficients;
    common-bonus sibling-coupling math corrected by the 2026-12-06 independent CPU audit.
    """
    strength = summary["methods"].get("main", {}).get("training_observations", {}).get("treatment_strength")
    divergence = summary.get("arm_divergence")
    if not strength or strength.get("mean_share") is None or not divergence or divergence.get("cumulative_cosine") is None:
        return ""
    return (
        f"Post-hoc dose check: the novelty term supplied on average {100 * strength['mean_share']:.2f}% "
        f"(maximum {100 * strength['max_share']:.2f}%) of the norm of each applied main-arm coefficient vector, "
        f"and the largest per-candidate bonus was {strength['max_bonus']:.4f} in z-score units. "
        + (f"A share of {100 * strength['common_share_of_bonus']:.0f}% of the novelty term's norm was common to all candidates; "
           "unlike a history-only bonus (where that common mean carries 1/N of the expected update), within-generation sibling comparisons "
           "couple candidates so its expectation does not reduce to 1/N, while the uncentered mean still adds perturbation variance. "
           if strength.get("common_share_of_bonus") is not None else "")
        + "Both arms use the same perturbation seeds, so coefficient cosines approximate update-direction cosines. "
        f"The arms' coefficients first differ at generation {divergence['first_differing_generation']}; "
        f"their cosine is {divergence['final_cosine']:.2f} at generation {divergence['generations']} "
        f"and {divergence['cumulative_cosine']:.2f} for the cumulative displacement. "
        f"The direct novelty norm ‖γN‖ is {100 * divergence['direct_fraction_of_difference']:.1f}% of the main-minus-control "
        "coefficient difference norm ‖W_main − W_control‖; the remaining discrepancy reflects diverging task z-scores once the trajectories separated. "
        "Almost all of the coefficient difference therefore comes from the arms' diverging task scores. One seed pair cannot tell "
        "whether that divergence reflects a systematic novelty effect or seed-specific trajectory variability."
    )


def template_description(summary: dict) -> str:
    """Describe answer forms and subtraction-only solvability on the primary split (post hoc, descriptive)."""
    split = summary.get("primary_split", "test")
    forms = {name: method.get("templates", {}).get(split) for name, method in summary["methods"].items()}
    main, control, original = forms.get("main"), forms.get("reward_only"), forms.get("original")
    if not main or not control:
        return ""
    text = (
        f"Post-hoc answer-form check on the {split} set: {main['correct_subtraction_only']} of {main['correct']} correct main answers and "
        f"{control['correct_subtraction_only']} of {control['correct']} correct control answers use only subtraction, as do "
        f"{main['legal_wrong_subtraction_only']} of {main['legal_wrong']} and {control['legal_wrong_subtraction_only']} of "
        f"{control['legal_wrong']} legal but wrong answers. Exhaustive search finds a subtraction-only solution for "
        f"{main['subtraction_solvable_problems']} of {main['responses']} problems. Accuracy on those problems is "
        f"{_percent(main['accuracy_subtraction_solvable'])} for main and {_percent(control['accuracy_subtraction_solvable'])} for control; "
        f"on the rest it is {_percent(main['accuracy_not_subtraction_solvable'])} and {_percent(control['accuracy_not_subtraction_solvable'])}."
    )
    subsets = summary.get("longitudinal", {}).get("subtraction_subsets", {})
    if len(subsets) == 2 and all("not_solvable" in value for value in subsets.values()):
        parent = (summary.get("continuation") or {}).get("parent_generation", "parent")
        changes = "; ".join(
            f"{name} {100 * value['not_solvable']['difference']:+.2f} pp "
            f"[{100 * value['not_solvable']['low']:+.2f}, {100 * value['not_solvable']['high']:+.2f}]"
            for name, value in subsets.items()
        )
        text += (f" On problems without a subtraction-only solution, the change from each arm's generation-{parent} checkpoint was "
                 f"{changes} (exploratory paired intervals).")
    if original:
        text += (f" The original model reached the token cap on {original['truncated']} of {original['responses']} responses; "
                 f"the trained arms on {main['truncated']} and {control['truncated']}.")
    return text


def replay_evidence() -> dict:
    """Read the optional GPU optimizer-replay record produced by scripts/replay_updates.py."""
    return read_json(REPLAY_EVIDENCE, {})


def replay_description() -> str:
    """Summarize the recorded-update replay without overstating what a match establishes."""
    evidence = replay_evidence()
    checks = [check for check in evidence.get("comparisons", []) if check.get("role") == "endpoint"]
    if not checks:
        return ""
    matched = [check for check in checks if check["identical"]]
    # Restart checkpoints saved mid-run are reported separately from the final masters of both studies.
    middle = [check for check in evidence.get("comparisons", []) if check.get("role") == "intermediate"]
    controls = evidence.get("negative_controls", [])
    sentence = (
        f"Optimizer replay (2026-12-05): re-applying every recorded coefficient vector with its recorded perturbation seeds "
        f"to the pinned base weights reproduced {len(matched)} of {len(checks)} saved final FP32 masters of the two studies"
        + (f", and {sum(c['identical'] for c in middle)} of {len(middle)} intermediate checkpoints," if middle else "")
        + " bit for bit"
    )
    if controls:
        names = ", ".join(sorted({control["name"].split(" (")[0] for control in controls}))
        sentence += f"; all {len(controls)} negative controls ({names}) failed to match" if all(
            not control["identical"] for control in controls) else "; at least one negative control unexpectedly matched"
    sentence += ". "
    if len(matched) == len(checks):
        sentence += ("Generation-zero equality with the pinned weights is therefore inferred from the end states, not observed in a saved snapshot. "
                     "The replay checks weights only; the historical embedding and archive trajectory remains unavailable.")
    else:
        sentence += "Mismatched masters are listed with their largest differences in the replay record."
    return sentence


def coverage_description(summary: dict) -> str:
    """Expose observed denominators so partial evaluation cannot look complete."""
    sentences = []
    for name, method in summary["methods"].items():
        splits = ", ".join(
            f"{split} {method[split]['n']}/{method[split]['expected']}" for split in ("fresh", "test", "hard", "probes") if split in method
        )
        sampled = method["sampled"]
        sentences.append(
            f"{name}: greedy problems {splits}; sampled complete problems "
            f"{sampled['complete_problems']}/{sampled['expected']}."
        )
    return " ".join(sentences) or "No evaluation rows have been recorded."


def continuation_description(experiment: dict) -> str:
    """Explain the distinct follow-up endpoint and clock using recorded configuration."""
    config = experiment["config"]
    spec = config["continuation"]
    budget = (
        f"The separate cap is {config['total_seconds'] / 3600:g} hours, with {config['train_seconds'] / 3600:g} hours "
        f"per training arm and {config['final_seconds'] / 3600:g} hours for final work; the original five-day allocation also applies. "
    )
    if experiment.get("recovery"):
        budget = recovery_description(experiment) + " "
    return (
        f"This follow-up continues each arm's own generation-{spec['parent_generation']} FP32 checkpoint "
        f"to a fixed target of {spec['target_generation']} generations. The protocol specifies carrying over the archive, RNGs and global schedules. "
        "The intended training intervention was duration. The original pilot was already observed and published. "
        f"The new primary endpoint is the fresh {spec['fresh_manifest']['splits']['fresh']['count']}-problem set, "
        "excluding all earlier number multisets. The original test is secondary. Parent checkpoints receive fresh-only "
        "evaluation after continuation training, so the change contrast pairs four outcomes per problem. "
        + budget
        + "Parent deadlines remain immutable. No stopping or checkpoint selection depends on interim accuracy. "
        "The original pretrained baseline's older outcomes are reused with their source hash; its fresh outcomes were evaluated in the continuation. "
        "This is a single-seed, pilot-motivated follow-up, not a test of seed robustness."
    )


def recovery_description(experiment: dict) -> str:
    """Disclose the expired attempt and new registered allowance, without hiding downtime."""
    recovery, config = experiment["recovery"], experiment["config"]
    deadline = datetime.fromtimestamp(recovery["source_deadline"], timezone.utc).isoformat()
    generations = recovery["source_generations"]
    return (
        f"The earlier execution was interrupted after main generation {generations['main']} and control generation "
        f"{generations['reward_only']}, with {recovery['saved_candidates']} candidates saved in the next control population. "
        f"Its deadline ({deadline}) expired during the outage; that attempt remains incomplete. "
        f"The separately registered recovery grants at most {config['total_seconds'] / 3600:g} hours, "
        f"including {config['train_seconds'] / 3600:g} for unfinished control training and "
        f"{config['final_seconds'] / 3600:g} for final work, capped by the original whole-week deadline. "
        "This amends the pretrained-stage allocation and may displace later studies. The main checkpoint is reused unchanged. "
        "The initially rewritten recovery checkpoint was subsequently overwritten. Its complete initialization state cannot now be verified. "
        "Training hours add the recorded phase intervals before and after restart; the offline gap is excluded from these intervals, "
        "but remains part of the expired attempt's wall-clock history. Model-execution elapsed time refers to the recovery clock. "
        "The earlier execution allowance was not met, regardless of recovery completion."
    )


def continuation_table(summary: dict) -> list[list[str]]:
    """Separate fresh learning changes and newly consumed training resources from totals."""
    table = [["Condition", "Parent fresh accuracy", "Final fresh accuracy", "Added generations", "Added train tokens", "Added train hours"]]
    for name in ("main", "reward_only"):
        method = summary["methods"][name]
        added = method["added_training_observations"]
        table.append([
            name, _percent(summary["longitudinal"]["parents"][name].get("accuracy")),
            _percent(method["fresh"].get("accuracy")), str(added["generations"]),
            str(added["generated_tokens"]), f"{method['training_seconds'] / 3600:.3f}",
        ])
    return table


def restart_replay_description(summary: dict) -> str:
    """Keep the actual observed replay claim narrower than full-trajectory equivalence."""
    audit = summary.get("restart_replay_audit", {})
    if not audit:
        return ""
    return (
        f"The historical replay-audit file reports comparison of {audit['replayed_rows']} naturally replayed GPU responses "
        f"from the unfinished candidate. Exact response, token and verifier matches: {audit['all_exact']}; "
        f"mismatched rows: {len(audit['mismatches'])}. These are historical audit assertions; the independent trace check "
        "regrades and compares repeated training responses directly. Only timestamps and batch duration were excluded. "
        "This checks the observed candidate replay, not arbitrary hardware changes or a complete optimization trajectory."
    )


def plot_results(directory: Path, summary: dict, output: Path) -> None:
    """Use zero-based axes with shared, data-driven limits across compared conditions.

    Tick units: https://matplotlib.org/stable/api/ticker_api.html .
    Each panel scales to its observed maximum; accuracy includes interval endpoints.
    """
    output.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.2), layout="constrained")
    colors = {"main": "#157f67", "reward_only": "#bc681e"}
    plotted = False
    keys = ("quality", "novelty", "accuracy")
    maxima = dict.fromkeys(keys, 0.0)
    last_generation = 1
    for name, color in colors.items():
        rows = read_json(directory / name / "metrics.json", [])
        for axis, key in zip(axes, keys, strict=True):
            if rows:
                axis.plot([r["generation"] for r in rows], [r[key] for r in rows], label=name, color=color, marker="o", markersize=3)
                maxima[key] = max(maxima[key], max(row[key] for row in rows))
                last_generation = max(last_generation, max(row["generation"] for row in rows))
                plotted = True
    for axis, key in zip(axes, keys, strict=True):
        bound = 2 if key == "novelty" else 1
        axis.set(xlabel="Generation", ylabel=key, ylim=(0, min(bound, max(0.001, 1.15 * maxima[key]))), xlim=(0.5, last_generation + 0.5))
        axis.xaxis.set_major_locator(MaxNLocator(integer=True))
        axis.set_xlabel("Generation", fontsize=13)
        axis.set_ylabel(key, fontsize=13)
        axis.tick_params(labelsize=12)
        axis.grid(alpha=0.2)
        if key == "accuracy":
            axis.yaxis.set_major_formatter(PercentFormatter(1))
    if plotted:
        axes[0].legend(fontsize=12)
    else:
        axes[0].text(
            0.5, 0.5, "No committed training observations", transform=axes[0].transAxes, ha="center", fontsize=8
        )
    fig.suptitle("Population means; perturbed candidates, not final test performance\nZero-based axes; scale differs by metric", fontsize=14)
    fig.savefig(output / "training.png", dpi=160)
    plt.close(fig)
    fig, axis = plt.subplots(figsize=(7, 3.5), layout="constrained")
    split = summary.get("primary_split", "test")
    names = [name for name, m in summary["methods"].items() if "accuracy" in m[split]]
    upper = 1.0
    if names:
        means = np.array([summary["methods"][n][split]["accuracy"] for n in names])
        bounds = np.array([summary["methods"][n][split]["interval"] for n in names])
        upper = min(1, max(0.01, 1.15 * float(bounds.max())))
        axis.bar(
            names,
            means,
            color=[colors.get(n, "#607d9b") for n in names],
            yerr=np.maximum(0, np.vstack((means - bounds[:, 0], bounds[:, 1] - means))),
            capsize=5,
        )
    else:
        axis.text(0.5, 0.5, "No evaluation observations", transform=axis.transAxes, ha="center")
    axis.set(
        ylabel="Greedy exact accuracy", ylim=(0, upper), title=f"Held-out {split} accuracy; problem-bootstrap 95% intervals"
    )
    axis.yaxis.set_major_formatter(PercentFormatter(1))
    fig.savefig(output / "accuracy.png", dpi=160)
    plt.close(fig)
    plot_dynamics(summary, output)
    plot_architecture(output)


def plot_dynamics(summary: dict, output: Path) -> None:
    """Plot the novelty share of each applied update and the arms' update-direction cosine.

    Both panels are zero-based; the cosine panel spans its full meaningful range up to 1.
    """
    strength = summary["methods"].get("main", {}).get("training_observations", {}).get("treatment_strength", {})
    divergence = summary.get("arm_divergence") or {}
    shares, cosines = strength.get("share_by_generation") or [], divergence.get("cosine_by_generation") or []
    # One shared generation axis keeps each bar directly comparable with the cosine at the same generation.
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.0), layout="constrained", sharex=True)
    axes[0].set_xlim(0.5, max(len(shares), len(cosines), 1) + 0.5)
    axes[1].tick_params(labelbottom=True)
    if shares:
        values = [100 * (share or 0.0) for share in shares]
        axes[0].bar(range(1, len(values) + 1), values, color="#157f67")
        axes[0].set(ylim=(0, max(0.05, 1.15 * max(values))))
    axes[0].set(xlabel="Generation", ylabel="Novelty share of applied update (%)",
                title="Main arm: ||gamma N|| / ||W|| per generation")
    if cosines:
        generations = range(1, len(cosines) + 1)
        axes[1].plot(generations, [c if c is not None else np.nan for c in cosines], color="#444f9a", marker="o", markersize=3,
                     label="per-generation cosine")
        axes[1].axhline(divergence["cumulative_cosine"], color="#bc681e", linestyle="--",
                        label=f"cumulative displacement cosine {divergence['cumulative_cosine']:.2f}")
        axes[1].legend(fontsize=10, loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=2, frameon=False)
        axes[1].set(ylim=(min(0.0, np.nanmin([c for c in cosines if c is not None])), 1.05))
    axes[1].set(xlabel="Generation", ylabel="cos(W_main, W_control)", title="Shared-seed update direction similarity")
    for axis in axes:
        axis.xaxis.set_major_locator(MaxNLocator(integer=True))
        axis.grid(alpha=0.2)
    fig.suptitle("Post-hoc dose and divergence check from recorded coefficients (descriptive)", fontsize=13)
    fig.savefig(output / "dynamics.png", dpi=160)
    plt.close(fig)


def plot_architecture(output: Path) -> None:
    """Draw the executed pipeline as an ML-paper-style block diagram (stages from training.py/optimizer.py).

    Arrows are anchored to the boxes' patches, so Matplotlib clips them at box edges (patchA/patchB in
    https://matplotlib.org/stable/users/explain/text/annotations.html ). The grid keeps every arrow off other boxes.
    """
    columns, rows = (0.08, 0.29, 0.50, 0.72, 0.92), (0.86, 0.52, 0.16)
    boxes = {
        "data": (0, 0, "Synthetic Countdown splits\n(disjoint number multisets)"),
        "prompts": (1, 0, "Shared prompts per generation\n32 rotating + 16 fixed probes"),
        "generate": (2, 0, "BF16 greedy generation\n≤128 new tokens"),
        "grade": (3, 0, "Exact AST grader\nreward 1 / 0.1 / 0"),
        "z": (4, 0, "Population z-score\nZ_i of mean reward"),
        "noise": (1, 1, "30 seeded Gaussian candidates\nθ + σ·ε_i, σ = 0.001"),
        "embed": (2, 1, "MiniLM embeddings\nof probe answers"),
        "novelty": (3, 1, "Correct-only nearest-\nneighbour novelty N_i\n(memory 6 per probe)"),
        "weights": (4, 1, "W_i = Z_i + γN_i (main)\nW_i = Z_i (reward-only)"),
        "eval": (0, 2, "Final θ → held-out greedy\naccuracy, pass@k,\npaired bootstrap"),
        "master": (1, 2, "FP32 master weights θ\n(Qwen2.5-0.5B-Instruct)"),
        "update": (4, 2, "θ ← θ + (α/N) Σ W_i ε_i\nα = 5e-4, N = 30"),
    }
    arrows = [("data", "prompts"), ("prompts", "generate"), ("generate", "grade"), ("grade", "z"), ("noise", "generate"),
              ("generate", "embed"), ("embed", "novelty"), ("grade", "novelty"), ("z", "weights"), ("novelty", "weights"),
              ("weights", "update"), ("update", "master"), ("master", "noise"), ("master", "eval")]
    fig, axis = plt.subplots(figsize=(13, 5.4))
    axis.set_axis_off()
    texts = {key: axis.text(columns[column], rows[row], label, ha="center", va="center", fontsize=9.5, transform=axis.transAxes,
                            bbox={"boxstyle": "round,pad=0.45", "facecolor": "#e8f1fa", "edgecolor": "#185b96"})
             for key, (column, row, label) in boxes.items()}
    for start, end in arrows:
        axis.annotate("", xy=(0.5, 0.5), xycoords=texts[end], xytext=(0.5, 0.5), textcoords=texts[start],
                      arrowprops={"arrowstyle": "-|>", "color": "#4b5563", "shrinkA": 3, "shrinkB": 3,
                                  "patchA": texts[start].get_bbox_patch(), "patchB": texts[end].get_bbox_patch()})
    axis.text((columns[1] + columns[4]) / 2, rows[2] + 0.05, "next generation", ha="center", fontsize=9, style="italic",
              color="#4b5563", transform=axis.transAxes)
    axis.set_title("Full-weight ES with correctness-gated response novelty (one generation, repeated until the frozen budget)",
                   fontsize=12)
    fig.savefig(output / "architecture.png", dpi=160, bbox_inches="tight")
    plt.close(fig)


def paper_title(summary: dict) -> str:
    """Give the pilot and the longer continuation distinct paper titles."""
    if summary.get("continuation"):
        target = summary["continuation"].get("target_generation", "the target")
        return f"Correct-Response Novelty in Full-Weight LLM Evolution: Paired Continuation to Generation {target}"
    return "Correct-Response Novelty in Full-Weight LLM Evolution: Seed-Zero Pilot"


def write_paper(path: Path, experiment: dict, summary: dict, figures: Path, table: list[list[str]]) -> None:
    """Build the dated paper from the same canonical results and registered configuration."""
    from reportlab.lib import colors
    from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
    from reportlab.lib.units import inch
    from reportlab.platypus import Image, KeepTogether, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

    path.parent.mkdir(parents=True, exist_ok=True)
    styles = getSampleStyleSheet()
    styles["BodyText"].fontSize = 9
    styles["BodyText"].leading = 12.2
    styles["BodyText"].spaceAfter = 5.5
    styles["Heading2"].keepWithNext = True
    styles.add(ParagraphStyle("Reference", parent=styles["BodyText"], fontSize=7.8, leading=9.8, spaceAfter=1.5))
    styles.add(ParagraphStyle("Caption", parent=styles["BodyText"], fontSize=8.2, leading=10.5, spaceAfter=6, textColor=colors.HexColor("#374151")))
    story = []

    def paragraph(text, style="BodyText"):
        # ReportLab's built-in Helvetica lacks U+2016 (‖), which otherwise renders as a missing-glyph box.
        story.append(Paragraph(text.replace("\u2016", "||"), styles[style]))

    def figure(image_path: Path, width: float, height: float, caption: str) -> None:
        story.append(KeepTogether([
            Image(str(image_path), width=width, height=height),
            Paragraph(caption.replace("\u2016", "||"), styles["Caption"]),
        ]))

    def section(title, body):
        paragraph(title, "Heading2")
        paragraph(body)

    config = experiment.get("config", read_json(Path("configs/pilot.json"), {}))
    continued = bool(summary.get("continuation"))
    split = summary.get("primary_split", "test")
    study_word = "continuation" if continued else "pilot"
    title = paper_title(summary)
    paragraph(title, "Title")
    paragraph('Libor "Burny" Burian', "Heading2")
    paragraph(html.escape(AFFILIATION))
    paragraph(report_date().date().isoformat())
    dynamics = dynamics_description(summary)
    section(
        "Abstract",
        "We test an adaptation of historical response novelty to full-weight Gaussian evolution strategies on witnessed arithmetic problems. "
        "The comparison uses one paired training seed and the original pretrained instruction model without task-specific updates here. "
        + html.escape(summary["finding"])
        + (" A post-hoc analysis of the recorded update coefficients shows that the novelty term was a small part of each update, "
           "while the two arms' update directions still diverged; with a single seed pair, a systematic novelty effect cannot be "
           "separated from seed-specific trajectory variability." if dynamics else "")
        + " Problem-resampling intervals exclude training-seed variability. All tables are generated from persisted evaluations; incomplete outcomes are labeled.",
    )
    section(
        "Context, motivation and introduction",
        "The experiment asks whether exploration among correct answer forms improves held-out task success. "
        "ExTra [1] supplies the historical semantic novelty concept; ES at Scale [2] supplies the full-weight optimization reference. "
        "Their combination uses population-level ES rather than GRPO, with a different sibling population and task, so it is an adaptation rather than a reproduction. "
        "A reward-only ES control is necessary because ES can itself change solution coverage [3].",
    )
    section(
        "Background and related work",
        "Novelty-seeking ES was previously studied in control [4]. LLM-specific alternatives include EVOL-RL's within-group novelty [5], "
        "DARLING's quality/diversity objective [6], and the model/task coevolution of AC/DC [7]. These use different training or population mechanisms. "
        "The literature notes distinguish prompt evolution, artifact search and model-parameter training. "
        "Only explicitly identified dependencies have pinned code/license checks; peripheral references are not implementation validations.",
    )
    section(
        "Method",
        f"The model is {html.escape(config['model_id'])}, revision {config['model_revision']}. "
        f"Each generation evaluates {config['population']} independent Gaussian candidates (sigma {config['sigma']}) "
        f"on {config['rotating_count']} rotating training problems and {config['probe_count']} fixed training probes. "
        f"Population-z-scored task reward is combined with {config['novelty_weight']} times correctness-gated cosine novelty for the main condition. "
        f"The archive retains up to {config['memory_size']} embeddings per probe after historical correctness gating and seeded insertion. "
        f"These coefficients weight noise directly, without another normalization; effective alpha is {config['alpha']}. "
        "FP32 masters reconstruct BF16 candidates afresh and tied tensors are updated once. Prefix regeneration and backpropagation are absent.",
    )
    paragraph(html.escape(model_description(summary)))
    if (figures / "architecture.png").exists():
        figure(
            figures / "architecture.png", 6.6 * inch, 2.74 * inch,
            "Figure 1: one ES generation as executed. Both arms share data, prompts, seeds and grading; "
            f"only the novelty coefficient gamma differs ({config['novelty_weight']} for main, 0 for reward-only).",
        )
    paragraph(
        "For candidate i, Q_i is the mean response reward: exact success receives 1, a legal expression using every supplied "
        "number but missing the target receives 0.1, and an invalid expression receives 0. "
        "For probe p, n_i,p = I(correct_i,p) [1 - max cosine(e_i,p, z)], with cosine clamped to [-1, 1] so n_i,p lies in [0, 2]. "
        "The reference set consists of correct historical responses and correct responses from other candidates on that same probe; "
        "self-comparisons are excluded. An empty set has maximum zero (giving n_i,p = 1). N_i is the probe mean. History is frozen "
        "while scoring the whole generation, then correct embeddings are appended in seeded shuffled order and the oldest entries are removed."
    )
    paragraph(
        "Z_i = (Q_i - mean(Q)) / (std_population(Q) + 1e-8), with zero Z for constant Q. "
        f"W_i = Z_i + {config['novelty_weight']} N_i for the main arm and W_i = Z_i for control. "
        "The update is theta_next = theta + (alpha / population) sum_i W_i epsilon_i. "
        "Each epsilon_i is independent standard Gaussian noise over every unique parameter tensor. "
        "As in ExTra [1], no re-centering follows the addition, so a bonus shared by all candidates remains. In ES that shared part "
        "adds c times the sum of epsilon_i, where c is the population-mean bonus. Only under history-only novelty (where each candidate's "
        "bonus is independent of other candidates' perturbations) does its expectation equal 1/N of the novelty term's expected update; "
        "because within-generation sibling comparisons couple candidates, the expectation does not reduce to 1/N in general, while the "
        "uncentered mean still adds perturbation variance [16]. Alpha includes the inverse-noise factor [2]; it is not "
        "an additional alpha/sigma update. MiniLM is frozen, and both conditions compute the same categories of probe work. "
        "Complete response strings are passed to MiniLM, whose pinned sentence_bert_config.json caps inputs at 256 WordPiece tokens "
        "including special tokens [9]. This is not a guarantee that every response token contributes to novelty."
    )
    paragraph(
        "Protocol amendment A replaced combined-reward ranks with source-aligned z-scored quality plus post-normalization novelty. "
        "It was published after calibration and partial original-model evaluation were visible, but before either trained condition began. "
        "The run records describe both arms as starting from the original pretrained weights; their generation-zero tensors "
        "were not retained. " + (html.escape(replay_description()) + " " if replay_description() else
                                 "Equality therefore cannot be independently re-established from a snapshot. ")
        + "Recorded coefficients follow the amended rule. "
        "The original registration, changed configuration, code revisions and unchanged absolute deadline are retained in the run record. "
        "This ordering follows ES at Scale Algorithm 2 and ExTra Equation 2; it is not evidence that the hybrid outperforms the abandoned rule."
    )
    if summary.get("continuation"):
        section("Registered longer continuation", html.escape(continuation_description(experiment)))
        if summary.get("restart_replay_audit"):
            paragraph(html.escape(restart_replay_description(summary)))
    section(
        "Data, evaluation and preregistered analysis",
        "Synthetic problems have exact rational witnesses. Global number-multiset isolation prevents permutations or alternative targets crossing splits. "
        "Only supplied integer literals and binary +, -, *, / in Python expression syntax are accepted [10]. "
        "The historical grader accepts a bare expression or one complete answer block. An extra unmatched delimiter can be ignored. "
        "Unary signs, powers, floor division, extra literals and unparenthesized line breaks are rejected. "
        "Greedy accuracy on the designated primary split at the final scheduled checkpoint is primary. "
        f"The directional hypothesis is falsified for this {study_word} if main minus control accuracy is nonpositive. "
        "A paired problem bootstrap quantifies conditional uncertainty. Sampled pass@k is the exact uniform-subset success "
        "probability; unbiasedness for model draws assumes independent samples [8]. Both decoding paths inherit Qwen's "
        "default repetition penalty of 1.1 [12]. Exact matched-pair sensitivity uses an exact two-sided McNemar test [13]. "
        "Validation cannot select checkpoints. Exact dataset hashes, schedules, timing rules and sampling settings are recorded in "
        + ("reports/preregistration-recovery.md and configs/continuation-recovery.json."
           if summary.get("recovery") else "reports/preregistration-continuation.md and configs/continuation.json."
           if summary.get("continuation") else "reports/preregistration.md and configs/pilot.json."),
    )
    manifest = experiment.get("dataset_manifest", read_json(Path("data/manifest.json"), {}))
    counts = manifest.get("splits", {})
    paragraph(
        "Dataset counts: " + ", ".join(f"{name} {item['count']}" for name, item in counts.items()) + ". "
        f"Greedy responses allow at most {config['max_new_tokens']} new tokens. "
        f"The sampled evaluation uses {config['samples_per_problem']} responses on each of "
        f"{config['sampled_problem_count']} fixed original-test problems (never the fresh split), with temperature {config['sampled_temperature']}, "
        f"top-p {config['sampled_top_p']} and top-k disabled. pass@k = 1 - C(n-c,k)/C(n,k), where c is the number "
        f"of correct samples. Intervals use {config['bootstrap_replicates']} paired resamples, seed {config['data_seed']}."
    )
    section("Results and claims", html.escape(summary["finding"]))
    if audit := summary.get("scientific_audit"):
        section("Independent grading and paired sensitivity analysis", html.escape(audit_description(audit)))
    cells = [[Paragraph(html.escape(cell.replace("Original-test", "Original test")), styles["BodyText"]) for cell in row] for row in table]
    result = Table(cells, colWidths=[64, 67, 87, 64, 52, 52, 66], repeatRows=1)
    result.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#dce9f5")),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("GRID", (0, 0), (-1, -1), 0.25, colors.lightgrey),
            ]
        )
    )
    story.extend([result, Spacer(1, 12)])
    paragraph(html.escape(coverage_description(summary)))
    if summary.get("continuation"):
        continued = Table(
            [[Paragraph(html.escape(cell), styles["BodyText"]) for cell in row] for row in continuation_table(summary)],
            colWidths=[72, 80, 80, 65, 85, 70], repeatRows=1,
        )
        continued.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#dce9f5")),
            ("VALIGN", (0, 0), (-1, -1), "TOP"), ("GRID", (0, 0), (-1, -1), 0.25, colors.lightgrey),
        ]))
        story.extend([continued, Spacer(1, 8)])
        paragraph("Fresh accuracy is primary. The change contrasts and old-test comparison below are descriptive secondary analyses. "
                  "Train tokens in the later diagnostic table are cumulative; training hours and this table's added tokens concern the continuation only.")
    primary = summary.get("primary")
    if primary:
        paragraph(
            f"Main minus control: {primary['difference'] * 100:.3f} percentage points; paired 95% interval "
            f"[{primary['low'] * 100:.3f}, {primary['high'] * 100:.3f}], on {primary['n']} paired problems."
        )
    comparisons = comparison_table(summary)
    if len(comparisons) > 1:
        paired = Table(
            [[Paragraph(html.escape(cell), styles["BodyText"]) for cell in row] for row in comparisons],
            colWidths=[174, 82, 140, 56], repeatRows=1,
        )
        paired.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#dce9f5")),
            ("VALIGN", (0, 0), (-1, -1), "TOP"), ("GRID", (0, 0), (-1, -1), 0.25, colors.lightgrey),
        ]))
        story.extend([paired, Spacer(1, 6)])
        paragraph("Secondary comparisons are descriptive estimates with unadjusted intervals.")
    figure(
        figures / "accuracy.png", 5.7 * inch, 2.85 * inch,
        f"Figure 2: held-out {split}-split greedy exact accuracy with paired problem-bootstrap 95% intervals "
        "(conditional on one training seed). " + html.escape(summary["interval_caveat"]),
    )
    paragraph("Probe performance, validity and resources", "Heading2")
    diagnostics = Table(
        [[Paragraph(html.escape(cell.replace("Training-probe", "Training probe")), styles["BodyText"]) for cell in row] for row in diagnostic_table(summary)],
        colWidths=[64, 64, 64, 64, 68, 68, 60],
        repeatRows=1,
    )
    diagnostics.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#dce9f5")),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("GRID", (0, 0), (-1, -1), 0.25, colors.lightgrey),
            ]
        )
    )
    story.extend([diagnostics, Spacer(1, 8)])
    paragraph("Within-problem expression diversity", "Heading2")
    diversity = Table(
        [[Paragraph(html.escape(cell), styles["BodyText"]) for cell in row] for row in diversity_table(summary)],
        colWidths=[80, 110, 110, 152], repeatRows=1,
    )
    diversity.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#dce9f5")),
        ("VALIGN", (0, 0), (-1, -1), "TOP"), ("GRID", (0, 0), (-1, -1), 0.25, colors.lightgrey),
    ]))
    story.extend([diversity, Spacer(1, 8)])
    paragraph(
        f"Greedy structure counts equal the number of successful {split} problems because only one answer is generated per problem. "
        "The sampled statistic counts distinct correct canonical ASTs within each problem before averaging, including zeros. "
        "It measures syntactic diversity, not algebraic or semantic equivalence."
    )
    paragraph(
        "Train tokens count candidates in committed generations; evaluation tokens count persisted evaluation responses. "
        "Calibration, validation, interrupted batches and replay costs are excluded from these two table columns. "
        "Training hours are wall-clock phase duration and include checkpointing, not GPU compute time. "
        + (
            "In this continuation, train tokens in the diagnostic table are cumulative (generations 1–100), phase wall hours "
            "cover added continuation intervals only (excluding offline downtime and the unknown unlogged outage tail), "
            "and original-model stored evaluation tokens include reused pilot evaluations. "
            if continued
            else ""
        )
        + "Probes are training examples, not held-out data."
    )
    section(
        "Did the novelty bonus affect optimization?",
        html.escape(intervention_description(summary)) + " High-dimensional Gaussian near-orthogonality justifies comparing "
        "coefficient-space norms and cosines across shared perturbation seeds [14]; full diagnostics appear in [15] and [16].",
    )
    if dynamics and (figures / "dynamics.png").exists():
        figure(
            figures / "dynamics.png", 6.6 * inch, 2.2 * inch,
            "Figure 3: post-hoc novelty share ‖γN‖/‖W‖ per generation (left) and cosine similarity between main and control "
            "applied coefficient vectors under shared perturbation seeds (right).",
        )
    if forms := template_description(summary):
        section("Answer forms and subtraction-only solvability (post hoc)", html.escape(forms))
    section(
        "Training dynamics and output inspection",
        "Population metrics describe perturbed candidates, not the master checkpoint. "
        f"Reward is the optimization signal; no cross-entropy loss is optimized in this {study_word}. "
        f"The interactive result page shows the same first {split} problems across methods, including failures, without choosing examples by outcome.",
    )
    figure(
        figures / "training.png", 6.2 * inch, 2.17 * inch,
        "Figure 4: perturbed-candidate population means on training prompts (quality, novelty, exact accuracy); not held-out performance.",
    )
    for name, examples in summary["examples"].items():
        if examples:
            # The first four problem IDs, identical across conditions and fixed before outcomes were seen.
            section("Fixed examples: " + name, "<br/>".join(
                html.escape(row["problem_id"]) + " - "
                + ("correct" if row["correct"] else "legal, wrong target" if row["valid"] else "invalid")
                + ": " + html.escape(row["prompt"]) + " Output: " + html.escape(row["response"])
                for row in examples[:4]
            ))
    section(
        "Implications and discussion",
        html.escape(outcome_description(summary)) + " "
        f"This {study_word} is a controlled objective intervention under one initialization/seed schedule. "
        "It can identify a conditional difference or a feasibility failure, but cannot establish a general advantage of novelty training. "
        "Any improvement must be checked across additional seeds and separated from probe memorization. "
        "A rise in novelty alone, or a selected qualitative example, is insufficient evidence.",
    )
    template_status = subtraction_template_status(summary)
    template_limitation = (
        "Both trained arms concentrate on subtraction-only answers, a template that also earns the 0.1 legality credit. "
        if template_status == "both_majority"
        else "Fewer than half of either trained arm's correct answers are subtraction-only at this stage (see the answer-form check). "
        if template_status == "both_minority"
        else "Subtraction-only answers do not form a majority in both trained arms at this stage (see the answer-form check). "
    )
    section(
        "Limitations",
        "Training-seed sensitivity is unmeasured. Embedding similarity is a proxy and may reward irrelevant wording; "
        "canonical expression trees are an independent syntactic diagnostic, not full algebraic equivalence. "
        "Synthetic arithmetic does not measure general language quality. Similar pretraining patterns cannot be excluded. "
        "The fixed-probe objective can overfit. Small time budgets, laptop thermal variability and batch-level floating-point behavior limit extrapolation. "
        "CPU tests, report generation, audits and backups ran alongside training; elapsed times are descriptive, not isolated systems benchmarks. "
        "Secondary endpoints are descriptive; no multiple-comparison significance claims are made. "
        "The applied novelty term was small relative to the task z-scores (see the dose check), so the experiment weakly tests novelty "
        "at this coefficient and probe averaging; it says little about a materially weighted bonus. "
        "The arms' coefficient difference is almost entirely induced by diverging task scores rather than the direct novelty term; "
        "whether that divergence is systematic or seed-specific is unestimated without more seed pairs or a placebo-perturbation control. "
        + template_limitation
        + "Generation-zero tensors and the complete historical embedding/archive trajectory were not retained. "
        + ("The optimizer replay infers initialization from end states; it does not restore the embedding/archive history. "
           if replay_description() else
           "Historical initialization audits cannot replace these missing inputs for independent recomputation. ")
        + "The current verification checks raw grades, schedules, coefficients and final exports [11, 16]; it does not reconstruct every historical novelty distance.",
    )
    section(
        "Conclusion",
        html.escape(summary["finding"])
        + " Multi-seed studies and archive ablations require a separately frozen amendment after this result is published.",
    )
    section(
        "Appendix: reproducibility and failures",
        "Restore both pinned evidence releases and their separately published model exports using docs/continuation.md. "
        "The verify command recomputes evidence checks without inference; report-all regenerates both releases in a separate output tree. "
        "Both require explicit input paths. Existing training allowances have expired; these corrections execute no training or new model evaluation. "
        "Atomic checkpoints contain weights, all RNG streams, archive, cursor, config and deadline. "
        f"Recorded technical failures: {len(summary['failures'])}. Model-execution elapsed seconds: {summary['elapsed_seconds']:.3f}. "
        "Model-execution timing is separate from later auditing and publication; the registration permits publication transfers to finish later. "
        "Exact exceptions and incomplete conditions are retained in the generated Markdown report and JSON artifacts.",
    )
    environment = experiment.get("environment", {})
    calibration = experiment.get("calibration", {})
    revisions_text = (
        ". Pre-restart continuation revision (main gens 20–100, control gens 20–31): "
        + html.escape(experiment.get("training_code_revision", "not recorded"))
        + ". Recovery execution revision (control gens 32–100 and final evaluation): "
        + html.escape(experiment.get("code_revision", "not recorded"))
        if summary.get("recovery")
        else ". Initial execution revision: "
        + html.escape(experiment.get("code_revision", "not recorded"))
        + ". Training implementation revision: "
        + html.escape(experiment.get("training_code_revision", experiment.get("code_revision", "not recorded")))
    )
    paragraph(
        "Execution provenance: "
        + html.escape(str(environment.get("gpu", "not executed")))
        + "; Python "
        + html.escape(str(environment.get("python", "not recorded")))
        + revisions_text
        + ". "
        + f"Frozen generations per arm: {calibration.get('generations', 'not calibrated')}; "
        + f"inference batch: {calibration.get('batch_size', 'not calibrated')}. "
        + (
            "The continuation timing rule uses the maximum parent generation duration plus measured checkpoint cost; "
            "it freezes the common target before continuation model execution."
            if summary.get("continuation") else
            "The timing rule uses the slowest calibration candidate, a complete update and checkpoint, and amortized "
            "validation cost. The budget reserves a fraction of each training phase and freezes the common count before training."
        )
    )
    paragraph(
        "Embedding revision: "
        + config["embedding_revision"]
        + ". ExTra upstream revision: "
        + config["extra_revision"]
        + ". Complete dependency versions, dataset hashes, absolute deadline, per-phase timings, token-work accounting, "
        + "raw outputs and completion flags are machine-readable in the published experiment artifacts. "
        + "Full-weight noise is regenerated by a hash of perturbation seed and tensor name using an explicit PyTorch generator. "
        + "Bit-level replay is scoped to the recorded hardware and software environment."
    )
    recovery = summary["recovery_audit"]
    if recovery:
        paragraph(
            f"The observed storage-failure recovery regenerated a batch of {recovery['replayed_batch_rows']} sampled responses. "
            "The historical audit reports that decoded text, token IDs, identities and verifier fields matched the preserved failed-write snapshot; "
            "only elapsed batch time was excluded. The source hash and machine-readable check are published with the artifacts. "
            "This is evidence for this evaluation replay, not arbitrary training restarts or environments."
        )
    receipt_name = "publication-continuation-seed0-gen100.json" if summary.get("continuation") else "publication.json"
    receipt = read_json(Path("reports") / receipt_name, {})
    artifacts_base = receipt.get("artifacts", "")
    artifacts_rev = receipt.get("revisions", {}).get("artifacts", "")
    evidence_url = f"{artifacts_base}/tree/{artifacts_rev}" if (artifacts_base and artifacts_rev) else REPOSITORY
    paragraph("Empirical tables, figures, fixed-order examples and resource counts derive from the immutable raw evidence "
              "release [17] through reporting.py in [18]. Dated audits [11, 15, 16] record independent reanalyses and limits.")
    references = [
        ("1. Hu et al. (2026), ExTra (arXiv:2606.24994)", "https://arxiv.org/abs/2606.24994"),
        ("2. Qiu et al. (2025/2026), ES at Scale (arXiv:2509.24372)", "https://arxiv.org/abs/2509.24372"),
        ("3. Hayes et al. (2026), Beyond the Best Guess (arXiv:2608.12679)", "https://arxiv.org/abs/2608.12679"),
        ("4. Conti et al. (2017), Novelty-seeking ES (arXiv:1712.06560)", "https://arxiv.org/abs/1712.06560"),
        ("5. Zhou et al. (2025), EVOL-RL (arXiv:2509.15194)", "https://arxiv.org/abs/2509.15194"),
        ("6. Li et al. (2025), DARLING (arXiv:2509.02534)", "https://arxiv.org/abs/2509.02534"),
        ("7. Dai et al. (2026), AC/DC (arXiv:2604.14969)", "https://arxiv.org/abs/2604.14969"),
        ("8. Chen et al. (2021), pass@k (arXiv:2107.03374)", "https://arxiv.org/abs/2107.03374"),
        ("9. Pinned MiniLM 256-token limit (sentence_bert_config.json)", f"https://huggingface.co/{config['embedding_id']}/blob/{config['embedding_revision']}/sentence_bert_config.json"),
        ("10. Python 3.12 expression syntax reference", "https://docs.python.org/3.12/reference/expressions.html"),
        ("11. Scientific audit & evidence limits (2026-11-26)", REVIEW_URL if summary.get("scientific_audit") else
         f"{REPOSITORY}/blob/main/reports/independent-corrections-2026-11-12.md"),
        ("12. Pinned Qwen generation_config.json defaults", QWEN),
        ("13. Fay & Lumbard (2021), Exact McNemar CI (PMC9447366)", "https://pmc.ncbi.nlm.nih.gov/articles/PMC9447366/"),
        ("14. Vershynin, HDP 1st ed., Thm. 3.1.1 & Remark 3.2.5",
         "https://www.math.uci.edu/~rvershyn/papers/HDP-book/HDP-1.pdf"),
        ("15. Independent NeurIPS-style review (2026-12-05)", NEURIPS_REVIEW_URL),
        ("16. Independent CPU fact-check & audit (2026-12-06)", INDEPENDENT_AUDIT_URL),
        ("17. Immutable raw responses, configs and logs (HF Hub)", evidence_url),
        ("18. Research protocol, source and manifests (GitHub)", REPOSITORY),
    ]
    paragraph("References", "Heading2")
    links = [Paragraph(f'<link href="{url}" color="#185b96">{html.escape(label)}</link>', styles["Reference"])
             for label, url in references]
    midpoint = (len(links) + 1) // 2
    bibliography = Table([[links[i], links[i + midpoint] if i + midpoint < len(links) else ""]
                          for i in range(midpoint)], colWidths=[250, 250])
    bibliography.setStyle(TableStyle([("VALIGN", (0, 0), (-1, -1), "TOP"),
                                      ("LEFTPADDING", (0, 0), (-1, -1), 0),
                                      ("TOPPADDING", (0, 0), (-1, -1), 1),
                                      ("BOTTOMPADDING", (0, 0), (-1, -1), 1)]))
    story.append(bibliography)
    paragraph(
        "<b>AI statement.</b> Codex wrote the initial codebase and paper; Claude Code wrote the 2026-12-05 audit revisions "
        "(dose, divergence, answer-form and replay analyses and the corresponding text); Antigravity performed the 2026-12-06 "
        "independent CPU-only fact-check and fixes. Human cleanup and rewriting are in progress. "
        "A human provided the exact specification that was executed.",
    )

    def footer(canvas, doc):
        canvas.setFont("Helvetica", 8)
        canvas.setFillColor(colors.grey)
        canvas.drawString(45, 25, 'Libor "Burny" Burian | Novelty ES study')
        canvas.drawRightString(565, 25, str(doc.page))

    SimpleDocTemplate(
        str(path),
        rightMargin=42,
        leftMargin=42,
        topMargin=38,
        bottomMargin=40,
        title=title,
        author='Libor "Burny" Burian',
        invariant=1,  # Fixed IDs/timestamps in the PDF bytes: https://docs.reportlab.com/reportlab/userguide/ch2_graphics/
    ).build(story, onFirstPage=footer, onLaterPages=footer)


def report(directory: Path, output_root: Path = Path("."), *, staged: bool = False, audit: dict | None = None) -> dict:
    """Regenerate a release; staged mode never writes into the evidence directory."""
    if staged:
        separate_output(output_root, [directory])
    summary = summarize(directory, include_historical_assertions=audit is None)
    if audit:
        summary["scientific_audit"] = audit
    experiment = read_json(directory / "experiment.json", {})
    continued = bool(summary.get("continuation"))
    slug = experiment["config"]["experiment"] if continued else "pilot"
    release = output_root / "releases" / slug if staged else directory
    atomic_json(release / "summary.json", summary)
    registration = "preregistration-recovery.md" if summary.get("recovery") else "preregistration-continuation.md" if continued else "preregistration.md"
    config_file = "continuation-recovery.json" if summary.get("recovery") else "continuation.json" if continued else "pilot.json"
    table = result_table(summary)
    reports, figures = output_root / "reports", output_root / "reports/figures"
    if continued:
        figures /= slug
    reports.mkdir(parents=True, exist_ok=True)
    if summary.get("recovery"):
        cont_receipt = read_json(Path("reports/publication-continuation-seed0-gen100.json"), {})
        restart_url = (
            f"{cont_receipt['artifacts']}/tree/{cont_receipt['revisions']['artifacts']}/restart-parent"
            if cont_receipt.get("artifacts") and cont_receipt.get("revisions", {}).get("artifacts")
            else f"{REPOSITORY}/blob/main/configs/continuation-recovery.json"
        )
        (reports / "experiment-continuation-interrupted.md").write_text(
            f'# Interrupted continuation: incomplete\n\nLibor "Burny" Burian · {AFFILIATION} · {report_date().date().isoformat()}\n\n'
            + recovery_description(experiment)
            + "\n\nNo paired generation-100 endpoint was available under the expired allowance. "
            "The recovery registration was published before any fresh held-out evaluation. "
            f"The source files and original deadlines remain immutable in [`restart-parent/`]({restart_url}).\n\n"
            "[Original continuation registration](preregistration-continuation.md). "
            "[Recovery registration](preregistration-recovery.md). "
            "[Pinned source evidence](../configs/continuation-recovery.json). "
            "[Recovered continuation report](experiment-continuation-seed0-gen100.md).\n",
            encoding="utf-8", newline="\n",
        )
    plot_results(directory, summary, figures)
    split = summary.get("primary_split", "test")
    primary = summary["primary"]
    comparison = (
        f"Paired difference: {primary['difference'] * 100:.3f} percentage points; 95% interval "
        f"[{primary['low'] * 100:.3f}, {primary['high'] * 100:.3f}]; {primary['n']} paired {split} problems."
        if primary
        else "The registered paired endpoint is incomplete or not yet available."
    )
    receipt_file = "publication-continuation-seed0-gen100.json" if continued else "publication.json"
    pub_audit_file = "publication-audit-continuation-seed0-gen100.json" if continued else "publication-audit.json"
    notes_link = (
        "[continuation interpretation](analysis-notes-continuation.md) and [pilot analysis notes](analysis-notes.md)"
        if continued
        else "[analysis notes](analysis-notes.md)"
    )
    extra_reg_links = (
        "Also see the [initial continuation registration](preregistration-continuation.md), "
        "[initial continuation config](../configs/continuation.json), "
        "[fresh data hashes](../data/continuation/manifest.json), and "
        "[interrupted attempt record](experiment-continuation-interrupted.md). "
        if continued
        else ""
    )
    revision_record = (
        {
            "pre_restart_continuation_code_revision": experiment.get("training_code_revision"),
            "recovery_code_revision": experiment.get("code_revision"),
            "recovery_summary": {
                k: v for k, v in (summary.get("recovery") or {}).items()
                if k in ("source_status", "source_generations", "pending_generation", "saved_candidates",
                         "source_deadline", "new_started_at", "new_deadline", "last_recorded_event", "reason")
            },
        }
        if summary.get("recovery")
        else {
            "initial_code_revision": experiment.get("code_revision"),
            "training_code_revision": experiment.get("training_code_revision", experiment.get("code_revision")),
        }
    )
    cfg = experiment.get("config", {})
    main_obs = summary["methods"].get("main", {}).get("training_observations", {})
    main_strength = main_obs.get("treatment_strength") or {}
    main_diag = main_obs.get("weight_diagnostic") or {}
    mean_share_str = f"{100 * main_strength['mean_share']:.2f}%" if main_strength.get("mean_share") is not None else "n/a"
    tiny_n = main_diag.get("candidates_tiny_positive_novelty", 0)
    pos_n = main_diag.get("candidates_positive_novelty", 0)
    hp_text = (
        f"Hyperparameters (`N={cfg.get('population')}`, `σ={cfg.get('sigma')}`, `α={cfg.get('alpha')}`, "
        f"`γ={cfg.get('novelty_weight')}`, `memory={cfg.get('memory_size')}`) follow "
        "[ES at Scale Appendix A.1](https://arxiv.org/html/2509.24372v3) and "
        "[ExTra Table 7](https://arxiv.org/html/2606.24994v1) as preregistered defaults, not claimed optima."
    )
    if continued:
        rec = summary.get("recovery") or {}
        src_gens = rec.get("source_generations") or {}
        orig_acc = _percent(summary["methods"].get("original", {}).get(split, {}).get("accuracy"))
        m_acc = _percent(summary["methods"].get("main", {}).get(split, {}).get("accuracy"))
        c_acc = _percent(summary["methods"].get("reward_only", {}).get(split, {}).get("accuracy"))
        target_g = (summary.get("continuation") or {}).get("target_generation", "target")
        parent_g = (summary.get("continuation") or {}).get("parent_generation", "parent")
        outage_note = (
            f"an OS interruption stopped the initial continuation during control generation {src_gens.get('reward_only')} "
            f"({rec.get('saved_candidates')} candidates saved) and that allowance expired ([interrupted record](experiment-continuation-interrupted.md)). "
            f"Recovery resumed control training under a separately registered {cfg.get('total_seconds', 0) / 3600:g}-hour allowance "
            "while reusing the completed main checkpoint unchanged. "
            if rec
            else ""
        )
        study_learnings = (
            f"Study-specific learnings and deviations: {outage_note}"
            f"Extending training to {target_g} generations moved {split} accuracy from {orig_acc} to {m_acc} (main) and {c_acc} (control), "
            f"while both arms converged on subtraction-only templates rewarded by the 0.1 legality credit and declined on non-subtraction-solvable "
            f"problems relative to generation {parent_g}. "
            f"Averaging the novelty bonus across {cfg.get('probe_count')} fixed probes kept the applied novelty norm to {mean_share_str} "
            f"of each main update on average ({tiny_n} of {pos_n} positive-novelty candidates had < 1e-5 float32 cosine rounding residue). "
            f"{hp_text} Further runs require a new preregistration with larger novelty dose, independent seeds, and a placebo control."
        )
    else:
        cal_phase = experiment.get("phases", {}).get("calibration", {})
        cal_over = max(0.0, cal_phase.get("finished_at", 0.0) - cal_phase.get("deadline", 0.0)) if cal_phase else 0.0
        pub_audit = read_json(Path("reports") / pub_audit_file, {})
        pub_over = pub_audit.get("final_phase_overrun_seconds")
        overrun_note = (
            f"Calibration finished {cal_over:.3f} s past its phase boundary"
            + (
                f", and final Hub checkpoint uploads overran the final-phase allocation by {pub_over:.1f} s "
                f"([publication audit]({pub_audit_file})) while staying inside the absolute deadline. "
                if pub_over and pub_over > 0
                else ". "
            )
            if cal_over > 0 or (pub_over and pub_over > 0)
            else ""
        )
        failure_note = (
            "a transient Windows `WinError 5` access lock during original-model sampled evaluation prompted a bounded "
            "atomic-replacement retry repair (`runtime.py`), while preserving the failed snapshot for replay verification "
            "([analysis notes](analysis-notes.md)). "
            if summary.get("failures")
            else ""
        )
        study_learnings = (
            f"Study-specific learnings and deviations: {failure_note}{overrun_note}"
            f"Averaging novelty across {cfg.get('probe_count')} fixed probes kept the applied novelty norm to {mean_share_str} "
            f"of each main update on average ({tiny_n} of {pos_n} positive-novelty candidates had < 1e-5 float32 cosine rounding residue). "
            f"{hp_text} Further training requires reviewing this pilot and preregistering follow-up studies."
        )
    text = (
        f'# {slug} experiment\n\nLibor "Burny" Burian · {AFFILIATION} · {report_date().date().isoformat()}\n\n'
        + (continuation_description(experiment) + "\n\n" + markdown_table(continuation_table(summary)) + "\n\n" if continued else "")
        + (restart_replay_description(summary) + "\n\n" if summary.get("restart_replay_audit") else "")
        + correction_note(slug, audit) + "\n\n" + measurement_scope(summary) + "\n\n"
        + f"{summary['finding']}\n\n{comparison}\n\n{summary['interval_scope']}\n\n"
        f"{outcome_description(summary)}\n\n"
        f"{summary['interval_caveat']}\n\n"
        f"{markdown_table(table)}\n\n{coverage_description(summary)}\n\n"
        f"{markdown_table(comparison_table(summary))}\n\n"
        "All comparisons other than the final main-minus-control primary endpoint are descriptive secondary estimates with unadjusted intervals. "
        "Paired intervals use percentile problem bootstrapping ([bootstrap](https://en.wikipedia.org/wiki/Bootstrapping_%28statistics%29)); "
        "post-hoc paired sensitivity uses an exact two-sided McNemar test ([McNemar, 1947](https://doi.org/10.1007/BF02295996); "
        "[Fay & Lumbard, 2021](https://pmc.ncbi.nlm.nih.gov/articles/PMC9447366/)). Plain-language and technical definitions appear in the "
        "[README glossary](../README.md#glossary).\n\n"
        f"![Accuracy]({figures.relative_to(reports).as_posix()}/accuracy.png)\n\n"
        f"![Training]({figures.relative_to(reports).as_posix()}/training.png)\n\n"
        f"## Probe performance, validity and resources\n\n{markdown_table(diagnostic_table(summary))}\n\n"
        "Train tokens count only candidates in committed generations; evaluation tokens count persisted evaluation responses. "
        "Calibration, validation, interrupted batches and replay costs are excluded from those columns. "
        "Training hours include phase overhead and checkpointing. "
        + ("Training tokens in this diagnostic table are cumulative, whereas training hours and the earlier added-token column cover this continuation only. "
           "The original model's older evaluation outcomes and token counts are reused from the pinned parent release. " if continued else "")
        + "Probes are training examples, not held-out data.\n\n"
        f"## Novelty intervention diagnostic\n\n{intervention_description(summary)}\n\n"
        f"See {notes_link} for when these descriptive checks were added. "
        "Shared-seed coefficient geometry follows high-dimensional Gaussian near-orthogonality "
        "([Vershynin, *High-Dimensional Probability*, 1st ed., Thm. 3.1.1 & Remark 3.2.5](https://www.math.uci.edu/~rvershyn/papers/HDP-book/HDP-1.pdf)). "
        f"The dose and divergence decomposition was added by the [2026-12-05 review]({NEURIPS_REVIEW_URL}) and audited in the "
        f"[2026-12-06 independent CPU audit](reviews/independent-audit-2026-12-06.md).\n\n"
        + (f"![Dose and divergence]({figures.relative_to(reports).as_posix()}/dynamics.png)\n\n" if summary.get("arm_divergence") else "")
        + (f"## Answer forms (post hoc)\n\n{template_description(summary)}\n\n" if template_description(summary) else "")
        + f"![Pipeline]({figures.relative_to(reports).as_posix()}/architecture.png)\n\n"
        f"## Within-problem expression diversity\n\n{markdown_table(diversity_table(summary))}\n\n"
        "Greedy structure counts equal successful problems, since each problem has one response. "
        "Sampled diversity counts distinct correct canonical ASTs within each problem, then averages over complete sampled groups, including zeros. "
        "This is syntactic diversity; algebraically equivalent expressions may count separately.\n\n"
        f"## Method and scope\n\nSee the [preregistration]({registration}), [configuration](../configs/{config_file}), "
        "[data hashes](../data/manifest.json), [literature audit](../docs/literature.md), [source correspondence](../docs/source-conformance.md), "
        f"[publication receipt]({receipt_file}), and [publication audit]({pub_audit_file}). {extra_reg_links}"
        "This is an adaptation of [ExTra](https://arxiv.org/abs/2606.24994) and "
        "[ES at Scale](https://arxiv.org/abs/2509.24372), not a reproduction; the reward-only control is motivated by "
        "[Beyond the Best Guess](https://arxiv.org/abs/2608.12679) alongside earlier control-domain novelty-seeking ES "
        "([Conti et al., 2017](https://arxiv.org/abs/1712.06560)). The synthetic arithmetic task departs from classical Countdown "
        "([Hutton](https://people.cs.nott.ac.uk/pszgmh/countdown.pdf)). Base models: "
        "[Qwen2.5-0.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct) and "
        "[all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2). "
        "The archive gate uses exact correctness; positive legality reward is insufficient. "
        "Validation does not choose the final checkpoint. "
        "Amendment A replaces combined-reward ranks with population-z-scored task reward plus post-normalization novelty. "
        "It was published after calibration and partial original-model evaluation, before either trained condition. "
        "The run records describe both pilot arms as starting from original pretrained weights with the amended rule from generation one; "
        "generation-zero tensors were not retained. "
        + ((replay_description() + " ([replay record](reviews/optimizer-replay-2026-12-05.json))")
           if replay_description() else "They are unavailable for an independent equality check.") + "\n\n"
        + model_description(summary) + "\n\n"
        "## Recorded measurements\n\nAll values below come from persisted outcomes. Missing conditions remain missing. "
        "Population training accuracy is distinct from unperturbed master validation and held-out evaluation accuracy.\n\n"
        "```json\n"
        + json.dumps(
            {
                "methods": summary["methods"],
                "elapsed_seconds": summary["elapsed_seconds"],
                "calibration": experiment.get("calibration", {}),
                "logged_generation_work": summary["logged_generation_work"],
            },
            indent=2,
        )
        + "\n```\n\n"
        "## Failures, deviations and learnings\n\n```json\n" + json.dumps(
            {
                "failures": summary["failures"],
                "protocol_amendments": summary["protocol_amendments"],
                "execution_repairs": summary["execution_repairs"],
                "recovery_audit": summary["recovery_audit"],
                "historical_audit_fields_note": summary.get("historical_audit_fields"),
                **revision_record,
            }, indent=2,
        ) + "\n```\n\n"
        "ExTra's pinned memory helper does not itself filter embedding insertion by correctness "
        "(see [source correspondence](../docs/source-conformance.md)). "
        "Explicit Boolean masking and separate score/append operations implement the intended experiment. "
        "FP32 master reconstruction avoids repeated BF16 perturbation subtraction. "
        "Tests exercise interrupted candidate replay, archive RNG restoration, deadline preservation and exact arithmetic. "
        + study_learnings + "\n\n"
        "## Limitations\n\nOne seed; synthetic arithmetic; embedding-proxy and probe-overfitting risks; "
        "no general-language benchmark; descriptive secondary analyses. Bootstrap intervals omit seed variability. "
        "CPU tests, reporting, audits and backups overlapped training, so timing is not an isolated systems benchmark.\n"
    )
    (reports / f"experiment-{slug}.md").write_text(text, encoding="utf-8", newline="\n")
    refresh_readme(output_root / "README.md", summary, table)
    # A per-study registry makes aggregation independent of regeneration order.
    atomic_json(reports / "summaries" / f"{slug}.json", summary)
    aggregate = (
        f'# All experiments\n\nLibor "Burny" Burian · {AFFILIATION} · {report_date().date().isoformat()}\n\n'
        "Each study below is regenerated from its own raw records. "
        "Probes are training data; sampled pass@k ([Chen et al., 2021](https://arxiv.org/abs/2107.03374)) always uses the original test subset. "
        "Plain-language and technical definitions are in the [README glossary](../README.md#glossary).\n\n"
        "| Study | Architecture | Training method | Data / primary split | Generations | Main accuracy | Control accuracy | Main − control (95% CI) |\n"
        "| --- | --- | --- | --- | --- | --- | --- | --- |\n"
    )
    saved_paths = sorted((reports / "summaries").glob("*.json"), key=lambda path: (path.stem != "pilot", path.stem))
    for saved in saved_paths:
        item = read_json(saved, {})
        sp = item.get("primary_split", "test")
        gens = (item.get("arm_divergence") or {}).get("generations", "—")
        m_acc = _percent(item.get("methods", {}).get("main", {}).get(sp, {}).get("accuracy"))
        c_acc = _percent(item.get("methods", {}).get("reward_only", {}).get(sp, {}).get("accuracy"))
        pr = item.get("primary")
        diff_str = (
            f"{100 * pr['difference']:+.2f} pp [{100 * pr['low']:+.2f}, {100 * pr['high']:+.2f}]"
            if pr else "incomplete"
        )
        exp_info = item.get("export") or {}
        arch = exp_info.get("architecture") or {}
        arch_desc = (
            f"{item.get('model_id', '—')} ({arch.get('num_hidden_layers')}L, d={arch.get('hidden_size')}, "
            f"{exp_info.get('parameter_elements', 0) / 1e6:.1f}M)"
            if arch.get("num_hidden_layers")
            else str(item.get("model_id", "—"))
        )
        sp_n = item.get("methods", {}).get("main", {}).get(sp, {}).get("n", "—")
        aggregate += (
            f"| [{saved.stem}](experiment-{saved.stem}.md) | {arch_desc} | "
            f"Full-weight ES (γ={item.get('novelty_weight', '—')}, seed {item.get('seed', '—')}) | "
            f"`{sp}` ({sp_n}) | {gens} | {m_acc} | {c_acc} | {diff_str} |\n"
        )
    if (reports / "experiment-continuation-interrupted.md").exists():
        rec_info = summary.get("recovery") or {}
        rec_gens = rec_info.get("source_generations") or {}
        aggregate += (
            f"| [continuation-interrupted](experiment-continuation-interrupted.md) | {summary.get('model_id', '—')} | "
            f"Interrupted before control completion | Expired allowance | main {rec_gens.get('main', '—')}, "
            f"control {rec_gens.get('reward_only', '—')} | — | — | incomplete |\n"
        )
    for saved in saved_paths:
        item = read_json(saved, {})
        aggregate += f"\n## {saved.stem}\n\n{item['finding']}\n\n{markdown_table(result_table(item))}\n\n"
        aggregate += f"{outcome_description(item)}\n\n"
        for extra in (dynamics_description(item), template_description(item)):
            aggregate += f"{extra} [Review]({NEURIPS_REVIEW_URL}).\n\n" if extra else ""
        aggregate += f"[Full report](experiment-{saved.stem}.md).\n"
        if item.get("scientific_audit"):
            aggregate += f"\n{audit_description(item['scientific_audit'])} [Audit]({REVIEW_URL}).\n"
    aggregate += ("\n**In plain terms:** ES evaluates random parameter perturbations and weights their update by measured reward. "
                  "Main adds correct-response novelty; control uses task reward alone. The original pretrained checkpoint is frozen. "
                  "Both trained arms use the same rotating training problems and fixed probes. There are no executed scratch, "
                  "random-search or archive-ablation studies in this release.\n\n"
                  "[Method, glossary and architecture](../README.md). "
                  "[Interrupted continuation record](experiment-continuation-interrupted.md). "
                  "[Scientific evidence and limitations](reviews/scientific-audit-2026-11-26.md). "
                  "[Independent CPU audit (2026-12-06)](reviews/independent-audit-2026-12-06.md).\n")
    (reports / "all-experiments.md").write_text(aggregate, encoding="utf-8", newline="\n")
    site = output_root / "docs/site"
    if continued:
        site /= slug
    site.mkdir(parents=True, exist_ok=True)
    shutil.copyfile("web/index.html", site / "index.html")
    state = dashboard_state(directory)
    state["summary"] = summary  # Never embed an older source summary in a new snapshot.
    state["narrative"] = {"dynamics": dynamics_description(summary), "templates": template_description(summary),
                          "replay": replay_description(), "review": NEURIPS_REVIEW_URL}
    atomic_json(site / "status.json", state)
    (site / ".nojekyll").touch()
    arm_roles = {
        "main": (
            f"This checkpoint is the **novelty-augmented ES (`main`) arm** (seed {experiment['config']['seed']}, "
            f"novelty coefficient γ = {experiment['config']['novelty_weight']}), which adds correctness-gated nearest-neighbor "
            "embedding novelty ([ExTra](https://arxiv.org/abs/2606.24994)) after population z-scoring of task reward "
            "([ES at Scale](https://arxiv.org/abs/2509.24372))."
        ),
        "reward_only": (
            f"This checkpoint is the **matched reward-only ES (`reward_only`) control arm** (seed {experiment['config']['seed']}, "
            "novelty coefficient γ = 0), trained with the identical perturbation seeds, prompt schedule, and settings as `main` "
            "using z-scored task reward alone ([ES at Scale](https://arxiv.org/abs/2509.24372); control motivation: "
            "[Beyond the Best Guess](https://arxiv.org/abs/2608.12679))."
        ),
    }
    for condition in ("main", "reward_only"):
        model_dir = release / condition / "model"
        if (directory / condition / "model").exists():
            model_dir.mkdir(parents=True, exist_ok=True)
            config = experiment["config"]
            (model_dir / "README.md").write_text(
                f"---\nlicense: apache-2.0\nbase_model: {config['model_id']}\nlibrary_name: transformers\n"
                "pipeline_tag: text-generation\ntags:\n- evolution-strategies\n- countdown\n---\n\n"
                f'# Novelty ES {slug}: {condition}\n\nLibor "Burny" Burian · {AFFILIATION} · {report_date().date().isoformat()}\n\n'
                + arm_roles[condition] + "\n\n"
                + (continuation_description(experiment) + "\n\n" if continued else "")
                + summary["finding"]
                + "\n\n" + outcome_description(summary) + "\n\n"
                + "".join(f"{extra}\n\n" for extra in (dynamics_description(summary), template_description(summary)) if extra)
                + markdown_table(table)
                + "\n\n" + measurement_scope(summary, for_card=True) + "\n\n" + correction_note(slug, audit)
                + "\n\nMethod and statistical references: [ExTra](https://arxiv.org/abs/2606.24994), "
                "[ES at Scale](https://arxiv.org/abs/2509.24372), [Beyond the Best Guess](https://arxiv.org/abs/2608.12679), "
                f"[Qwen2.5-0.5B-Instruct](https://huggingface.co/{config['model_id']}), "
                f"[all-MiniLM-L6-v2](https://huggingface.co/{config['embedding_id']}), "
                "[Chen et al. pass@k](https://arxiv.org/abs/2107.03374), "
                "[Fay & Lumbard exact McNemar](https://pmc.ncbi.nlm.nih.gov/articles/PMC9447366/), and "
                "[Vershynin HDP](https://www.math.uci.edu/~rvershyn/papers/HDP-book/HDP-1.pdf).\n\n"
                "Research-only arithmetic adaptation, with no evidence of general language improvements. "
                "Intervals exclude training-seed variability. See the full preregistration, source, provenance and limitations at "
                f"[GitHub repository]({REPOSITORY}).\n\n"
                f"Base revision: `{config['model_revision']}`. Training and evaluation use seed `{config['seed']}` and the recorded configuration.\n",
                encoding="utf-8", newline="\n",
            )
    # The artifact repository is a documented research release, not a flat example dataset.
    # Hub card format: https://huggingface.co/docs/hub/datasets-cards .
    audit_inventory = (
        "fork, restart-preparation and restart-replay audits"
        if continued
        else "initialization and storage-recovery audits"
    )
    (release / "README.md").write_text(
        "---\nlicense: apache-2.0\nlanguage:\n- en\ntags:\n- evolution-strategies\n- reproducibility\n---\n\n"
        f'# Novelty ES {slug} evidence\n\nLibor "Burny" Burian · {AFFILIATION} · {report_date().date().isoformat()}\n\n'
        + summary["finding"] + "\n\n"
        + "".join(f"{extra}\n\n" for extra in (dynamics_description(summary), template_description(summary)) if extra)
        + markdown_table(table)
        + "\n\n" + measurement_scope(summary) + "\n\n" + correction_note(slug, audit)
        + ("\n\n" + continuation_description(experiment) if continued else "")
        + "\n\nThis repository contains raw evaluations, timestamped generation traces, configuration and code provenance, "
        f"{audit_inventory}, and the final resumable FP32 training checkpoints. "
        "Inference-ready BF16 models are separate items in the same Hugging Face collection. "
        "The checkpoints contain master tensors, RNG states, archive, cursor and the original absolute deadline. "
        "They preserve the completed run; loading them does not grant a new training allowance. "
        "Use the project's weights-only checkpoint loader in the recorded environment. "
        "The original SHA-256 manifest covers the predecessor release, including its then-current README and summary. "
        "Documentation corrections are dated separately; use the original pinned revision to verify that original manifest. "
        "The original upload receipt records immutable Hub commit revisions.\n\n"
        "The source, synthetic datasets and their hashes, frozen configuration, dependency lock, detailed report and PDF are at "
        f"[GitHub repository]({REPOSITORY}). "
        f"Follow [restoration and staged reporting]({REPOSITORY}/blob/main/docs/continuation.md), "
        "including the separate model exports, then use `novelty-es report-all` with explicit input and output directories. "
        "The method adapts [ExTra](https://arxiv.org/abs/2606.24994) and "
        "[ES at Scale](https://arxiv.org/abs/2509.24372) (with control motivation from "
        "[Beyond the Best Guess](https://arxiv.org/abs/2608.12679) and pass@k from "
        "[Chen et al., 2021](https://arxiv.org/abs/2107.03374)); it is not a reproduction. "
        "Amendment A preceded all training updates but followed calibration and partial original-model evaluation. "
        "This single-seed arithmetic study provides no evidence about general language quality or seed robustness.\n",
        encoding="utf-8", newline="\n",
    )
    shutil.copyfile("LICENSE", release / "LICENSE")
    write_paper(output_root / f"output/pdf/novelty-es-{slug}.pdf", experiment, summary, figures, table)
    print(json.dumps({"report": str(reports / f"experiment-{slug}.md"), "finding": summary["finding"]}, indent=2))
    return summary
