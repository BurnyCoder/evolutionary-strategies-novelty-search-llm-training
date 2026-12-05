"""Independent recomputation of the headline results from raw records. Imports nothing from novelty_es.

Usage:
  uv run python scripts/recompute_headlines.py --pilot-dir <restored pilot> --continuation-dir <restored continuation> \
      --data-dir data --fresh-dir data/continuation --output reports/reviews/independent-checks-2026-12-05.json

Global context: the release numbers come from novelty_es.reporting. This script re-derives them from the
raw evaluation.json, metrics.json, events.jsonl and dataset files with separately written code, so a shared
bug would have to be written twice. Sources:
- Grader: the historical rule (at most one complete <answer>...</answer> pair, else the bare text; each number
  exactly once; + - * / and parentheses), exact rationals over Python's AST, never eval:
  https://docs.python.org/3.12/library/ast.html , https://docs.python.org/3.12/library/fractions.html .
- pass@k: Chen et al. (2021), unbiased estimator in its numerically stable product form, https://arxiv.org/abs/2107.03374 .
- Exact McNemar: two-sided binomial test of discordant pairs, scipy.stats.binomtest,
  https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.binomtest.html .
- Paired percentile bootstrap over problems with the registered seed (reports/preregistration.md).
- ES coefficients: population z-scores with ddof=0 and +1e-8 (ES at Scale, Algorithm 2, https://arxiv.org/abs/2509.24372),
  plus raw novelty after normalization (ExTra, Eq. 2, https://arxiv.org/html/2606.24994v1).
- Instead of post-hoc power, report the effect range compatible with each interval
  (Hoenig & Heisey 2001, https://doi.org/10.1198/000313001300339897).
"""

import argparse
import ast
import hashlib
import json
import re
from collections import Counter, defaultdict
from datetime import datetime, timezone
from fractions import Fraction
from itertools import combinations
from pathlib import Path

import numpy as np
from scipy.stats import binomtest

ARMS = ("main", "reward_only")
TAG = re.compile(r"<answer>(.*?)</answer>", re.DOTALL)
ALLOWED = re.compile(r"[0-9+*/()\s-]{1,512}")
OPERATORS = {ast.Add: lambda a, b: a + b, ast.Sub: lambda a, b: a - b, ast.Mult: lambda a, b: a * b, ast.Div: lambda a, b: a / b}


def grade(text: str, numbers: list[int], target: int) -> tuple[float, bool, bool]:
    """Historical reward: 1 for an exact solution, 0.1 for a legal miss, else 0."""
    blocks = TAG.findall(text)
    if len(text) > 8192 or len(blocks) > 1:
        return 0.0, False, False
    expression = (blocks[0] if blocks else text).strip()
    if not ALLOWED.fullmatch(expression):
        return 0.0, False, False
    leaves = []

    def value(node):
        if isinstance(node, ast.Constant) and type(node.value) is int:
            leaves.append(node.value)
            return Fraction(node.value)
        if isinstance(node, ast.BinOp) and type(node.op) in OPERATORS:
            return OPERATORS[type(node.op)](value(node.left), value(node.right))
        raise ValueError("outside the allowed grammar")

    try:
        tree = ast.parse(expression, mode="eval")
        if sum(1 for _ in ast.walk(tree)) > 64:
            return 0.0, False, False
        result = value(tree.body)
    except (SyntaxError, ValueError, ZeroDivisionError, RecursionError):
        return 0.0, False, False
    if sorted(leaves) != sorted(numbers):
        return 0.0, False, False
    return (1.0, True, True) if result == target else (0.1, False, True)


def strict_tags(text: str) -> bool:
    """The stricter written reading: zero tags, or exactly one opening tag before one closing tag."""
    opens, closes = text.count("<answer>"), text.count("</answer>")
    return (opens, closes) == (0, 0) or ((opens, closes) == (1, 1) and text.index("<answer>") < text.index("</answer>"))


def read_split(directory: Path, split: str, manifest: dict) -> list[dict]:
    payload = (directory / f"{split}.jsonl").read_bytes()
    if hashlib.sha256(payload).hexdigest() != manifest["splits"][split]["sha256"]:
        raise ValueError(f"Hash mismatch: {split}")
    return [json.loads(line) for line in payload.splitlines()]


def bootstrap(differences: np.ndarray, replicates: int = 10000, seed: int = 20261107) -> dict:
    """Percentile interval from one block of resampled problem indices."""
    rng = np.random.default_rng(seed)
    means = differences[rng.integers(len(differences), size=(replicates, len(differences)))].mean(axis=1)
    low, high = np.percentile(means, [2.5, 97.5])
    return {"difference": float(differences.mean()), "low": float(low), "high": float(high), "n": len(differences)}


def pass_at_k(n: int, c: int, k: int) -> float:
    """Chen et al.'s stable form: 1 - prod_{i=n-c+1}^{n} (1 - k/i)."""
    return 1.0 if n - c < k else float(1.0 - np.prod(1.0 - k / np.arange(n - c + 1, n + 1)))


def regrade(rows: list[dict]) -> dict:
    """Regrade every saved response and count disagreements with the stored flags."""
    mismatches = strict_changes = 0
    for row in rows:
        reward, correct, valid = grade(row["response"], row["numbers"], row["target"])
        mismatches += (reward, correct, valid) != (row["reward"], row["correct"], row["valid"])
        strict_changes += correct and not strict_tags(row["response"])
        row["_correct"] = correct
    return {"responses": len(rows), "mismatches": mismatches, "correct_changed_by_strict_tags": strict_changes}


def paired(main_rows: list[dict], control_rows: list[dict]) -> dict:
    main = {row["problem_id"]: row["_correct"] for row in main_rows}
    control = {row["problem_id"]: row["_correct"] for row in control_rows}
    if main.keys() != control.keys() or len(main) != len(main_rows):
        raise ValueError("Unaligned or duplicated problems")
    keys = sorted(main)
    differences = np.array([int(main[k]) - int(control[k]) for k in keys], dtype=float)
    main_only, control_only = int((differences == 1).sum()), int((differences == -1).sum())
    discordant = main_only + control_only
    return {
        "main_correct": sum(main.values()), "control_correct": sum(control.values()),
        "both_correct": sum(main[k] and control[k] for k in keys), "main_only": main_only, "control_only": control_only,
        "both_wrong": sum(not (main[k] or control[k]) for k in keys),
        "bootstrap": bootstrap(differences),
        "exact_mcnemar_p": binomtest(main_only, discordant, 0.5).pvalue if discordant else 1.0,
        "control_accuracy": sum(control.values()) / len(keys),
    }


def sampled_pass(rows: list[dict], samples: int) -> dict:
    groups = defaultdict(dict)
    for row in rows:
        groups[row["problem_id"]][row["sample"]] = row["_correct"]
    if any(set(group) != set(range(samples)) for group in groups.values()):
        raise ValueError("Incomplete sampled problem")
    counts = [sum(group.values()) for group in groups.values()]
    return {f"pass{k}": float(np.mean([pass_at_k(samples, c, k) for c in counts])) for k in (1, 8)} | {"problems": len(groups)}


def z_scores(quality: np.ndarray) -> np.ndarray:
    """ddof=0 population z-scores in float64, stored as float32; a flat population gives zeros."""
    if np.all(quality == quality[0]):
        return np.zeros(len(quality), dtype=np.float32)
    return ((quality - quality.mean()) / (quality.std() + 1e-8)).astype(np.float32)


# Phases whose prompts reach a perturbed candidate (training.py calibrate() and the training loop).
# "calibration_validation" only times generation from the unperturbed master after the synthetic
# calibration update is saved, so it is counted separately as evaluation, not exposure.
TRAINING_PHASES = {"train", "calibration_warmup", "calibration"}


def training_records(events: Path, train: dict, held_out: dict) -> tuple[dict, dict]:
    """Collect committed training rewards and count any held-out prompt in a training phase."""
    rewards, exposure = {}, Counter()
    with events.open(encoding="utf-8") as handle:
        for line in handle:
            if '"phase": "train"' not in line and '"phase": "calibration' not in line:
                continue
            event = json.loads(line)
            if event.get("event") == "prompt":
                problem = event["problem_id"]
                if event.get("phase") not in TRAINING_PHASES:
                    exposure[f"evaluation_prompts_{event.get('phase')}"] += 1
                    continue
                # The multiset comes from the prompt text itself, so it does not depend on the problem ID.
                listed = re.search(r"\[([0-9, ]+)\]", event.get("prompt", ""))
                numbers = tuple(sorted(int(n) for n in listed[1].split(","))) if listed else ()
                exposure["prompts"] += 1
                exposure["held_out_ids"] += problem in held_out
                exposure["held_out_multisets"] += numbers in held_out.get("_multisets", set())
                exposure["unknown_or_mismatched"] += problem not in train or not listed
            elif event.get("event") == "response" and event.get("phase") == "train":
                key = (event["condition"], event["generation"], event["candidate"], event["offset"], event["problem_id"])
                row = train[event["problem_id"]]
                if (event["numbers"], event["target"]) != (row["numbers"], row["target"]):
                    exposure["unknown_or_mismatched"] += 1
                rewards[key] = (event["reward"], grade(event["response"], row["numbers"], row["target"])[0])
    return rewards, dict(exposure)


def coefficient_check(rewards: dict, metrics: dict, generations: range, gamma: float, population: int) -> dict:
    """Rebuild quality -> Z -> W for each arm and generation and compare with the recorded vectors."""
    grouped = defaultdict(list)
    for (condition, generation, candidate, _, _), (stored, regraded) in rewards.items():
        grouped[(condition, generation, candidate)].append((stored, regraded))
    result = {}
    for arm in ARMS:
        quality_error = weight_error = 0.0
        regrade_mismatches = rows = 0
        for generation in generations:
            record = metrics[arm][generation]
            candidates = [grouped[(arm, generation, c)] for c in range(population)]
            if any(len(c) != len(candidates[0]) for c in candidates):
                raise ValueError(f"Unequal candidate rows: {arm} {generation}")
            rows += sum(len(c) for c in candidates)
            regrade_mismatches += sum(stored != regraded for c in candidates for stored, regraded in c)
            quality = np.array([sum(stored for stored, _ in c) / len(c) for c in candidates])
            quality_error = max(quality_error, float(np.abs(quality - record["candidate_quality"]).max()))
            novelty = np.asarray(record["candidate_novelty"], dtype=np.float32)
            weights = z_scores(np.asarray(record["candidate_quality"], dtype=np.float64))
            if arm == "main":
                weights = weights + np.float32(gamma) * novelty
            weight_error = max(weight_error, float(np.abs(weights.astype(np.float64) - record["candidate_weights"]).max()))
        result[arm] = {"generations": len(generations), "responses": rows, "regrade_mismatches": regrade_mismatches,
                       "max_quality_error": quality_error, "max_weight_error": weight_error}
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    for name in ("--pilot-dir", "--continuation-dir", "--data-dir", "--fresh-dir", "--output"):
        parser.add_argument(name, type=Path, required=True)
    args = parser.parse_args()
    manifest = json.loads((args.data_dir / "manifest.json").read_text(encoding="utf-8"))
    fresh_manifest = json.loads((args.fresh_dir / "manifest.json").read_text(encoding="utf-8"))
    splits = {split: read_split(args.data_dir, split, manifest) for split in manifest["splits"]}
    splits["fresh"] = read_split(args.fresh_dir, "fresh", fresh_manifest)
    multisets = {split: [tuple(sorted(row["numbers"])) for row in rows] for split, rows in splits.items()}
    disjoint = {
        "duplicates_within_split": {split: len(keys) - len(set(keys)) for split, keys in multisets.items()},
        "shared_between_splits": {f"{a}/{b}": len(set(multisets[a]) & set(multisets[b])) for a, b in combinations(multisets, 2)},
    }
    train = {row["id"]: row for row in splits["train"]}
    held_out = {row["id"]: True for split in ("validation", "test", "hard", "fresh") for row in splits[split]}
    held_out["_multisets"] = {key for split in ("validation", "test", "hard", "fresh") for key in multisets[split]}
    result = {"checked_at": datetime.now(timezone.utc).isoformat(), "imports_novelty_es": False, "data": disjoint, "studies": {}}
    for study, directory, primary in (("pilot", args.pilot_dir, "test"), ("continuation", args.continuation_dir, "fresh")):
        config = json.loads((directory / "experiment.json").read_text(encoding="utf-8"))["config"]
        summary = json.loads((directory / "summary.json").read_text(encoding="utf-8"))
        evaluations = {arm: json.loads((directory / arm / "evaluation.json").read_text(encoding="utf-8"))["sets"]
                       for arm in ("original", *ARMS)}
        grading = {f"{arm}/{split}": regrade(rows) for arm, sets in evaluations.items() for split, rows in sets.items()}
        comparison = paired(evaluations["main"][primary], evaluations["reward_only"][primary])
        recorded = summary["primary"]
        sampled = {arm: sampled_pass(sets["sampled"], config["samples_per_problem"]) for arm, sets in evaluations.items()}
        metrics = {arm: json.loads((directory / arm / "metrics.json").read_text(encoding="utf-8")) for arm in ARMS}
        rewards, exposure = training_records(directory / "events.jsonl", train, held_out)
        generations = sorted({key[1] for key in rewards})
        bootstrap_result = comparison["bootstrap"]
        result["studies"][study] = {
            "primary_split": primary,
            "grading": grading,
            "paired": comparison,
            "matches_recorded_interval": all(abs(bootstrap_result[k] - recorded[k]) < 1e-12 for k in ("difference", "low", "high")),
            "matches_recorded_discordance": summary.get("discordance") in (None, {k: comparison[k] for k in ("both_correct", "main_only", "control_only", "both_wrong")}),
            "compatible_effects": {
                "percentage_points": [100 * bootstrap_result["low"], 100 * bootstrap_result["high"]],
                "relative_to_control": [bootstrap_result["low"] / comparison["control_accuracy"], bootstrap_result["high"] / comparison["control_accuracy"]],
            },
            "sampled": sampled,
            "matches_recorded_pass_at_k": all(
                abs(sampled[arm][k] - summary["methods"][arm]["sampled"][k]) < 1e-12 for arm in sampled for k in ("pass1", "pass8")),
            "training_exposure": exposure,
            "coefficients": coefficient_check(rewards, metrics, range(generations[0], generations[-1] + 1),
                                              config["novelty_weight"], config["population"]),
        }
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
