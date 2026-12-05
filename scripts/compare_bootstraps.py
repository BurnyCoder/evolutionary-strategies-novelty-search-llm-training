"""Compare every paired-bootstrap implementation in the repository on the raw records. CPU only; no model is run.

Usage:
  uv run python scripts/compare_bootstraps.py --pilot-dir <restored pilot> --continuation-dir <restored continuation> \
      --output reports/reviews/bootstrap-agreement-2026-12-06.json

Global context: the registered primary analysis is a paired percentile bootstrap over problems with seed 20261107 and
10,000 replicates (reports/preregistration.md, configs/pilot.json). Five separately written copies exist:
- novelty_es.analysis.paired_bootstrap, which produced the recorded summaries;
- novelty_es.verification.bootstrap, used by `novelty-es verify`;
- novelty_es.scientific_audit.interval, from the 2026-11-26 audit;
- scripts/verify_presentations.py, the release verifier;
- scripts/recompute_headlines.py, the 2026-12-05 script with no project imports.
They draw resampled indices in different batch sizes (256, 256, 100, 256, one block) and call np.quantile or
np.percentile; both use linear interpolation by default (https://numpy.org/doc/stable/reference/generated/numpy.quantile.html),
and Generator.integers yields the same stream whether drawn at once or in batches. Agreement therefore checks
that no copy changes the registered result.
"""

import argparse
import importlib.util
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from novelty_es.analysis import paired_bootstrap
from novelty_es.scientific_audit import interval as audit_interval
from novelty_es.verification import bootstrap as verify_bootstrap

KEYS = ("difference", "low", "high")


def load_script(name: str):
    """Import a sibling script by path so its own bootstrap function is the one compared."""
    spec = importlib.util.spec_from_file_location(name, Path(__file__).with_name(f"{name}.py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def aligned(first: list[dict], second: list[dict]) -> tuple[np.ndarray, np.ndarray]:
    """Correctness of both conditions in sorted problem-ID order; refuses unmatched or repeated IDs."""
    a, b = ({row["problem_id"]: int(row["correct"]) for row in rows} for rows in (first, second))
    if a.keys() != b.keys() or len(a) != len(first) or len(b) != len(second):
        raise ValueError("Unaligned or repeated problem IDs")
    keys = sorted(a)
    return np.array([a[k] for k in keys], dtype=float), np.array([b[k] for k in keys], dtype=float)


def compare(first: list[dict], second: list[dict], recorded: dict, replicates: int) -> dict:
    """Run all five implementations on one paired comparison and measure their largest gap to each other and to the record."""
    release, independent = load_script("verify_presentations"), load_script("recompute_headlines")
    x, y = aligned(first, second)
    results = {
        "novelty_es.analysis.paired_bootstrap": paired_bootstrap(x, y, replicates),
        "novelty_es.verification.bootstrap": verify_bootstrap(first, second, replicates),
        "novelty_es.scientific_audit.interval": audit_interval(x - y, replicates),
        "scripts/verify_presentations.py interval": release.interval(x - y, replicates),
        "scripts/recompute_headlines.py bootstrap": independent.bootstrap(x - y, replicates),
    }
    values = [[r[k] for k in KEYS] for r in [*results.values(), recorded]]
    gap = float(np.max(np.ptp(np.array(values), axis=0)))  # Largest spread of any estimate across copies and record.
    return {"implementations": {name: {k: r[k] for k in KEYS} for name, r in results.items()},
            "recorded": {k: recorded[k] for k in KEYS}, "n": len(x), "identical": gap == 0, "max_abs_difference": gap}


def comparisons(directory: Path, summary: dict) -> dict:
    """The registered primary contrast and the recorded secondary contrasts, all on the primary split."""
    split = summary.get("primary_split", "test")
    sets = {}
    for condition in ("original", "main", "reward_only", "parent_main", "parent_reward_only"):  # Parents exist only in the continuation.
        if (path := directory / condition / "evaluation.json").is_file():
            sets[condition] = json.loads(path.read_text(encoding="utf-8"))["sets"].get(split)
    plan = {"main - reward_only (primary)": ("main", "reward_only", summary["primary"])}
    plan |= {f"{arm} - original": (arm, "original", summary["baseline_comparisons"][arm]) for arm in ("main", "reward_only")}
    changes = summary.get("longitudinal", {}).get("changes", {})
    plan |= {f"{arm} - parent_{arm}": (arm, f"parent_{arm}", changes[arm]) for arm in changes if sets.get(f"parent_{arm}")}
    return {label: (sets[a], sets[b], recorded) for label, (a, b, recorded) in plan.items()}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    for name in ("--pilot-dir", "--continuation-dir", "--output"):
        parser.add_argument(name, type=Path, required=True)
    args = parser.parse_args()
    result = {"checked_at": datetime.now(timezone.utc).isoformat(), "studies": {}}
    for study, directory in (("pilot", args.pilot_dir), ("continuation", args.continuation_dir)):
        summary = json.loads((directory / "summary.json").read_text(encoding="utf-8"))
        replicates = json.loads((directory / "experiment.json").read_text(encoding="utf-8"))["config"]["bootstrap_replicates"]
        result["studies"][study] = {label: compare(first, second, recorded, replicates)
                                    for label, (first, second, recorded) in comparisons(directory, summary).items()}
    checks = [c for study in result["studies"].values() for c in study.values()]
    result |= {"comparisons": len(checks), "all_identical": all(c["identical"] for c in checks),
               "max_abs_difference": max(c["max_abs_difference"] for c in checks)}
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps({k: result[k] for k in ("comparisons", "all_identical", "max_abs_difference")}))


if __name__ == "__main__":
    main()
