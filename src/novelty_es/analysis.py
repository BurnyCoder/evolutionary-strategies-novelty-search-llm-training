"""Registered estimators, independent of model inference and report formatting.

pass@k: Chen et al. https://arxiv.org/abs/2107.03374 .
Resampling uses NumPy's explicit Generator API, https://numpy.org/doc/stable/reference/random/generator.html .
Intervals are conditional on the realized training seed, not seed-robust inference.
"""

import math
import re

import numpy as np
import torch

from .optimizer import candidate_weights, z_scores


def pass_at_k(n: int, correct: int, k: int) -> float:
    """Probability that a uniformly drawn k-subset contains a correct sampled answer."""
    if not 0 <= correct <= n or not 1 <= k <= n:
        raise ValueError("Require 0 <= correct <= n and 1 <= k <= n")
    return 1.0 - math.comb(n - correct, k) / math.comb(n, k)


def paired_bootstrap(main, control, replicates: int = 10000, seed: int = 20261107) -> dict:
    """Resample aligned problems, retaining cross-condition dependence in each draw."""
    difference = np.asarray(main, dtype=float) - np.asarray(control, dtype=float)
    if difference.ndim != 1 or not len(difference) or len(main) != len(control):
        raise ValueError("Nonempty, aligned problem arrays required")
    rng = np.random.default_rng(seed)
    means = []
    for start in range(0, replicates, 256):
        indices = rng.integers(len(difference), size=(min(256, replicates - start), len(difference)))
        means.extend(difference[indices].mean(axis=1).tolist())
    low, high = np.quantile(means, [0.025, 0.975])
    return {"difference": float(difference.mean()), "low": float(low), "high": float(high), "n": len(difference)}


def novelty_intervention(generations: list[dict], coefficient: float) -> dict:
    """Check bonus activation and weight changes on each recorded candidate population.

    This is a descriptive, post-hoc local counterfactual, not a replay of a whole
    training trajectory. Reuse the optimizer's coefficient function so positive
    bonuses rounded away in FP32 do not count as changes.
    """
    result = {
        "generations_observed": len(generations),
        "candidates_observed": 0,
        "candidates_positive_novelty": 0,
        "candidates_tiny_positive_novelty": 0,
        "generations_positive_novelty": 0,
        "generations_weight_changed": 0,
        "candidates_weight_changed": 0,
        "largest_absolute_weight_change": 0.0,
    }
    for row in generations:
        quality = torch.tensor(row["candidate_quality"], dtype=torch.float64)
        novelty = torch.tensor(row["candidate_novelty"], dtype=torch.float32)
        if quality.shape != novelty.shape or quality.ndim != 1 or not len(quality):
            raise ValueError("Aligned nonempty candidate quality and novelty vectors required")
        difference = candidate_weights(quality, novelty, coefficient) - candidate_weights(quality, novelty, 0.0)
        positive, changed = int((novelty > 0).sum()), int((difference != 0).sum())
        tiny_positive = int(((novelty > 0) & (novelty < 1e-5)).sum())
        result["candidates_observed"] += len(quality)
        result["candidates_positive_novelty"] += positive
        result["candidates_tiny_positive_novelty"] += tiny_positive
        result["generations_positive_novelty"] += bool(positive)
        result["generations_weight_changed"] += bool(changed)
        result["candidates_weight_changed"] += changed
        result["largest_absolute_weight_change"] = max(
            result["largest_absolute_weight_change"], float(difference.abs().max())
        )
    return result


def _coefficients(row: dict, coefficient: float) -> tuple[np.ndarray, np.ndarray, float | None]:
    """Return recomputed task-only Z, applied W and the largest gap to any recorded W.

    Reusing the optimizer's own functions reproduces its float32 arithmetic.
    The recorded vector, when present, is the one that was applied to the master.
    """
    quality = torch.tensor(row["candidate_quality"], dtype=torch.float64)
    novelty = torch.tensor(row["candidate_novelty"], dtype=torch.float32)
    task = z_scores(quality).double().numpy()
    applied = candidate_weights(quality, novelty, coefficient).double().numpy()
    error = None
    if "candidate_weights" in row:
        recorded = np.asarray(row["candidate_weights"], dtype=float)
        error = float(np.abs(recorded - applied).max())
        applied = recorded
    return task, applied, error


def _cosine(a: np.ndarray, b: np.ndarray) -> float | None:
    """Cosine similarity clamped to [-1, 1], undefined (None) when either vector is zero."""
    norm = np.linalg.norm(a) * np.linalg.norm(b)
    return max(-1.0, min(1.0, float(a @ b / norm))) if norm else None


def treatment_strength(generations: list[dict], coefficient: float) -> dict:
    """Measure how much of each applied ES coefficient vector came from the novelty term.

    The update is alpha/N * sum_i W_i eps_i with independent Gaussian eps_i over
    d ~ 5e8 parameters. Such vectors are nearly orthogonal, with squared norms
    concentrating at d (Vershynin, High-Dimensional Probability, 1st ed., Thm. 3.1.1 and Remark 3.2.5:
    https://www.math.uci.edu/~rvershyn/papers/HDP-book/HDP-1.pdf), so the
    coefficient-space norms and cosines below approximate parameter-space ones.
    This is a descriptive, post-hoc decomposition, not a counterfactual replay.
    """
    shares, cosines, direct_sq, common_sq = [], [], 0.0, 0.0
    result = {"generations_observed": len(generations), "flat_quality_generations": 0, "generations_with_update": 0,
              "max_bonus": 0.0, "max_recorded_weight_error": None}
    for row in generations:
        task, applied, error = _coefficients(row, coefficient)
        if error is not None:
            result["max_recorded_weight_error"] = max(result["max_recorded_weight_error"] or 0.0, error)
        direct = applied - task
        result["flat_quality_generations"] += not task.any()
        result["max_bonus"] = max(result["max_bonus"], float(np.abs(direct).max()))
        direct_sq += float(direct @ direct)
        common_sq += len(direct) * float(direct.mean()) ** 2
        total = np.linalg.norm(applied)
        shares.append(float(np.linalg.norm(direct) / total) if total else None)
        result["generations_with_update"] += bool(total)
        if (cosine := _cosine(applied, task)) is not None:
            cosines.append(cosine)
    observed = [share for share in shares if share is not None]
    result.update(
        share_by_generation=shares,
        mean_share=float(np.mean(observed)) if observed else None,
        max_share=max(observed) if observed else None,
        min_cosine_to_task_only=min(cosines) if cosines else None,
        common_share_of_bonus=math.sqrt(common_sq / direct_sq) if direct_sq else None,
    )
    return result


def arm_divergence(main: list[dict], control: list[dict], coefficient: float) -> dict:
    """Compare the two arms' applied coefficient vectors under their shared perturbation seeds.

    Both arms draw eps_{g,i} from the same seed schedule, so cos(W_main_g, W_control_g)
    approximates the cosine between the two parameter updates at generation g, and the
    cosine of the concatenated vectors approximates the cosine between the two total
    displacements from the common initialization. The main-minus-control difference is
    split into the direct novelty term ||W_main - Z_main|| and the part induced by
    different task scores, ||Z_main - Z_control||.
    """
    if len(main) != len(control):
        raise ValueError("Arm trajectories must be aligned by generation")
    cosines, first, stacked = [], None, {"main": [], "control": [], "direct": [], "induced": []}
    for generation, (row_main, row_control) in enumerate(zip(main, control, strict=True), start=1):
        task_main, applied_main, _ = _coefficients(row_main, coefficient)
        task_control, applied_control, _ = _coefficients(row_control, 0.0)
        cosines.append(_cosine(applied_main, applied_control))
        if first is None and not np.array_equal(applied_main, applied_control):
            first = generation
        stacked["main"].append(applied_main)
        stacked["control"].append(applied_control)
        stacked["direct"].append(applied_main - task_main)
        stacked["induced"].append(task_main - task_control)
    vectors = {key: np.concatenate(value) if value else np.zeros(0) for key, value in stacked.items()}
    difference = float(np.linalg.norm(vectors["main"] - vectors["control"]))
    direct = float(np.linalg.norm(vectors["direct"]))
    return {
        "generations": len(main),
        "first_differing_generation": first,
        "cosine_by_generation": cosines,
        "final_cosine": cosines[-1] if cosines else None,
        "cumulative_cosine": _cosine(vectors["main"], vectors["control"]),
        "direct_norm": direct,
        "induced_norm": float(np.linalg.norm(vectors["induced"])),
        "difference_norm": difference,
        "direct_fraction_of_difference": direct / difference if difference else None,
    }


def subtraction_only(structure: str) -> bool:
    """True when a canonical tree such as '(- 44 (- 7 29))' uses only subtraction."""
    operators = set(re.findall(r"\((\S)", structure))
    return operators == {"-"}


def subtraction_solvable(numbers: list[int], target: int) -> bool:
    """Exhaustively test whether some subtraction-only tree over all numbers hits the target.

    Repeatedly replacing an ordered pair (a, b) by a - b enumerates every binary tree,
    the standard search for Countdown-style puzzles; integers stay exact.
    """
    def reachable(values: tuple[int, ...]) -> bool:
        if len(values) == 1:
            return values[0] == target
        for i, a in enumerate(values):
            for j, b in enumerate(values):
                if i != j:
                    rest = tuple(v for k, v in enumerate(values) if k not in (i, j))
                    if reachable(rest + (a - b,)):
                        return True
        return False

    return reachable(tuple(numbers))



def subtraction_template_status(summary: dict) -> str:
    """Classify whether subtraction-only answers form a majority in both, neither, or one trained arm.

    Returns 'both_majority' when > 50% of both trained arms' correct primary-split answers are
    subtraction-only, 'both_minority' when < 50% of both trained arms' correct answers are
    subtraction-only, 'missing' when either arm lacks template counts or has zero correct answers,
    and 'mixed' otherwise.
    """
    split = summary.get("primary_split", "test")
    arms = [summary["methods"].get(name, {}).get("templates", {}).get(split) for name in ("main", "reward_only")]
    if not all(arms) or any(t["correct"] == 0 for t in arms):
        return "missing"
    if all(2 * t["correct_subtraction_only"] > t["correct"] for t in arms):
        return "both_majority"
    if all(2 * t["correct_subtraction_only"] < t["correct"] for t in arms):
        return "both_minority"
    return "mixed"


def subtraction_template_dominates(summary: dict) -> bool:
    """True when most correct primary-split answers of both trained arms are subtraction-only.

    Post hoc (2026-12-05 audit). It keeps generated prose study-specific: the template is
    rare at the pilot's generation 19 but dominates the generation-100 continuation.
    """
    return subtraction_template_status(summary) == "both_majority"

def template_composition(rows: list[dict]) -> dict:
    """Describe how greedy answers earn reward: subtraction-only templates and legality credit.

    Descriptive and post hoc. `legality_reward_share` is the fraction of total reward
    supplied by the 0.1 credit for legal expressions that miss the target.
    """
    solvable = [subtraction_solvable(row["numbers"], row["target"]) for row in rows]
    correct = [row for row in rows if row["correct"]]
    legal_wrong = [row for row in rows if row["valid"] and not row["correct"]]
    reward = sum(row["reward"] for row in rows)

    def accuracy(flag: bool) -> float | None:
        chosen = [row["correct"] for row, value in zip(rows, solvable, strict=True) if value == flag]
        return sum(chosen) / len(chosen) if chosen else None

    return {
        "responses": len(rows),
        "correct": len(correct),
        "legal_wrong": len(legal_wrong),
        "correct_subtraction_only": sum(subtraction_only(row["structure"]) for row in correct),
        "legal_wrong_subtraction_only": sum(subtraction_only(row["structure"]) for row in legal_wrong),
        "bare_valid": sum(row["valid"] and "<answer>" not in row["response"] for row in rows),
        "truncated": sum(bool(row["truncated"]) for row in rows),
        "legality_reward_share": (reward - len(correct)) / reward if reward else None,
        "subtraction_solvable_problems": sum(solvable),
        "accuracy_subtraction_solvable": accuracy(True),
        "accuracy_not_subtraction_solvable": accuracy(False),
    }
