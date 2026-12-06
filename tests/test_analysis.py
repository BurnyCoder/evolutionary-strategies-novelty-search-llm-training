"""Analytic checks for the registered pass@k and paired problem bootstrap."""

import numpy as np
import pytest

from novelty_es.analysis import (
    _cosine,
    arm_divergence,
    novelty_intervention,
    paired_bootstrap,
    pass_at_k,
    subtraction_only,
    subtraction_solvable,
    subtraction_template_dominates,
    subtraction_template_status,
    template_composition,
    treatment_strength,
)


def test_pass_estimator_edge_cases_and_reference():
    assert pass_at_k(16, 0, 8) == 0
    assert pass_at_k(16, 16, 8) == 1
    assert pass_at_k(16, 1, 8) == 0.5
    assert pass_at_k(16, 4, 1) == 0.25
    with pytest.raises(ValueError):
        pass_at_k(7, 3, 8)


def test_paired_bootstrap_uses_paired_rows():
    identical = np.array([0, 1, 0, 1, 1])
    result = paired_bootstrap(identical, identical, replicates=100)
    assert result == {"difference": 0.0, "low": 0.0, "high": 0.0, "n": 5}
    result = paired_bootstrap(np.ones(5), np.zeros(5), replicates=100)
    assert result["low"] == result["high"] == result["difference"] == 1.0


def test_novelty_activation_is_distinct_from_an_optimizer_intervention():
    """Post-normalization addition retains both common and varying novelty bonuses."""
    rows = [
        {"candidate_quality": [0.0, 0.1], "candidate_novelty": [0.0, 0.0]},
        {"candidate_quality": [0.0, 0.1], "candidate_novelty": [0.5, 0.5]},
        {"candidate_quality": [0.1, 0.1], "candidate_novelty": [0.0, 1.0]},
    ]
    result = novelty_intervention(rows, 0.25)
    assert result["generations_observed"] == 3
    assert result["candidates_observed"] == 6
    assert result["candidates_positive_novelty"] == 3
    assert result["generations_positive_novelty"] == 2
    assert result["generations_weight_changed"] == 2
    assert result["candidates_weight_changed"] == 3
    assert result["largest_absolute_weight_change"] == 0.25


def test_novelty_diagnostic_replays_float32_fitness_and_handles_missing_runs():
    """A bonus rounded away in FP32 must not count as an effective coefficient change."""
    rows = [{"candidate_quality": [0.0, 1.0], "candidate_novelty": [0.0, 1e-12]}]
    assert novelty_intervention(rows, 0.25)["generations_weight_changed"] == 0
    assert novelty_intervention([], 0.25)["generations_observed"] == 0


def test_treatment_strength_separates_direct_bonus_from_task_weights():
    """Known vectors: Z = (-1, 1), bonus (0, 0.5) gives share 0.5/||W|| and cosine to Z."""
    rows = [
        {"candidate_quality": [0.0, 1.0], "candidate_novelty": [0.0, 0.5], "candidate_weights": [-1.0, 1.5]},
        {"candidate_quality": [0.2, 0.2], "candidate_novelty": [0.0, 0.0]},
    ]
    result = treatment_strength(rows, 1.0)
    assert result["generations_observed"] == 2
    assert result["flat_quality_generations"] == 1
    assert result["generations_with_update"] == 1  # The flat, bonus-free generation applies no update.
    share = 0.5 / np.hypot(1.0, 1.5)
    assert result["mean_share"] == pytest.approx(share, rel=1e-6)
    assert result["max_share"] == pytest.approx(share, rel=1e-6)
    assert result["share_by_generation"][1] is None
    assert result["min_cosine_to_task_only"] == pytest.approx((1 + 1.5) / (np.sqrt(2) * np.hypot(1, 1.5)), rel=1e-6)
    assert result["max_bonus"] == pytest.approx(0.5)
    # The common (mean) part of (0, 0.5) is (0.25, 0.25): half the squared norm.
    assert result["common_share_of_bonus"] == pytest.approx(np.sqrt(0.5), rel=1e-6)
    assert result["max_recorded_weight_error"] == 0.0
    assert treatment_strength([], 1.0)["generations_observed"] == 0


def test_arm_divergence_measures_direct_and_induced_coefficient_differences():
    """Shared seeds make coefficient cosines the update-direction cosines."""
    main = [
        {"candidate_quality": [0.0, 1.0], "candidate_novelty": [0.0, 0.0], "candidate_weights": [-1.0, 1.0]},
        {"candidate_quality": [0.0, 1.0], "candidate_novelty": [0.0, 0.5], "candidate_weights": [-1.0, 1.5]},
        {"candidate_quality": [1.0, 0.0], "candidate_novelty": [0.0, 0.0], "candidate_weights": [1.0, -1.0]},
    ]
    control = [
        {"candidate_quality": [0.0, 1.0], "candidate_novelty": [0.0, 0.0], "candidate_weights": [-1.0, 1.0]},
        {"candidate_quality": [0.0, 1.0], "candidate_novelty": [0.0, 0.5], "candidate_weights": [-1.0, 1.0]},
        {"candidate_quality": [0.0, 1.0], "candidate_novelty": [0.0, 0.0], "candidate_weights": [-1.0, 1.0]},
    ]
    result = arm_divergence(main, control, 1.0)
    assert result["generations"] == 3
    assert result["first_differing_generation"] == 2
    assert result["cosine_by_generation"][0] == pytest.approx(1.0)
    assert result["cosine_by_generation"][2] == pytest.approx(-1.0)
    assert result["direct_norm"] == pytest.approx(0.5)
    assert result["induced_norm"] == pytest.approx(np.sqrt(8.0), rel=1e-6)
    assert result["direct_fraction_of_difference"] == pytest.approx(0.5 / np.sqrt(0.25 + 8.0), rel=1e-6)
    stacked_main, stacked_control = np.array([-1, 1, -1, 1.5, 1, -1]), np.array([-1, 1, -1, 1, -1, 1.0])
    expected = stacked_main @ stacked_control / np.linalg.norm(stacked_main) / np.linalg.norm(stacked_control)
    assert result["cumulative_cosine"] == pytest.approx(expected, rel=1e-6)
    with pytest.raises(ValueError, match="aligned"):
        arm_divergence(main, control[:2], 1.0)


def test_subtraction_templates_and_exhaustive_solvability():
    assert subtraction_only("(- 44 (- 7 29))")
    assert not subtraction_only("(- (* 2 3) 4)")
    assert not subtraction_only("")
    assert subtraction_solvable([10, 3, 2], 5)  # 10 - 3 - 2
    assert subtraction_solvable([10, 3, 2], 9)  # 10 - (3 - 2)
    assert not subtraction_solvable([10, 3, 2], 6)
    assert subtraction_solvable([1, 2, 3, 4], 0)  # (4 - 1) - (3 - 2)


def test_template_composition_counts_correct_and_legal_wrong_forms():
    rows = [
        {"numbers": [10, 3, 2], "target": 5, "correct": True, "valid": True, "reward": 1.0,
         "structure": "(- (- 10 3) 2)", "response": "<answer>10-3-2</answer>", "truncated": False},
        {"numbers": [10, 3, 2], "target": 6, "correct": False, "valid": True, "reward": 0.1,
         "structure": "(- (- 10 3) 2)", "response": "10-3-2", "truncated": False},
        {"numbers": [4, 5, 6], "target": 120, "correct": True, "valid": True, "reward": 1.0,
         "structure": "(* (* 4 5) 6)", "response": "<answer>4*5*6</answer>", "truncated": False},
        {"numbers": [4, 5, 6], "target": 8, "correct": False, "valid": False, "reward": 0.0,
         "structure": "", "response": "I think", "truncated": True},
    ]
    result = template_composition(rows)
    assert result["responses"] == 4 and result["correct"] == 2 and result["legal_wrong"] == 1
    assert result["correct_subtraction_only"] == 1 and result["legal_wrong_subtraction_only"] == 1
    assert result["bare_valid"] == 1 and result["truncated"] == 1
    assert result["legality_reward_share"] == pytest.approx(0.1 / 2.1)
    assert result["subtraction_solvable_problems"] == 1
    assert result["accuracy_subtraction_solvable"] == 1.0
    assert result["accuracy_not_subtraction_solvable"] == pytest.approx(1 / 3)


def test_subtraction_template_dominance_requires_a_majority_in_both_arms():
    def summary(main, control):
        def method(counts):
            return {"templates": {"fresh": {"correct": counts[0], "correct_subtraction_only": counts[1]}}}
        return {"primary_split": "fresh", "methods": {"main": method(main), "reward_only": method(control)}}
    assert subtraction_template_dominates(summary((151, 144), (158, 150)))
    assert not subtraction_template_dominates(summary((23, 1), (23, 1)))
    assert not subtraction_template_dominates(summary((10, 6), (10, 5)))  # exactly half is not a majority
    assert not subtraction_template_dominates(summary((0, 0), (10, 9)))
    assert not subtraction_template_dominates({"primary_split": "test", "methods": {}})


def test_cosine_clamps_floating_point_overshoot_and_tiny_noise_is_counted():
    vec = np.array([1.0 / np.sqrt(3.0), 1.0 / np.sqrt(3.0), 1.0 / np.sqrt(3.0)], dtype=np.float64)
    assert -1.0 <= _cosine(vec, vec) <= 1.0
    assert -1.0 <= _cosine(vec, -vec) <= 1.0
    rows = [{"candidate_quality": [0.0, 1.0], "candidate_novelty": [1.12e-8, 0.05]}]
    res = novelty_intervention(rows, 1.0)
    assert res["candidates_positive_novelty"] == 2
    assert res["candidates_tiny_positive_novelty"] == 1


def test_subtraction_template_status_distinguishes_mixed_and_missing():
    def summary(main, control):
        def method(counts):
            return {"templates": {"fresh": {"correct": counts[0], "correct_subtraction_only": counts[1]}}}
        return {"primary_split": "fresh", "methods": {"main": method(main), "reward_only": method(control)}}
    assert subtraction_template_status(summary((10, 8), (10, 9))) == "both_majority"
    assert subtraction_template_status(summary((10, 2), (10, 1))) == "both_minority"
    assert subtraction_template_status(summary((10, 8), (10, 5))) == "mixed"
    assert subtraction_template_status(summary((0, 0), (10, 9))) == "missing"
    assert subtraction_template_status({"primary_split": "test", "methods": {}}) == "missing"
