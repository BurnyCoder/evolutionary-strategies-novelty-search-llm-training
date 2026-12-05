"""The 2026-12-05 review must be generated entirely from records, and skipped when a record is missing."""

import json

from novelty_es.neurips_review import AGREEMENT, RECORDS, write_neurips_review
from novelty_es.runtime import atomic_json


def _summary():
    template = {"responses": 4, "correct": 2, "legal_wrong": 1, "correct_subtraction_only": 2, "legal_wrong_subtraction_only": 1,
                "bare_valid": 0, "truncated": 1, "legality_reward_share": 0.05, "subtraction_solvable_problems": 3,
                "accuracy_subtraction_solvable": 2 / 3, "accuracy_not_subtraction_solvable": 0.0}
    strength = {"mean_share": 0.0018, "max_share": 0.0116, "max_bonus": 0.0625, "common_share_of_bonus": 0.2}
    method = {"templates": {"test": template}, "training_observations": {"treatment_strength": strength}}
    return {"primary_split": "test", "methods": {"original": method, "main": method, "reward_only": method},
            "arm_divergence": {"generations": 19, "first_differing_generation": 2, "final_cosine": 0.856, "cumulative_cosine": 0.916,
                               "direct_norm": 0.0945, "induced_norm": 9.78, "direct_fraction_of_difference": 0.0097}}


def _records():
    comparison = {"label": "pilot main final", "generation": 19, "role": "endpoint", "identical": True, "differing_elements": 0,
                  "max_ulp_difference": 0, "file_sha256": "786ac734ea7760f2", "elements": 10}
    replay = {"model": {"id": "m", "revision": "7ae557604adf", "elements": 10}, "same_torch_and_gpu_as_recorded": True,
              "environment": {"torch": "2.14.1+cu130", "gpu": "gpu"}, "comparisons": [comparison],
              "calibration_smoke_test": {**comparison, "file_sha256": "e62db6b81c2e"},
              "negative_controls": [{"name": "swapped arm coefficients", "replayed_stream": "reward_only", "generation": 19,
                                     "identical": False, "differing_elements": 9, "elements": 10, "scope": "all tensors"}],
              "parameter_space": {"pilot": {"generations": 19, "displacement_cosine": 0.9161, "coefficient_cumulative_cosine": 0.9160,
                                            "norm_ratio": {"main": 1.0001, "reward_only": 0.9999}}}}
    study = {"primary_split": "test", "grading": {"main/test": {"responses": 4, "mismatches": 0, "correct_changed_by_strict_tags": 0}},
             "paired": {"main_correct": 23, "control_correct": 23, "both_correct": 20, "main_only": 3, "control_only": 3,
                        "both_wrong": 2022, "exact_mcnemar_p": 1.0,
                        "bootstrap": {"difference": 0.0, "low": -0.00244140625, "high": 0.00244140625, "n": 2048}},
             "matches_recorded_interval": True, "matches_recorded_discordance": True, "matches_recorded_pass_at_k": True,
             "compatible_effects": {"percentage_points": [-0.244, 0.244], "relative_to_control": [-0.217, 0.217]},
             "training_exposure": {"prompts": 100, "held_out_ids": 0, "held_out_multisets": 0},
             "coefficients": {"main": {"generations": 19, "responses": 27360, "regrade_mismatches": 0,
                                       "max_quality_error": 0.0, "max_weight_error": 0.0}}}
    checks = {"studies": {"pilot": study}, "data": {"shared_between_splits": {"train/test": 0}, "duplicates_within_split": {"test": 0}}}
    reward = {"numbers": [44, 7, 29], "target": 80, "cases": {"bare correct": {"response": "44 + 29 + 7", "es_at_scale_reward": 0.0,
                                                                              "this_project_reward": 1.0}},
              "source": {"files": {"es_at_scale/reward_function/countdown_grader.py": {"url": "https://example.org/grader.py"}}}}
    return {"optimizer-replay": replay, "independent-checks": checks, "countdown-reward-differences": reward}


def test_review_is_generated_from_records_or_skipped(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    output = tmp_path / "release"
    for slug in ("pilot", "continuation-seed0-gen100"):
        atomic_json(output / "releases" / slug / "summary.json", _summary())
    assert write_neurips_review(output) is None
    for name, record in _records().items():
        RECORDS[name].parent.mkdir(parents=True, exist_ok=True)
        RECORDS[name].write_text(json.dumps(record), encoding="utf-8")
    text = write_neurips_review(output).read_text(encoding="utf-8")
    assert "reproduced 1 of 1 saved final masters exactly" in text
    assert "| pilot / test | 23 / 23 | 20 / 3 / 3 / 2022 | +0.000 [-0.244, +0.244] | 1 | yes | yes | 0 of 4 | 0 |" in text
    assert "0.18%" in text and "0.9161" in text and "2 of 2" in text and "not supported" in text
    assert "Overall: 2 (Reject)" in text and "Hoenig & Heisey" in text
    assert "Every rebuilt coefficient equals the recorded value exactly." in text
    assert "In the pilot study most correct answers of both trained arms are subtraction-only" in text
    assert "token cap more often" not in text  # equal truncation counts in the fixture, so no brevity claim
    assert "supplies between 5% and 5% of each model's reward on the primary sets, and it differs" in text
    assert "Two independent implementations agree" in text and "Revision 2026-12-06" not in text
    interval = {"difference": 0.0, "low": -0.1, "high": 0.1}
    names = ["novelty_es.analysis.paired_bootstrap", "scripts/recompute_headlines.py bootstrap"]
    agreement = {"studies": {"pilot": {"main - reward_only (primary)": {"implementations": {n: interval for n in names}}}},
                 "comparisons": 1, "all_identical": True, "max_abs_difference": 0.0}
    AGREEMENT.write_text(json.dumps(agreement), encoding="utf-8")
    text = write_neurips_review(output).read_text(encoding="utf-8")
    assert ("All 2 bootstrap implementations in the repository (`novelty_es.analysis.paired_bootstrap`, "
            "`scripts/recompute_headlines.py bootstrap`) give intervals identical to the recorded ones on all 1") in text
    assert "(revised 2026-12-06)" in text and "## Revision 2026-12-06" in text and "[bootstrap agreement]" in text
