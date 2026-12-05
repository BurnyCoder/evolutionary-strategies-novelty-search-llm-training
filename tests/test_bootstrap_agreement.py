"""Every paired-bootstrap implementation in the repository must give the same registered interval."""

import importlib.util
from pathlib import Path

import numpy as np
import pytest

from novelty_es.analysis import paired_bootstrap


def load():
    """Import the comparison script by path, as CI runs it."""
    spec = importlib.util.spec_from_file_location("compare_bootstraps", Path("scripts/compare_bootstraps.py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def rows(values):
    """Graded rows in the evaluation.json shape; IDs sort in problem order."""
    return [{"problem_id": f"p{i:04d}", "correct": bool(value)} for i, value in enumerate(values)]


def test_every_bootstrap_implementation_gives_the_same_interval():
    module = load()
    rng = np.random.default_rng(3)
    first, second = rows(rng.random(300) < 0.4), rows(rng.random(300) < 0.3)
    recorded = paired_bootstrap([r["correct"] for r in first], [r["correct"] for r in second], 10000)
    result = module.compare(first, second, recorded, 10000)
    assert len(result["implementations"]) == 5
    assert result["identical"] and result["max_abs_difference"] == 0


def test_a_changed_recorded_interval_is_reported():
    module = load()
    first, second = rows([1, 0, 1, 1, 0, 0, 1, 0]), rows([0, 0, 1, 0, 1, 0, 0, 0])
    recorded = paired_bootstrap([r["correct"] for r in first], [r["correct"] for r in second], 1000)
    recorded["low"] -= 0.125
    result = module.compare(first, second, recorded, 1000)
    assert not result["identical"] and result["max_abs_difference"] == pytest.approx(0.125)
