"""CPU checks for the recorded-update replay; the GPU run itself is scripts/replay_updates.py."""

import math

import pytest
import torch

from novelty_es.optimizer import FullWeightES, perturbation_seeds
from novelty_es.replay import Comparison, ordered_bits, replay_tensor


def _schedule(generations=3, population=4):
    """Nonflat coefficients with one all-zero generation, which update() must skip."""
    weights = [[0.5, -1.0, 0.25, 0.25], [0.0] * population, [1.5, 0.0, -0.75, -0.75]]
    return [(perturbation_seeds(0, g, population), weights[g]) for g in range(generations)]


def _initial():
    generator = torch.Generator().manual_seed(1)
    return {
        "a.weight": torch.randn(5, 3, generator=generator).bfloat16().float(),
        "b.bias": torch.randn(7, generator=generator).bfloat16().float(),
    }


def _trained(initial, steps):
    """Reference: the whole-model optimizer exactly as training calls it."""
    optimizer = FullWeightES.from_master(initial, 1e-3, 5e-4, "cpu")
    for seeds, weights in steps:
        optimizer.update(seeds, weights)
    return optimizer.master


def _compare(replayed_masters, saved):
    comparison = Comparison()
    for name in sorted(saved):
        comparison.add(name, replayed_masters[name], saved[name])
    return comparison.result()


def _replayed(initial, steps, stop):
    out = {}
    for name in sorted(initial):
        for generation, tensor in replay_tensor(name, initial[name], steps, 1e-3, 5e-4, "cpu", {stop}):
            out[name] = tensor.clone()
            assert generation == stop
    return out


def test_tensorwise_replay_reproduces_whole_model_update_bitwise():
    initial, steps = _initial(), _schedule()
    result = _compare(_replayed(initial, steps, 3), _trained(initial, steps))
    assert result["identical"] and result["differing_elements"] == 0 and result["max_ulp_difference"] == 0
    assert result["replayed_sha256"] == result["saved_sha256"] and result["elements"] == 22


def test_one_ulp_and_wrong_start_are_detected():
    initial, steps = _initial(), _schedule()
    saved = _trained(initial, steps)
    nudged = {name: tensor.clone() for name, tensor in saved.items()}
    nudged["b.bias"][0] = torch.nextafter(nudged["b.bias"][0], torch.tensor(math.inf))
    result = _compare(saved, nudged)
    assert not result["identical"] and result["differing_elements"] == 1 and result["max_ulp_difference"] == 1
    wrong = {name: tensor + 1e-3 for name, tensor in initial.items()}
    assert not _compare(_replayed(wrong, steps, 3), saved)["identical"]
    swapped = [(seeds, list(reversed(weights))) for seeds, weights in steps]
    assert not _compare(_replayed(initial, swapped, 3), saved)["identical"]


def test_ordered_bits_measure_ulps_across_zero():
    values = torch.tensor([-1.4e-45, -0.0, 0.0, 1.4e-45, 1.0], dtype=torch.float32)
    assert ordered_bits(values).tolist() == [-1, 0, 0, 1, 1065353216]


def test_comparison_rejects_misaligned_masters():
    comparison = Comparison()
    with pytest.raises(ValueError):
        comparison.add("x", torch.zeros(3), torch.zeros(4))
    with pytest.raises(ValueError):
        comparison.add("x", torch.zeros(3), torch.zeros(3, dtype=torch.bfloat16))


def test_comparison_detects_signed_zero_and_nan_bitwise():
    comparison = Comparison()
    comparison.add("z", torch.tensor([0.0], dtype=torch.float32), torch.tensor([-0.0], dtype=torch.float32))
    res = comparison.result()
    assert not res["identical"] and res["differing_elements"] == 1
    nan_cmp = Comparison()
    nan_cmp.add("n", torch.tensor([float("nan")], dtype=torch.float32), torch.tensor([0.0], dtype=torch.float32))
    nan_res = nan_cmp.result()
    assert not nan_res["identical"] and nan_res["differing_elements"] == 1
