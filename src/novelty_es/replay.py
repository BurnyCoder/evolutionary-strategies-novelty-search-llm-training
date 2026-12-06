"""Replay recorded ES updates tensor by tensor and compare the results exactly with saved masters.

The update theta_{g+1} = theta_g + alpha/N * sum_i W_{g,i} eps_{g,i} depends only on the
perturbation seeds and the recorded coefficients W, never on model outputs
(ES at Scale, Algorithm 2: https://arxiv.org/abs/2509.24372). Every tensor has its own seeded
noise stream (FullWeightES.noise), so each tensor can be replayed independently with the
training code's own update(), which needs one tensor in memory instead of the whole model.
A bitwise match with a saved master implies the recorded coefficients, seeds and start produced
it. This module only does element-wise arithmetic; it runs no model forward pass.
Reproducibility depends on the same PyTorch build and device:
https://docs.pytorch.org/docs/stable/notes/randomness.html .
"""

import hashlib
from collections.abc import Iterator

import torch

from .optimizer import FullWeightES


def ordered_bits(tensor: torch.Tensor) -> torch.Tensor:
    """Map float32 bit patterns to integers whose differences count units in the last place.

    Negative floats are reflected so the order is monotone and -0.0 equals +0.0, the standard
    construction described by Dawson: https://randomascii.wordpress.com/2012/02/25/comparing-floating-point-numbers-2012-edition/ .
    """
    bits = tensor.contiguous().view(torch.int32).to(torch.int64)
    return torch.where(bits < 0, -(2**31) - bits, bits)


class Comparison:
    """Accumulate an exact comparison of a replayed FP32 master with a saved one, tensor by tensor."""

    def __init__(self) -> None:
        self.tensors = self.elements = self.differing = self.max_ulp = 0
        self.max_abs = 0.0
        self.digests = {"replayed": hashlib.sha256(), "saved": hashlib.sha256()}

    def add(self, name: str, replayed: torch.Tensor, saved: torch.Tensor) -> None:
        """Hash name plus raw bytes in caller order (sorted names) and count unequal elements."""
        if replayed.shape != saved.shape or {replayed.dtype, saved.dtype} != {torch.float32}:
            raise ValueError(f"Misaligned FP32 tensors: {name}")
        replayed, saved = replayed.detach().cpu().contiguous(), saved.detach().cpu().contiguous()
        for key, tensor in (("replayed", replayed), ("saved", saved)):
            self.digests[key].update(name.encode())
            self.digests[key].update(tensor.numpy().tobytes())
        self.tensors += 1
        self.elements += replayed.numel()
        unequal = replayed.view(torch.int32) != saved.view(torch.int32)
        if count := int(unequal.sum()):
            self.differing += count
            diff_abs = (replayed - saved).abs()
            max_elem = float(diff_abs.max())
            if torch.isnan(diff_abs).any() or max_elem > self.max_abs:
                self.max_abs = max_elem
            self.max_ulp = max(self.max_ulp, int((ordered_bits(replayed) - ordered_bits(saved)).abs().max()))

    def result(self) -> dict:
        return {
            "identical": self.differing == 0,
            "tensors": self.tensors,
            "elements": self.elements,
            "differing_elements": self.differing,
            "max_abs_difference": self.max_abs,
            "max_ulp_difference": self.max_ulp,
            "replayed_sha256": self.digests["replayed"].hexdigest(),
            "saved_sha256": self.digests["saved"].hexdigest(),
        }


def replay_tensor(
    name: str,
    initial: torch.Tensor,
    steps: list[tuple[list[int], list[float]]],
    sigma: float,
    alpha: float,
    device: str,
    stops: set[int],
) -> Iterator[tuple[int, torch.Tensor]]:
    """Apply each recorded (seeds, coefficients) step to one tensor; yield it after each stop generation.

    The yielded tensor is updated in place by later steps, so callers must use it before resuming.
    """
    optimizer = FullWeightES.from_master({name: initial}, sigma, alpha, device)
    for generation, (seeds, weights) in enumerate(steps, start=1):
        optimizer.update(seeds, weights)
        if generation in stops:
            yield generation, optimizer.master[name]
        if generation >= max(stops):
            return
