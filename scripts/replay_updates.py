"""Replay every recorded ES update from the pinned base weights and compare with the saved FP32 masters.

Usage:
  uv run python scripts/replay_updates.py --pilot-dir <restored pilot> --continuation-dir <restored continuation> \
      --calibration artifacts/pilot/calibration.pt --output reports/reviews/optimizer-replay-2026-12-05.json

Global context: the saved runs keep final masters and every applied coefficient vector, but no
generation-zero snapshot. If theta_0 (pinned BF16 weights widened to FP32, as FullWeightES does)
plus the recorded updates reproduces each saved master bit for bit, the start and the update
record are consistent with the registered procedure. Negative controls (swapped arm coefficients,
a wrong perturbation seed, a one-ULP start change) must fail. Element-wise GPU arithmetic only:
no model forward pass, no response generation, no training. Whole-model updates run exactly as in
training (FullWeightES.update); one saved checkpoint at a time is read sequentially, because
memory-mapping 2 GB checkpoints from an external disk was I/O bound.
Safe tensor access: https://huggingface.co/docs/safetensors/index .
"""

import argparse
import hashlib
import json
import logging
import math
import platform
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import torch
from dotenv import load_dotenv
from safetensors import safe_open

from novelty_es.analysis import arm_divergence
from novelty_es.optimizer import FullWeightES, perturbation_seeds
from novelty_es.replay import Comparison, replay_tensor
from novelty_es.runtime import atomic_json

ARMS = ("main", "reward_only")
NUDGED_TENSOR = "model.layers.0.self_attn.q_proj.weight"
CHUNK = 1 << 24
HASHES: dict[Path, str] = {}


def file_sha256(path: Path) -> str:
    """Stream each checkpoint once so its identity can be matched with the published manifests."""
    if path not in HASHES:
        digest = hashlib.sha256()
        with path.open("rb") as handle:
            while block := handle.read(1 << 24):
                digest.update(block)
        HASHES[path] = digest.hexdigest()
    return HASHES[path]


def saved_master(path: Path, generation: int | None, condition: str | None) -> dict[str, torch.Tensor]:
    """Read one checkpoint (https://docs.pytorch.org/docs/stable/generated/torch.load.html) and check its labels."""
    state = torch.load(path, map_location="cpu", weights_only=True)
    if generation is not None and (state["generation"], state["condition"]) != (generation, condition):
        raise ValueError(f"{path} is not {condition} at generation {generation}")
    return state["master"]


def initial_master(source: str, names: list[str] | None = None) -> dict[str, torch.Tensor]:
    """The model is loaded in BF16 and FullWeightES widens each parameter to an FP32 master."""
    with safe_open(source, framework="pt", device="cpu") as original:
        return {name: original.get_tensor(name).to(torch.bfloat16).float() for name in names or original.keys()}


def compare(replayed: dict[str, torch.Tensor], saved: dict[str, torch.Tensor]) -> dict:
    if replayed.keys() != saved.keys():
        raise ValueError("Parameter names differ")
    comparison = Comparison()
    for name in sorted(saved):
        comparison.add(name, replayed[name], saved[name])
    return comparison.result()


def steps_for(rows: list[dict], seed: int, population: int) -> list[tuple[list[int], list[float]]]:
    """Pair each committed generation's recorded coefficients with its registered seed schedule."""
    if [row["generation"] for row in rows] != list(range(1, len(rows) + 1)):
        raise ValueError("Metrics rows must be consecutive generations from 1")
    return [(perturbation_seeds(seed, g, population), row["candidate_weights"]) for g, row in enumerate(rows)]


def displacement_geometry(source: str, main_path: Path, control_path: Path) -> dict:
    """Cosine and norms of the two saved displacements from theta_0, accumulated in float64 chunks."""
    sums = {"dot": 0.0, "main": 0.0, "reward_only": 0.0}
    main, control = saved_master(main_path, None, None), saved_master(control_path, None, None)
    with safe_open(source, framework="pt", device="cpu") as original:
        for name in sorted(main):
            start = original.get_tensor(name).to(torch.bfloat16).float().reshape(-1)
            a, b = main[name].reshape(-1), control[name].reshape(-1)
            for offset in range(0, start.numel(), CHUNK):
                base = start[offset:offset + CHUNK].double()
                da, db = a[offset:offset + CHUNK].double() - base, b[offset:offset + CHUNK].double() - base
                sums["dot"] += float(da @ db)
                sums["main"] += float(da @ da)
                sums["reward_only"] += float(db @ db)
    return sums


def main() -> None:
    load_dotenv()
    from huggingface_hub import hf_hub_download

    parser = argparse.ArgumentParser()
    parser.add_argument("--pilot-dir", type=Path, required=True)
    parser.add_argument("--continuation-dir", type=Path, required=True)
    parser.add_argument("--calibration", type=Path, help="Optional calibration.pt: theta_0 plus one synthetic update")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    Path("logs").mkdir(exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s",
                        handlers=[logging.StreamHandler(sys.stdout), logging.FileHandler(f"logs/replay-updates-{stamp}.log")])
    started = time.perf_counter()
    pilot, continuation = args.pilot_dir, args.continuation_dir
    experiment = json.loads((pilot / "experiment.json").read_text(encoding="utf-8"))
    config = experiment["config"]
    seed, population, sigma, alpha = config["seed"], config["population"], config["sigma"], config["alpha"]
    rows = {arm: json.loads((continuation / arm / "metrics.json").read_text(encoding="utf-8")) for arm in ARMS}
    pilot_rows = {arm: json.loads((pilot / arm / "metrics.json").read_text(encoding="utf-8")) for arm in ARMS}
    for arm in ARMS:
        prefix = [row["candidate_weights"] for row in rows[arm][: len(pilot_rows[arm])]]
        if prefix != [row["candidate_weights"] for row in pilot_rows[arm]]:
            raise ValueError(f"Continuation {arm} does not extend the pilot coefficients")
    pilot_end, final = len(pilot_rows["main"]), len(rows["main"])
    streams = {arm: steps_for(rows[arm], seed, population) for arm in ARMS}
    streams["main_wrong_seed"] = steps_for(rows["main"][:pilot_end], seed + 1, population)
    paths = {
        ("main", pilot_end): pilot / "main/checkpoint.pt",
        ("reward_only", pilot_end): pilot / "reward_only/checkpoint.pt",
        ("reward_only", 31): continuation / "restart-parent/reward_only/checkpoint.pt",
        ("main", final, "expired"): continuation / "restart-parent/main/checkpoint.pt",
        ("main", final): continuation / "main/checkpoint.pt",
        ("reward_only", final): continuation / "reward_only/checkpoint.pt",
    }
    # (label, saved arm, generation, path key, role) for the positive comparisons.
    targets = [
        ("pilot main final", "main", pilot_end, ("main", pilot_end), "endpoint"),
        ("pilot control final", "reward_only", pilot_end, ("reward_only", pilot_end), "endpoint"),
        ("expired continuation control", "reward_only", 31, ("reward_only", 31), "intermediate"),
        ("expired continuation main", "main", final, ("main", final, "expired"), "intermediate"),
        ("continuation main final", "main", final, ("main", final), "endpoint"),
        ("continuation control final", "reward_only", final, ("reward_only", final), "endpoint"),
    ]
    other = {"main": "reward_only", "reward_only": "main"}
    # (name, replayed stream, generation, saved arm, path key) pairs that must NOT match.
    negatives = [("swapped arm coefficients", other[arm], generation, arm, key)
                 for _, arm, generation, key, role in targets if role == "endpoint"]
    negatives.append(("wrong perturbation seed (seed + 1)", "main_wrong_seed", pilot_end, "main", ("main", pilot_end)))
    source = hf_hub_download(config["model_id"], "model.safetensors", revision=config["model_revision"], local_files_only=True)
    comparisons, controls, calibration_result = {}, {}, None

    if args.calibration:
        optimizer = FullWeightES.from_master(initial_master(source), sigma, alpha, args.device)
        # Calibration ran before Amendment A, at code revision ddcd928, whose update() applied
        # centered_ranks(range(N)). That expression is copied verbatim: integer counts divided by 2
        # promote to float32, so the ranks are computed in float32, not float64.
        scores = torch.arange(population, dtype=torch.float64)
        lower = (scores[:, None] > scores[None, :]).sum(1)
        equal = (scores[:, None] == scores[None, :]).sum(1)
        ranks = ((lower + (equal - 1) / 2) / (population - 1) - 0.5).float().tolist()
        optimizer.update(perturbation_seeds(seed, 0, population), ranks)
        calibration_result = dict(path=str(args.calibration), file_sha256=file_sha256(args.calibration),
                                  **compare(optimizer.master, saved_master(args.calibration, None, None)))
        logging.info("calibration smoke test: %s", calibration_result)
    for stream, steps in streams.items():
        optimizer = FullWeightES.from_master(initial_master(source), sigma, alpha, args.device)
        stops = {g for _, arm, g, _, _ in targets if arm == stream} | {g for _, s, g, _, _ in negatives if s == stream}
        for generation, (seeds, weights) in enumerate(steps, start=1):
            optimizer.update(seeds, weights)
            logging.info("%s generation %d applied", stream, generation)
            if generation not in stops:
                continue
            checks = [(label, key, "target") for label, arm, g, key, _ in targets if arm == stream and g == generation]
            checks += [(index, key, "negative") for index, (_, s, g, _, key) in enumerate(negatives) if s == stream and g == generation]
            for label, key, kind in checks:
                path = paths[key]
                saved = saved_master(path, key[1], key[0])
                result = dict(file_sha256=file_sha256(path), **compare(optimizer.master, saved))
                (comparisons if kind == "target" else controls)[label] = result
                logging.info("%s %s at generation %d vs %s: identical=%s differing=%d max_ulp=%d",
                             kind, stream, generation, path, result["identical"], result["differing_elements"], result["max_ulp_difference"])
                if stream == "main" and key == ("main", pilot_end) and kind == "target":
                    # One-ULP start change on one tensor, replayed with the same per-tensor update path.
                    start = initial_master(source, [NUDGED_TENSOR])[NUDGED_TENSOR]
                    start.view(-1)[0] = torch.nextafter(start.view(-1)[0], torch.tensor(math.inf))
                    nudged = Comparison()
                    for _, tensor in replay_tensor(NUDGED_TENSOR, start, steps, sigma, alpha, args.device, {pilot_end}):
                        nudged.add(NUDGED_TENSOR, tensor, saved[NUDGED_TENSOR])
                    controls["nudged"] = nudged.result()
                del saved
        del optimizer

    gamma = config["novelty_weight"]
    with safe_open(source, framework="pt", device="cpu") as original:
        elements = sum(math.prod(original.get_slice(name).get_shape()) for name in original.keys())
    parameter_space = {}
    for study, generations, main_key, control_key in (("pilot", pilot_end, ("main", pilot_end), ("reward_only", pilot_end)),
                                                      ("continuation", final, ("main", final), ("reward_only", final))):
        sums = displacement_geometry(source, paths[main_key], paths[control_key])
        coefficients = arm_divergence(rows["main"][:generations], rows["reward_only"][:generations], gamma)
        predicted = {arm: alpha / population * math.sqrt(elements) * math.sqrt(sum(
            sum(weight * weight for weight in row["candidate_weights"]) for row in rows[arm][:generations])) for arm in ARMS}
        parameter_space[study] = {
            "generations": generations,
            "displacement_cosine": sums["dot"] / math.sqrt(sums["main"] * sums["reward_only"]),
            "coefficient_cumulative_cosine": coefficients["cumulative_cosine"],
            "displacement_norm": {arm: math.sqrt(sums[arm]) for arm in ARMS},
            "predicted_norm_from_coefficients": predicted,
            "norm_ratio": {arm: math.sqrt(sums[arm]) / predicted[arm] for arm in ARMS},
        }
        logging.info("%s parameter space: %s", study, parameter_space[study])
    properties = torch.cuda.get_device_properties(0) if args.device.startswith("cuda") else None
    recorded = experiment.get("environment", {})
    environment = {
        "python": platform.python_version(), "platform": platform.platform(), "torch": torch.__version__,
        "cuda_runtime": torch.version.cuda, "device": args.device,
        "gpu": properties.name if properties else None, "multiprocessors": properties.multi_processor_count if properties else None,
    }
    result = {
        "checked_at": datetime.now(timezone.utc).isoformat(),
        "scope": ("Re-applies recorded candidate_weights with the registered perturbation seeds to the pinned BF16 weights widened "
                  "to FP32, using FullWeightES.update. Weights only: it does not regenerate responses, rewards, novelty scores "
                  "or the embedding archive."),
        "model": {"id": config["model_id"], "revision": config["model_revision"], "elements": elements},
        "hyperparameters": {"seed": seed, "population": population, "sigma": sigma, "alpha": alpha, "novelty_weight": gamma},
        "environment": environment,
        "recorded_environment": recorded,
        "same_torch_and_gpu_as_recorded": (recorded.get("packages", {}).get("torch"), recorded.get("gpu")) == (
            environment["torch"], environment["gpu"]),
        "calibration_smoke_test": calibration_result,
        "comparisons": [dict(label=label, arm=arm, generation=generation, role=role, path=str(paths[key]), **comparisons[label])
                        for label, arm, generation, key, role in targets],
        "negative_controls": [
            dict(name=name, replayed_stream=stream, generation=generation, compared_with=str(paths[key]),
                 expected_identical=False, scope="all tensors", **controls[index])
            for index, (name, stream, generation, _, key) in enumerate(negatives)
        ] + [dict(name="one-ULP change to one initial element", replayed_stream="main", generation=pilot_end,
                  compared_with=str(paths[("main", pilot_end)]), expected_identical=False,
                  scope=f"{NUDGED_TENSOR} only; the other tensors equal the unperturbed main replay", **controls["nudged"])],
        "parameter_space": parameter_space,
        "seconds": time.perf_counter() - started,
    }
    atomic_json(args.output, result)
    logging.info(json.dumps({key: result[key] for key in ("comparisons", "negative_controls", "parameter_space")}, indent=1))


if __name__ == "__main__":
    main()
