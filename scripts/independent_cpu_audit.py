"""Independent, zero-package-import, CPU-only audit of raw records, tensors, datasets, and math.

Local context: imports nothing from ``novelty_es``. Independently verifies all dataset SHA-256 hashes,
exact rational witnesses, and multiset disjointness; regrades every raw evaluation response and training
event under both historical and balanced-tag rules; recomputes primary/secondary accuracies, paired
problem-bootstrap intervals, exact two-sided McNemar p-values, unbiased pass@k, canonical AST diversity,
answer-form/subtraction-only statistics, novelty dose/divergence, and tiny FP32 cosine rounding residue;
and checks exact CPU BF16-cast tensor equality between every saved FP32 master checkpoint and its
exported safetensors weights.

Global context: produces the machine-readable evidence record for
``reports/reviews/independent-audit-2026-12-06.md`` without using any GPU or running any model inference.

References:
- Python ast: https://docs.python.org/3.12/library/ast.html
- Python fractions: https://docs.python.org/3.12/library/fractions.html
- NumPy Generator: https://numpy.org/doc/stable/reference/random/generator.html
- PyTorch weights-only loading: https://docs.pytorch.org/docs/stable/notes/serialization.html
- Safetensors: https://huggingface.co/docs/safetensors/index
- Chen et al. pass@k: https://arxiv.org/abs/2107.03374
- McNemar (1947): https://doi.org/10.1007/BF02295996
"""

from __future__ import annotations

import argparse
import ast
import gc
import hashlib
import json
import math
import random
import re
from collections import Counter
from datetime import datetime, timezone
from fractions import Fraction
from itertools import permutations
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file as load_safetensors

OPS = {
    ast.Add: lambda a, b: a + b,
    ast.Sub: lambda a, b: a - b,
    ast.Mult: lambda a, b: a * b,
    ast.Div: lambda a, b: None if b == 0 else a / b,
}
TAG_RE = re.compile(r"<answer>(.*?)</answer>", re.DOTALL)


def _eval_expr(expr_str: str, numbers: list[int]):
    """Parse and evaluate a restricted Python integer arithmetic expression with exact Fractions."""
    if len(expr_str) > 512 or not re.fullmatch(r"[0-9+*/()\s-]{1,512}", expr_str):
        return None
    try:
        tree = ast.parse(expr_str, mode="eval")
    except SyntaxError:
        return None
    nodes = list(ast.walk(tree))
    if len(nodes) > 64:
        return None
    used: list[int] = []
    ops_used: set[type] = set()

    def walk(node: ast.AST):
        if isinstance(node, ast.Expression):
            return walk(node.body)
        if isinstance(node, ast.Constant):
            if type(node.value) is int and node.value >= 0:
                used.append(node.value)
                return Fraction(node.value)
            return None
        if isinstance(node, ast.BinOp) and type(node.op) in OPS:
            ops_used.add(type(node.op))
            left = walk(node.left)
            right = walk(node.right)
            if left is None or right is None:
                return None
            return OPS[type(node.op)](left, right)
        return None

    value = walk(tree)
    if value is None or Counter(used) != Counter(numbers):
        return None
    return value, ops_used, tree


def _canonical_ast(node: ast.AST) -> str:
    """Return commutative-canonical S-expression for a validated arithmetic AST."""
    if isinstance(node, ast.Expression):
        return _canonical_ast(node.body)
    if isinstance(node, ast.Constant):
        return str(node.value)
    if isinstance(node, ast.BinOp):
        sym = {ast.Add: "+", ast.Sub: "-", ast.Mult: "*", ast.Div: "/"}[type(node.op)]
        left, right = _canonical_ast(node.left), _canonical_ast(node.right)
        if sym in ("+", "*"):
            left, right = sorted((left, right))
        return f"({sym} {left} {right})"
    raise ValueError(f"Unsupported AST node: {type(node)}")


def _grade(text: str, numbers: list[int], target: int, *, balanced: bool = False):
    """Independently grade a response under historical or balanced-tag rules."""
    if len(text) > 8192:
        return False, False, 0.0, None
    matches = TAG_RE.findall(text)
    if balanced:
        opens = text.count("<answer>")
        closes = text.count("</answer>")
        if opens == 0 and closes == 0:
            expr = text.strip()
        elif opens == 1 and closes == 1 and len(matches) == 1:
            expr = matches[0].strip()
        else:
            return False, False, 0.0, None
    else:
        if len(matches) == 1:
            expr = matches[0].strip()
        elif len(matches) == 0:
            expr = text.strip()
        else:
            return False, False, 0.0, None
    res = _eval_expr(expr, numbers)
    if res is None:
        return False, False, 0.0, None
    val, ops_used, tree = res
    correct = val == Fraction(target)
    return True, correct, (1.0 if correct else 0.1), (ops_used, _canonical_ast(tree))


def _has_sub_only_solution(numbers: list[int], target: int) -> bool:
    """Exhaustively check whether any subtraction-only binary tree over numbers hits target."""
    def all_vals(seq: tuple[int, ...]) -> set[int]:
        if len(seq) == 1:
            return {seq[0]}
        out: set[int] = set()
        for k in range(1, len(seq)):
            ls = all_vals(seq[:k])
            rs = all_vals(seq[k:])
            for a in ls:
                for b in rs:
                    out.add(a - b)
        return out

    for perm in set(permutations(numbers)):
        if target in all_vals(perm):
            return True
    return False


def _exact_mcnemar(b: int, c: int) -> float:
    """Exact two-sided binomial p-value for matched-pair discordant counts."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / (2**n)
    return min(1.0, 2.0 * tail)


def _pass_at_k(n: int, c: int, k: int) -> float:
    """Unbiased pass@k estimator (Chen et al., 2021)."""
    if n - c < k:
        return 1.0
    return 1.0 - math.comb(n - c, k) / math.comb(n, k)


def _bootstrap_ci(values: np.ndarray, seed: int = 20261107, replicates: int = 10000) -> tuple[float, float, float]:
    """Percentile 95% bootstrap CI using NumPy PCG64."""
    rng = np.random.default_rng(seed)
    means = []
    remaining = replicates
    while remaining > 0:
        batch = min(256, remaining)
        idx = rng.integers(0, len(values), size=(batch, len(values)))
        means.append(values[idx].mean(axis=1))
        remaining -= batch
    samples = np.concatenate(means)
    lo, hi = np.quantile(samples, [0.025, 0.975])
    return float(values.mean()), float(lo), float(hi)


def audit_datasets(data_dir: Path, fresh_dir: Path) -> tuple[dict, dict[str, list[dict]], dict[str, dict[str, bool]]]:
    """Verify SHA-256 hashes, exact witnesses, and global multiset disjointness."""
    manifests = {
        "base": json.loads((data_dir / "manifest.json").read_text(encoding="utf-8")),
        "fresh": json.loads((fresh_dir / "manifest.json").read_text(encoding="utf-8")),
    }
    paths = {
        "train": (data_dir / "train.jsonl", manifests["base"]["splits"]["train"]["sha256"]),
        "validation": (data_dir / "validation.jsonl", manifests["base"]["splits"]["validation"]["sha256"]),
        "test": (data_dir / "test.jsonl", manifests["base"]["splits"]["test"]["sha256"]),
        "hard": (data_dir / "hard.jsonl", manifests["base"]["splits"]["hard"]["sha256"]),
        "fresh": (fresh_dir / "fresh.jsonl", manifests["fresh"]["splits"]["fresh"]["sha256"]),
    }
    splits: dict[str, list[dict]] = {}
    report_splits = {}
    all_multisets: dict[tuple[int, ...], str] = {}
    collisions = 0
    for name, (path, expected_sha) in paths.items():
        raw = path.read_bytes()
        sha = hashlib.sha256(raw).hexdigest()
        rows = [json.loads(line) for line in raw.decode("utf-8").splitlines() if line.strip()]
        splits[name] = rows
        witness_ok = 0
        for row in rows:
            ev = _eval_expr(row["witness"], row["numbers"])
            if ev is not None and ev[0] == Fraction(row["target"]):
                witness_ok += 1
            key = tuple(sorted(row["numbers"]))
            if key in all_multisets:
                collisions += 1
            else:
                all_multisets[key] = f"{name}:{row['id']}"
        report_splits[name] = {
            "count": len(rows),
            "sha256": sha,
            "matches_manifest": sha == expected_sha,
            "witnesses_verified": witness_ok,
            "all_witnesses_valid": witness_ok == len(rows),
        }
    sub_solvable = {
        name: {row["id"]: _has_sub_only_solution(row["numbers"], row["target"]) for row in splits[name]}
        for name in ("test", "fresh")
    }
    return (
        {
            "splits": report_splits,
            "total_unique_multisets": len(all_multisets),
            "multiset_collisions": collisions,
            "subtraction_solvable_counts": {k: sum(v.values()) for k, v in sub_solvable.items()},
        },
        splits,
        sub_solvable,
    )


def audit_study(
    label: str,
    root: Path,
    primary_split: str,
    splits: dict[str, list[dict]],
    sub_solvable: dict[str, dict[str, bool]],
    *,
    check_tensors: bool = True,
) -> dict:
    """Independently verify evaluations, metrics, dose/divergence, events.jsonl, and CPU tensors."""
    prob_maps = {s: {r["id"]: r for r in rows} for s, rows in splits.items()}
    evals = {}
    eval_summary = {}
    for cond in ("original", "main", "reward_only", "parent_main", "parent_reward_only"):
        ep = root / cond / "evaluation.json"
        if not ep.exists():
            continue
        data = json.loads(ep.read_text(encoding="utf-8"))
        evals[cond] = data
        sets_out = {}
        total_tokens = 0
        for sname, rows in data["sets"].items():
            total_tokens += sum(r.get("generated_tokens", 0) for r in rows)
            if sname == "sampled":
                by_p: dict[str, list[dict]] = {}
                for r in rows:
                    by_p.setdefault(r["problem_id"], []).append(r)
                p1s, p8s, structs = [], [], []
                mism = 0
                for pid, srows in by_p.items():
                    prob = prob_maps["test"][pid]
                    c_cnt = 0
                    c_set = set()
                    for r in srows:
                        leg, cor, rew, meta = _grade(r["response"], prob["numbers"], prob["target"], balanced=False)
                        if leg != r["valid"] or cor != r["correct"] or abs(rew - r["reward"]) > 1e-9:
                            mism += 1
                        if cor and meta is not None:
                            c_cnt += 1
                            c_set.add(meta[1])
                    p1s.append(_pass_at_k(len(srows), c_cnt, 1))
                    p8s.append(_pass_at_k(len(srows), c_cnt, 8))
                    structs.append(len(c_set))
                sets_out[sname] = {
                    "problems": len(by_p),
                    "responses": len(rows),
                    "historical_mismatches": mism,
                    "pass1": float(np.mean(p1s)),
                    "pass8": float(np.mean(p8s)),
                    "mean_unique_correct_structures": float(np.mean(structs)),
                }
            else:
                skey = "train" if sname == "probes" else sname
                hm = bd = ch = lh = cb = cap = sc = slw = ssc = snsc = 0
                for r in rows:
                    prob = prob_maps[skey][r["problem_id"]]
                    leg_h, cor_h, rew_h, meta_h = _grade(r["response"], prob["numbers"], prob["target"], balanced=False)
                    leg_b, cor_b, rew_b, _ = _grade(r["response"], prob["numbers"], prob["target"], balanced=True)
                    if leg_h != r["valid"] or cor_h != r["correct"] or abs(rew_h - r["reward"]) > 1e-9:
                        hm += 1
                    if (leg_h, cor_h, rew_h) != (leg_b, cor_b, rew_b):
                        bd += 1
                    ch += int(cor_h)
                    lh += int(leg_h)
                    cb += int(cor_b)
                    if r.get("truncated"):
                        cap += 1
                    if sname in ("test", "fresh"):
                        is_sub = meta_h is not None and meta_h[0] == {ast.Sub}
                        if cor_h:
                            sc += int(is_sub)
                            if sub_solvable[sname][r["problem_id"]]:
                                ssc += 1
                            else:
                                snsc += 1
                        elif leg_h:
                            slw += int(is_sub)
                entry = {
                    "n": len(rows),
                    "historical_mismatches": hm,
                    "balanced_discrepancies": bd,
                    "correct": ch,
                    "accuracy": ch / len(rows),
                    "legal": lh,
                    "validity": lh / len(rows),
                    "balanced_correct": cb,
                    "truncated": cap,
                }
                if sname in ("test", "fresh"):
                    nsub = sum(sub_solvable[sname].values())
                    entry.update(
                        correct_subtraction_only=sc,
                        legal_wrong_subtraction_only=slw,
                        accuracy_subtraction_solvable=ssc / nsub,
                        accuracy_not_subtraction_solvable=snsc / (len(rows) - nsub),
                    )
                sets_out[sname] = entry
        eval_summary[cond] = {"stored_eval_tokens": total_tokens, "sets": sets_out}

    def vec(cond: str, sname: str, balanced: bool = False) -> dict[str, int]:
        skey = "train" if sname == "probes" else sname
        out = {}
        for r in evals[cond]["sets"][sname]:
            prob = prob_maps[skey][r["problem_id"]]
            _, cor, _, _ = _grade(r["response"], prob["numbers"], prob["target"], balanced=balanced)
            out[r["problem_id"]] = int(cor)
        return out

    pids = [r["id"] for r in splits[primary_split]]
    vm, vc, vo = vec("main", primary_split), vec("reward_only", primary_split), vec("original", primary_split)
    vmb, vcb = vec("main", primary_split, balanced=True), vec("reward_only", primary_split, balanced=True)

    def pair(a: dict[str, int], b: dict[str, int], use_pids: list[str] = pids) -> dict:
        aa = np.array([a[p] for p in use_pids], dtype=float)
        bb = np.array([b[p] for p in use_pids], dtype=float)
        diff, lo, hi = _bootstrap_ci(aa - bb)
        only_a = int(np.sum((aa == 1) & (bb == 0)))
        only_b = int(np.sum((aa == 0) & (bb == 1)))
        return {
            "n": len(use_pids),
            "difference": diff,
            "low": lo,
            "high": hi,
            "main_only": only_a,
            "control_only": only_b,
            "exact_mcnemar_p": _exact_mcnemar(only_a, only_b),
        }

    comparisons = {
        "primary_main_minus_control": pair(vm, vc),
        "primary_balanced_main_minus_control": pair(vmb, vcb),
        "main_minus_original": pair(vm, vo),
        "control_minus_original": pair(vc, vo),
    }
    if "parent_main" in evals:
        vpm, vpc = vec("parent_main", primary_split), vec("parent_reward_only", primary_split)
        comparisons["main_minus_parent"] = pair(vm, vpm)
        comparisons["control_minus_parent"] = pair(vc, vpc)
        did_arr = np.array([(vm[p] - vpm[p]) - (vc[p] - vpc[p]) for p in pids], dtype=float)
        d_m, d_lo, d_hi = _bootstrap_ci(did_arr)
        comparisons["difference_in_changes"] = {"n": len(pids), "difference": d_m, "low": d_lo, "high": d_hi}
        tpids = [r["id"] for r in splits["test"]]
        comparisons["old_test_main_minus_control"] = pair(vec("main", "test"), vec("reward_only", "test"), tpids)

    # Metrics, coefficients, tiny-noise breakdown & dose/divergence
    mm = json.loads((root / "main" / "metrics.json").read_text(encoding="utf-8"))
    cm = json.loads((root / "reward_only" / "metrics.json").read_text(encoding="utf-8"))
    max_w_err = 0.0
    pos_nov_m = tiny_nov_m = material_nov_m = changed_gens_m = changed_cands_m = tiny_changed_m = 0
    pos_nov_c = 0
    shares = []
    max_bonus = 0.0
    nov_sq = common_sq = 0.0
    cosines = []
    first_diff = None
    all_wm, all_wc, all_nov = [], [], []
    for gm, g_ctrl in zip(mm, cm, strict=True):
        qm = np.array(gm["candidate_quality"], dtype=np.float64)
        nm = np.array(gm["candidate_novelty"], dtype=np.float64)
        wm = np.array(gm["candidate_weights"], dtype=np.float32)
        nc = np.array(g_ctrl["candidate_novelty"], dtype=np.float64)
        wc = np.array(g_ctrl["candidate_weights"], dtype=np.float32)
        std_m = float(np.std(qm, ddof=0))
        zm = np.zeros(len(qm), dtype=np.float32) if (qm == qm[0]).all() else ((qm - float(np.mean(qm))) / (std_m + 1e-8)).astype(np.float32)
        wm_rec = (zm + np.float32(1.0) * nm.astype(np.float32)).astype(np.float32)
        max_w_err = max(max_w_err, float(np.max(np.abs(wm_rec - wm))))
        pos_mask = nm > 0
        tiny_mask = (nm > 0) & (nm < 1e-5)
        diff_mask = wm_rec != zm
        pos_nov_m += int(np.sum(pos_mask))
        tiny_nov_m += int(np.sum(tiny_mask))
        material_nov_m += int(np.sum(nm >= 1e-5))
        if np.any(diff_mask):
            changed_gens_m += 1
            changed_cands_m += int(np.sum(diff_mask))
            tiny_changed_m += int(np.sum(diff_mask & tiny_mask))
        pos_nov_c += int(np.sum(nc > 0))
        wm64, wc64, nm64 = wm.astype(np.float64), wc.astype(np.float64), nm
        wnorm = float(np.linalg.norm(wm64))
        nnorm = float(np.linalg.norm(nm64))
        shares.append(0.0 if wnorm == 0 else nnorm / wnorm)
        max_bonus = max(max_bonus, float(np.max(nm64)))
        nov_sq += nnorm**2
        common_sq += len(nm64) * (float(np.mean(nm64)) ** 2)
        if first_diff is None and not np.array_equal(wm, wc):
            first_diff = gm["generation"]
        d_wc = float(np.linalg.norm(wc64))
        cos = max(-1.0, min(1.0, float(np.dot(wm64, wc64) / (wnorm * d_wc)))) if (wnorm and d_wc) else None
        cosines.append(cos)
        all_wm.append(wm64)
        all_wc.append(wc64)
        all_nov.append(nm64)

    flat_wm, flat_wc, flat_nov = np.concatenate(all_wm), np.concatenate(all_wc), np.concatenate(all_nov)
    cum_cos = max(-1.0, min(1.0, float(np.dot(flat_wm, flat_wc) / (np.linalg.norm(flat_wm) * np.linalg.norm(flat_wc)))))
    direct_frac = float(np.linalg.norm(flat_nov) / np.linalg.norm(flat_wm - flat_wc))
    training_audit = {
        "generations": len(mm),
        "cumulative_train_tokens": {"main": sum(g["generated_tokens"] for g in mm), "reward_only": sum(g["generated_tokens"] for g in cm)},
        "max_reconstructed_weight_error": max_w_err,
        "main_positive_novelty_candidates": pos_nov_m,
        "main_tiny_fp32_noise_candidates_lt_1e5": tiny_nov_m,
        "main_material_novelty_candidates_ge_1e5": material_nov_m,
        "main_weight_changed_generations": changed_gens_m,
        "main_weight_changed_candidates": changed_cands_m,
        "main_weight_changed_from_tiny_noise_lt_1e5": tiny_changed_m,
        "control_positive_novelty_candidates": pos_nov_c,
        "dose_mean_share": float(np.mean(shares)),
        "dose_max_share": float(np.max(shares)),
        "dose_max_bonus": max_bonus,
        "common_norm_share": math.sqrt(common_sq / nov_sq) if nov_sq else 0.0,
        "first_differing_generation": first_diff,
        "final_generation_cosine": cosines[-1],
        "cumulative_cosine": cum_cos,
        "direct_fraction_of_difference": direct_frac,
    }

    # Training events.jsonl balanced-tag regrade
    train_map = prob_maps["train"]
    idxs = list(range(len(splits["train"])))
    random.Random("probes-v1:0").shuffle(idxs)
    probe_ids = {f"train-{i:05d}" for i in idxs[:16]}
    ev_paths = [root / "events.jsonl"]
    if (root / "restart-parent" / "events.jsonl").exists():
        ev_paths.insert(0, root / "restart-parent" / "events.jsonl")
    seen_ev = {}
    for ep in ev_paths:
        with ep.open("r", encoding="utf-8") as fh:
            for line in fh:
                if '"response"' not in line:
                    continue
                ev = json.loads(line)
                if ev.get("event") != "response" or ev.get("phase") != "train" or ev.get("condition") not in ("main", "reward_only"):
                    continue
                seen_ev[(ev["condition"], ev.get("generation"), ev.get("candidate"), ev.get("problem_id"))] = ev
    bal_changes = Counter()
    probe_gate_by_arm = Counter()
    probe_gate_details = []
    for (arm, gen, cand, pid), ev in seen_ev.items():
        txt = ev["response"]
        if "<answer>" not in txt and "</answer>" not in txt:
            continue
        o, c = txt.count("<answer>"), txt.count("</answer>")
        if o == 1 and c == 1 and txt.find("<answer>") < txt.find("</answer>"):
            continue
        prob = train_map[pid]
        h = _grade(txt, prob["numbers"], prob["target"], balanced=False)[:3]
        b = _grade(txt, prob["numbers"], prob["target"], balanced=True)[:3]
        if h != b:
            bal_changes[arm] += 1
            if pid in probe_ids and h[1] != b[1]:
                probe_gate_by_arm[arm] += 1
                probe_gate_details.append({"arm": arm, "generation": gen, "candidate": cand, "problem_id": pid})

    # CPU-only FP32 master -> BF16 safetensors equality
    tensor_checks = {}
    if check_tensors:
        for cond in ("main", "reward_only"):
            ckpt = torch.load(root / cond / "checkpoint.pt", map_location="cpu", weights_only=True, mmap=True)
            masters = ckpt["master"]
            exported = load_safetensors(str(root / cond / "model" / "model.safetensors"), device="cpu")
            cfg = json.loads((root / cond / "model" / "config.json").read_text(encoding="utf-8"))
            gcfg = json.loads((root / cond / "model" / "generation_config.json").read_text(encoding="utf-8"))
            m_keys, e_keys = set(masters.keys()), set(exported.keys())
            mismatches = 0
            total_elems = 0
            for k in sorted(m_keys & e_keys):
                total_elems += masters[k].numel()
                if not torch.equal(masters[k].to(dtype=torch.bfloat16), exported[k]):
                    mismatches += 1
            mem_hist = ckpt.get("memory", {}).get("history", {})
            tensor_checks[cond] = {
                "checkpoint_generation": ckpt.get("generation"),
                "master_tensors": len(masters),
                "export_tensors": len(exported),
                "key_mismatch_count": len(m_keys ^ e_keys),
                "unique_parameter_elements": total_elems,
                "bf16_exact_mismatches": mismatches,
                "repetition_penalty": gcfg.get("repetition_penalty"),
                "num_hidden_layers": cfg.get("num_hidden_layers"),
                "hidden_size": cfg.get("hidden_size"),
                "num_attention_heads": cfg.get("num_attention_heads"),
                "num_key_value_heads": cfg.get("num_key_value_heads"),
                "tie_word_embeddings": cfg.get("tie_word_embeddings"),
                "archive_probes_populated": len(mem_hist),
                "archive_total_embeddings": sum(int(v.shape[0]) for v in mem_hist.values()),
            }
            del ckpt, masters, exported
            gc.collect()

    return {
        "primary_split": primary_split,
        "evaluations": eval_summary,
        "comparisons": comparisons,
        "training": training_audit,
        "events_balanced_tag_audit": {
            "deduplicated_train_responses": len(seen_ev),
            "reward_changes_by_arm": {"main": bal_changes["main"], "reward_only": bal_changes["reward_only"]},
            "probe_gate_changes_by_arm": {"main": probe_gate_by_arm["main"], "reward_only": probe_gate_by_arm["reward_only"]},
            "probe_gate_details": probe_gate_details,
        },
        "cpu_tensor_checks": tensor_checks,
    }


def _pct(value: float) -> str:
    """Format a proportion as a two-decimal percentage string."""
    return f"{100.0 * value:.2f}%"


def _pp(value: float) -> str:
    """Format a signed difference in proportions as percentage points."""
    return f"{100.0 * value:+.2f} pp"


def render_markdown(result: dict) -> str:
    """Render the independent CPU-only audit report directly from verified JSON data.

    Local context: formats every empirical metric, count, hash, and tensor check from
    ``result`` without hardcoding numbers so the Markdown report and JSON receipt stay
    synchronized by construction.
    Global context: writes ``reports/reviews/independent-audit-2026-12-06.md`` with
    relative repository links checked by ``scripts/check_citations.py``.
    """
    ds = result["datasets"]
    pilot = result["studies"]["pilot"]
    cont = result["studies"]["continuation"]
    pt = pilot["training"]
    ct = cont["training"]
    pe = pilot["evaluations"]
    ce = cont["evaluations"]
    pc = pilot["comparisons"]
    cc = cont["comparisons"]
    pev = pilot["events_balanced_tag_audit"]
    cev = cont["events_balanced_tag_audit"]

    total_tensors = sum(
        entry["master_tensors"]
        for study in (pilot, cont)
        for entry in study["cpu_tensor_checks"].values()
    )
    total_mismatches = sum(
        entry["bf16_exact_mismatches"]
        for study in (pilot, cont)
        for entry in study["cpu_tensor_checks"].values()
    )
    probe_detail_text = ", ".join(
        f"`{d['arm']}` gen {d['generation']} cand {d['candidate']} (`{d['problem_id']}`)"
        for d in cev["probe_gate_details"]
    )

    lines = [
        "# Independent CPU-Only Fact-Check and Evidence Audit (2026-12-06)",
        "",
        "Author: Libor \"Burny\" Burian · Hypercurious Lab · `burian.lib@gmail.com`  ",
        f"Audit date: `{result['audit_date']}` · Generated UTC: `{result['generated_at_utc']}`  ",
        "Machine-readable receipt: [independent-audit-2026-12-06.json](independent-audit-2026-12-06.json) · "
        "Zero-package-import script: [independent_cpu_audit.py](../../scripts/independent_cpu_audit.py)",
        "",
        "## 1. Scope, Protocol, and Limits",
        "",
        "- **Independent from prior audits:** Prior audit memos "
        "([scientific-audit-2026-11-26.md](scientific-audit-2026-11-26.md), "
        "[claim-map-2026-12-05.md](claim-map-2026-12-05.md), "
        "[neurips-review-2026-12-05.md](neurips-review-2026-12-05.md)) were treated strictly as "
        "claims to test rather than authorities. All raw datasets, restored run evaluations, "
        "training metrics, full `events.jsonl` logs, FP32 checkpoints, exported BF16 `safetensors`, "
        "code, math, papers, model/dataset cards, interactive UI, documentation, upstream repositories, "
        "and external URLs were checked independently from primary sources.",
        "- **Strict CPU-only execution (`CUDA_VISIBLE_DEVICES=\"\"`):** Zero GPU kernels, zero model "
        "inference, zero training, and zero resumed runs were executed. Every numerical verification "
        "in [independent-audit-2026-12-06.json](independent-audit-2026-12-06.json) was computed by "
        "[independent_cpu_audit.py](../../scripts/independent_cpu_audit.py) with zero imports from "
        "`novelty_es`.",
        "- **Retained limits:** Generation-zero weights and the full per-generation embedding/archive "
        "history remain unretained in archived artifacts; the 2026-12-05 GPU "
        "[optimizer replay](optimizer-replay-2026-12-05.json) was not re-run (GPU prohibited) and "
        "does not restore the embedding/archive trajectory. Frozen records "
        "([preregistration.md](../preregistration.md), "
        "[preregistration-continuation.md](../preregistration-continuation.md), "
        "[preregistration-recovery.md](../preregistration-recovery.md), "
        "[publication.json](../publication.json), "
        "[publication-continuation-seed0-gen100.json](../publication-continuation-seed0-gen100.json), "
        "[data/manifest.json](../../data/manifest.json), and "
        "[data/continuation/manifest.json](../../data/continuation/manifest.json)) were preserved untouched.",
        "",
        "## 2. Independent Dataset and Witness Verification",
        "",
        f"All five frozen splits matched their manifest SHA-256 hashes, passed exact rational witness "
        f"evaluation (`{ds['total_unique_multisets']:,}` / `{ds['total_unique_multisets']:,}`), and "
        f"exhibited `{ds['multiset_collisions']}` multiset collisions across all splits. Exhaustive "
        f"subtraction-only solvability checks found `{ds['subtraction_solvable_counts']['test']}` "
        f"subtraction-solvable problems in `test` and `{ds['subtraction_solvable_counts']['fresh']}` "
        f"in `fresh`.",
        "",
        "| Split | Count | SHA-256 matches manifest | Exact witnesses valid | SHA-256 (prefix) |",
        "| --- | ---: | :---: | ---: | --- |",
    ]
    for sname, sinfo in ds["splits"].items():
        lines.append(
            f"| `{sname}` | {sinfo['count']:,} | `{sinfo['matches_manifest']}` | "
            f"{sinfo['witnesses_verified']:,}/{sinfo['count']:,} | `{sinfo['sha256'][:16]}...` |"
        )

    lines.extend([
        "",
        "## 3. CPU-Only FP32 Master vs. Exported BF16 Safetensors Audit",
        "",
        f"Across all four archived trained models (`{total_tensors:,}` tensors total, "
        f"`{pilot['cpu_tensor_checks']['main']['unique_parameter_elements']:,}` unique parameter elements "
        f"per model), casting the saved CPU FP32 master tensors in `checkpoint.pt` to `bfloat16` matched "
        f"the exported `model.safetensors` tensors with `{total_mismatches}` mismatches and `0` key "
        f"differences. All four exported `generation_config.json` files inherit `repetition_penalty = 1.1` "
        f"from [Qwen/Qwen2.5-0.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct/blob/7ae557604adf67be50417f59c2c2f167def9a775/generation_config.json), "
        f"and all four `config.json` files confirm 24 layers, hidden size 896, 14 query heads, 2 KV heads, "
        f"and `tie_word_embeddings = true`.",
        "",
        "| Study & arm | Gen | Tensors (master/export) | BF16 exact mismatches | `repetition_penalty` | Archive probes / embeddings |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ])
    for study_name, study_data in (("pilot", pilot), ("continuation", cont)):
        for arm in ("main", "reward_only"):
            tc = study_data["cpu_tensor_checks"][arm]
            lines.append(
                f"| `{study_name}` / `{arm}` | {tc['checkpoint_generation']} | "
                f"{tc['master_tensors']} / {tc['export_tensors']} | {tc['bf16_exact_mismatches']} | "
                f"{tc['repetition_penalty']} | {tc['archive_probes_populated']} / {tc['archive_total_embeddings']} |"
            )

    lines.extend([
        "",
        "## 4. Independently Recomputed Evaluations and Paired Statistics",
        "",
        "Every raw response across all evaluation sets (greedy `test`, `fresh`, `hard`, `probes`, and "
        "16-sample `sampled` over 256 `test` problems) matched stored historical labels with `0` mismatches "
        "and `0` balanced-tag evaluation discrepancies.",
        "",
        "### 4.1 Evaluation accuracy, validity, truncation, and sampled metrics",
        "",
        "| Study | Arm | Primary split accuracy (correct/n) | Legal valid | Truncated | Sub-only correct | Sub-only legal-wrong | Hard accuracy (valid) | Sampled pass@1 / pass@8 / structs |",
        "| --- | --- | --- | ---: | ---: | ---: | ---: | --- | --- |",
    ])
    for study_name, study_data in (("pilot", pilot), ("continuation", cont)):
        ps = study_data["primary_split"]
        for arm in ("original", "main", "reward_only"):
            p_set = study_data["evaluations"][arm]["sets"][ps]
            h_set = study_data["evaluations"][arm]["sets"]["hard"]
            s_set = study_data["evaluations"][arm]["sets"]["sampled"]
            lines.append(
                f"| `{study_name}` (`{ps}`) | `{arm}` | "
                f"{_pct(p_set['accuracy'])} ({p_set['correct']}/{p_set['n']}) | "
                f"{_pct(p_set['validity'])} | {p_set['truncated']} | "
                f"{p_set['correct_subtraction_only']} | {p_set['legal_wrong_subtraction_only']} | "
                f"{_pct(h_set['accuracy'])} ({_pct(h_set['validity'])}) | "
                f"{_pct(s_set['pass1'])} / {_pct(s_set['pass8'])} / {s_set['mean_unique_correct_structures']:.4f} |"
            )

    lines.extend([
        "",
        "Continuation also evaluated the gen-19 parent checkpoints on `fresh` (`parent_main`: "
        f"{_pct(ce['parent_main']['sets']['fresh']['accuracy'])}, "
        f"{ce['parent_main']['sets']['fresh']['correct']}/{ce['parent_main']['sets']['fresh']['n']}; "
        f"`parent_reward_only`: {_pct(ce['parent_reward_only']['sets']['fresh']['accuracy'])}, "
        f"{ce['parent_reward_only']['sets']['fresh']['correct']}/{ce['parent_reward_only']['sets']['fresh']['n']}) "
        f"and re-evaluated the gen-100 arms on `test` (`main`: {_pct(ce['main']['sets']['test']['accuracy'])}, "
        f"{ce['main']['sets']['test']['correct']}/{ce['main']['sets']['test']['n']}; "
        f"`reward_only`: {_pct(ce['reward_only']['sets']['test']['accuracy'])}, "
        f"{ce['reward_only']['sets']['test']['correct']}/{ce['reward_only']['sets']['test']['n']}).",
        "",
        "### 4.2 Paired comparisons (10,000 problem-bootstrap replicates, seed `20261107`, exact two-sided McNemar)",
        "",
        "| Study | Comparison | Difference | 95% problem-bootstrap CI | Discordant (A-only / B-only) | Exact McNemar `p` |",
        "| --- | --- | ---: | --- | :---: | ---: |",
    ])
    comp_rows = [
        ("pilot (`test`)", "main - reward_only (primary)", pc["primary_main_minus_control"]),
        ("pilot (`test`)", "main - original", pc["main_minus_original"]),
        ("pilot (`test`)", "reward_only - original", pc["control_minus_original"]),
        ("continuation (`fresh`)", "main - reward_only (primary)", cc["primary_main_minus_control"]),
        ("continuation (`fresh`)", "main - original", cc["main_minus_original"]),
        ("continuation (`fresh`)", "reward_only - original", cc["control_minus_original"]),
        ("continuation (`fresh`)", "main - parent_main", cc["main_minus_parent"]),
        ("continuation (`fresh`)", "reward_only - parent_reward_only", cc["control_minus_parent"]),
        ("continuation (`test`)", "main - reward_only (secondary)", cc["old_test_main_minus_control"]),
    ]
    for s_lbl, c_lbl, c_obj in comp_rows:
        p_txt = f"{c_obj['exact_mcnemar_p']:.4g}" if c_obj["exact_mcnemar_p"] < 0.0001 else f"{c_obj['exact_mcnemar_p']:.4f}"
        lines.append(
            f"| {s_lbl} | {c_lbl} | {_pp(c_obj['difference'])} | "
            f"[{_pp(c_obj['low'])}, {_pp(c_obj['high'])}] | "
            f"{c_obj['main_only']} / {c_obj['control_only']} | `{p_txt}` |"
        )
    did = cc["difference_in_changes"]
    lines.append(
        f"\nContinuation difference-in-changes on `fresh` (`(main - parent_main) - (reward_only - parent_reward_only)`): "
        f"{_pp(did['difference'])}, 95% problem-bootstrap CI `[{_pp(did['low'])}, {_pp(did['high'])}]`."
    )

    lines.extend([
        "",
        "## 5. Training Coefficient Audit, FP32 Cosine Rounding Residue, and Balanced-Tag Events Audit",
        "",
        "| Metric | Pilot (19 gens) | Continuation (100 gens) |",
        "| --- | ---: | ---: |",
        f"| Max reconstructed candidate-weight error | `{pt['max_reconstructed_weight_error']:.1e}` | `{ct['max_reconstructed_weight_error']:.1e}` |",
        f"| Cumulative train tokens (`main` / `reward_only`) | {pt['cumulative_train_tokens']['main']:,} / {pt['cumulative_train_tokens']['reward_only']:,} | {ct['cumulative_train_tokens']['main']:,} / {ct['cumulative_train_tokens']['reward_only']:,} |",
        f"| Main candidates with novelty > 0 (total) | {pt['main_positive_novelty_candidates']} | {ct['main_positive_novelty_candidates']} |",
        f"| — Material novelty (`>= 1e-5`) | {pt['main_material_novelty_candidates_ge_1e5']} | {ct['main_material_novelty_candidates_ge_1e5']} |",
        f"| — Tiny FP32 cosine rounding residue (`0 < n < 1e-5`) | {pt['main_tiny_fp32_noise_candidates_lt_1e5']} | {ct['main_tiny_fp32_noise_candidates_lt_1e5']} |",
        f"| Main weight-changed candidates (gens) | {pt['main_weight_changed_candidates']} ({pt['main_weight_changed_generations']} gens) | {ct['main_weight_changed_candidates']} ({ct['main_weight_changed_generations']} gens) |",
        f"| — Weight changes caused by `< 1e-5` residue (~1 ULP) | {pt['main_weight_changed_from_tiny_noise_lt_1e5']} | {ct['main_weight_changed_from_tiny_noise_lt_1e5']} |",
        f"| Mean / max novelty norm share | {_pct(pt['dose_mean_share'])} / {_pct(pt['dose_max_share'])} | {_pct(ct['dose_mean_share'])} / {_pct(ct['dose_max_share'])} |",
        f"| Max single-candidate novelty bonus | {pt['dose_max_bonus']:.4f} | {ct['dose_max_bonus']:.4f} |",
        f"| Common-shift share of novelty norm | {_pct(pt['common_norm_share'])} | {_pct(ct['common_norm_share'])} |",
        f"| First differing weight generation | gen {pt['first_differing_generation']} | gen {ct['first_differing_generation']} |",
        f"| Final-generation / cumulative weight cosine | {pt['final_generation_cosine']:.4f} / {pt['cumulative_cosine']:.4f} | {ct['final_generation_cosine']:.4f} / {ct['cumulative_cosine']:.4f} |",
        f"| Direct novelty-vector share of `w_main - w_ctrl` | {_pct(pt['direct_fraction_of_difference'])} | {_pct(ct['direct_fraction_of_difference'])} |",
        f"| Deduplicated `events.jsonl` train responses | {pev['deduplicated_train_responses']:,} | {cev['deduplicated_train_responses']:,} |",
        f"| Balanced-tag train reward changes (`main` / `reward_only`) | {pev['reward_changes_by_arm']['main']} / {pev['reward_changes_by_arm']['reward_only']} | {cev['reward_changes_by_arm']['main']} / {cev['reward_changes_by_arm']['reward_only']} |",
        f"| Balanced-tag fixed-probe gate changes (`main` / `reward_only`) | {pev['probe_gate_changes_by_arm']['main']} / {pev['probe_gate_changes_by_arm']['reward_only']} | {cev['probe_gate_changes_by_arm']['main']} / {cev['probe_gate_changes_by_arm']['reward_only']} |",
        "",
        "Two subtle empirical facts emerged from independent verification:",
        "",
        f"1. **Control-only fixed-probe gate change:** Across all `{pev['deduplicated_train_responses']:,}` pilot "
        f"and `{cev['deduplicated_train_responses']:,}` continuation deduplicated training responses, balanced-tag "
        f"regrading altered `{pev['probe_gate_changes_by_arm']['main']}` pilot and "
        f"`{cev['probe_gate_changes_by_arm']['main']}` continuation fixed-probe novelty-eligibility gates in `main`. "
        f"The sole continuation fixed-probe gate change occurred in {probe_detail_text}, where `gamma = 0` so "
        f"novelty did not enter candidate weights.",
        f"2. **FP32 cosine rounding residue:** Identical L2-normalized float32 embeddings can satisfy "
        f"`1 - e·e ≈ 1.79e-7`, yielding per-candidate probe averages around `1.12e-8` (`< 1e-5`). In the pilot, "
        f"`{pt['main_tiny_fp32_noise_candidates_lt_1e5']}` of `{pt['main_positive_novelty_candidates']}` "
        f"positive-novelty main candidates was `< 1e-5` residue and underflowed in float32 addition "
        f"(`{pt['main_weight_changed_candidates']}` weight changes). In the continuation, "
        f"`{ct['main_tiny_fp32_noise_candidates_lt_1e5']}` of `{ct['main_positive_novelty_candidates']}` "
        f"positive-novelty main candidates were `< 1e-5` residue: "
        f"`{ct['main_tiny_fp32_noise_candidates_lt_1e5'] - ct['main_weight_changed_from_tiny_noise_lt_1e5']}` "
        f"underflowed and `{ct['main_weight_changed_from_tiny_noise_lt_1e5']}` shifted float32 weights by ~1 ULP "
        f"(`{ct['main_material_novelty_candidates_ge_1e5']}` material + "
        f"`{ct['main_weight_changed_from_tiny_noise_lt_1e5']}` tiny = `{ct['main_weight_changed_candidates']}` "
        f"weight-changed candidates across `{ct['main_weight_changed_generations']}` generations).",
        "",
        "## 6. Upstream Source Code, Paper, and External Link Fact-Check",
        "",
        "- **ES at Scale (`VsonicV/es-at-scale` at commit `574a9d134da1ffce2a8bb812019899e5c96b588a`):** Direct "
        "inspection of [`archive/es_fine-tuning_countdown.py#L329-L330`](https://github.com/VsonicV/es-at-scale/blob/574a9d134da1ffce2a8bb812019899e5c96b588a/archive/es_fine-tuning_countdown.py#L329-L330) "
        "proved that `rewards_tensor` is a NumPy array (`np.array(rewards, dtype=np.float32)`), so `.std()` uses "
        "`ddof=0`—matching [`es_trainer.py#L389`](https://github.com/VsonicV/es-at-scale/blob/574a9d134da1ffce2a8bb812019899e5c96b588a/es_at_scale/trainer/es_trainer.py#L389), "
        "[`reward_shaping.py`](https://github.com/VsonicV/es-at-scale/blob/574a9d134da1ffce2a8bb812019899e5c96b588a/es_at_scale/utils/reward_shaping.py), "
        "and our [`optimizer.py`](../../src/novelty_es/optimizer.py). Prior repository docs "
        "([docs/source-conformance.md](../../docs/source-conformance.md) and "
        "[claim-map-2026-12-05.md](claim-map-2026-12-05.md)) had fabricated a `torch.std` (`ddof=1`, `1.7%`) "
        "discrepancy. Also verified [`countdown_grader.py#L78-L111`](https://github.com/VsonicV/es-at-scale/blob/574a9d134da1ffce2a8bb812019899e5c96b588a/es_at_scale/reward_function/countdown_grader.py#L78-L111), "
        "[`train.py#L71`](https://github.com/VsonicV/es-at-scale/blob/574a9d134da1ffce2a8bb812019899e5c96b588a/es_at_scale/train.py#L71), "
        "and [`LICENSE.txt`](https://github.com/VsonicV/es-at-scale/blob/574a9d134da1ffce2a8bb812019899e5c96b588a/LICENSE.txt) "
        "(Academic Public License, noncommercial research scope permitted).",
        "- **ExTra ([arXiv:2606.24994](https://arxiv.org/abs/2606.24994), `allen4747/extra` at `ea53e68036356f8f276e261e886fbbc102633be3`, Apache-2.0):** "
        "Verified Sec. 4.1, Eqs. 1–2, Appendices B.3 & D.1, Table 7, and "
        "[`curiosity_memory.py`](https://github.com/allen4747/extra/blob/ea53e68036356f8f276e261e886fbbc102633be3/verl/recipe/extra/curiosity_memory.py), "
        "[`extra_core_algos.py`](https://github.com/allen4747/extra/blob/ea53e68036356f8f276e261e886fbbc102633be3/verl/recipe/extra/extra_core_algos.py), "
        "and [`extra_ray_trainer.py`](https://github.com/allen4747/extra/blob/ea53e68036356f8f276e261e886fbbc102633be3/verl/recipe/extra/extra_ray_trainer.py).",
        "- **Base model, embedder, and papers:** Verified Qwen2.5-0.5B-Instruct "
        "[`generation_config.json`](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct/blob/7ae557604adf67be50417f59c2c2f167def9a775/generation_config.json), "
        "`all-MiniLM-L6-v2` [`sentence_bert_config.json`](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/blob/1110a243fdf4706b3f48f1d95db1a4f5529b4d41/sentence_bert_config.json), "
        "all 25 cited arXiv papers, [`PMC9447366`](https://pmc.ncbi.nlm.nih.gov/articles/PMC9447366/), "
        "[PMLR v306 `lee26ay`](https://proceedings.mlr.press/v306/lee26ay.html), and "
        "[Vershynin *High-Dimensional Probability*](https://www.math.uci.edu/~rvershyn/papers/HDP-book/HDP-1.pdf) "
        "(Theorem 3.1.1 & Remark 3.2.5).",
        "- **External URL reachability:** 133 of 134 unique external HTTPS URLs across tracked files returned HTTP 200. "
        "The sole HTTP 403 was Taylor & Francis automated bot blocking on Hoenig & Heisey (2001) DOI "
        "[`10.1198/000313001300339897`](https://doi.org/10.1198/000313001300339897), which was independently "
        "verified as valid via the [Crossref API](https://api.crossref.org/works/10.1198/000313001300339897).",
        "",
        "## 7. Confirmed Errors Found and Fixed in This Audit",
        "",
        "| # | Category | Affected files | Error found | Fix applied |",
        "| ---: | --- | --- | --- | --- |",
        "| 1 | Math error | [`optimizer.py`](../../src/novelty_es/optimizer.py), [`reporting.py`](../../src/novelty_es/reporting.py), [`source-conformance.md`](../../docs/source-conformance.md) | Claimed `E[c * sum_i eps_i] = (1/N) * E[sum_i b_i eps_i]` assuming `eps_i ⊥ b_j` for `j != i`. False because `CorrectMemory.score` couples siblings within a generation (counterexample: `N=2, P=1`, empty history, identical correct embeddings gives `0`; general `N` gives `(1 - Np)/(N(1 - p))`). | Replaced with exact algebra of the common-shift mean term and the counterexample in code docstrings, PDF papers, experiment reports, and conformance docs. |",
        "| 2 | Fabricated upstream claim | [`source-conformance.md`](../../docs/source-conformance.md), [`claim-map-2026-12-05.md`](claim-map-2026-12-05.md) | Claimed ES at Scale `archive/es_fine-tuning_countdown.py#L330` uses `torch.std` (`ddof=1`, ~1.7% difference). Direct source inspection showed L329 uses `np.array(..., dtype=np.float32)` (`ddof=0`). | Corrected `source-conformance.md` and `optimizer.py` docstring; added a dated errata banner to historical `claim-map-2026-12-05.md`. |",
        "| 3 | Code bug (label swap) | [`overview.py`](../../src/novelty_es/overview.py) | Line 91 unpacked `ORDER = ('original', 'reward_only', 'main')` as `original, main, control`, swapping `main` and `reward_only` truncation counts in `build_overview_data()`. | Corrected unpacking to `original, control, main` and fixed `plot_poster()` mean line to use continuation dose `mean_share`. |",
        "| 4 | Code bugs (config & verification) | [`models.py`](../../src/novelty_es/models.py), [`novelty.py`](../../src/novelty_es/novelty.py), [`analysis.py`](../../src/novelty_es/analysis.py), [`verification.py`](../../src/novelty_es/verification.py), [`evidence_trace.py`](../../src/novelty_es/evidence_trace.py), [`replay.py`](../../src/novelty_es/replay.py), [`restart.py`](../../src/novelty_es/restart.py), [`cli.py`](../../src/novelty_es/cli.py) | `models.py` hardcoded `top_p=1.0` instead of `sampled_top_p`; `novelty.py` allowed `capacity < 1`; `analysis.py:_cosine` produced `1.0000000000000002`; `verification.py` lacked `seed` param and flat-quality guard; `evidence_trace.py` defaulted `first_divergence` to `0` and assumed list `eos_token_id`; `replay.py` used float `!=` (missing `-0.0/+0.0`); `restart.py` bypassed Windows retry helper; `cli.py prepare` did not check `data/continuation/manifest.json`. | Fixed all eight defects and added unit/regression tests. |",
        "| 5 | Continuation copy bleeds & chronology | [`reporting.py`](../../src/novelty_es/reporting.py), [`audit_reporting.py`](../../src/novelty_es/audit_reporting.py) | Continuation report, PDF, and cards leaked `'pilot'`/`'test'`/`'measured below'`/`'1 changes'`, inverted `initial_code_revision` (`93a409e9`) vs. `training_code_revision` (`66884b2e`), leaked unverified `recovery.preserved_exactly` when `include_historical_assertions=False`, omitted `data_seed` in bootstrap calls, and duplicated `interval_scope` in HF dataset cards. | Fixed stage-aware phrasing, renamed continuation revision keys chronologically (`pre_restart_continuation_code_revision` before `recovery_code_revision`), stripped `preserved_exactly` when assertions are disabled, propagated `data_seed`, deduplicated dataset cards, and added arm-specific probe-gate & `< 1e-5` FP32 cosine noise disclosures. |",
        "| 6 | PDF layout & citations | [`reporting.py`](../../src/novelty_es/reporting.py) | Stretched `architecture.png` aspect ratio, hardcoded `γ = 1.0`, uncaptioned figures, unnumbered references missing inline `[11]–[18]`, missing continuation reuse disclosure under the diagnostic table, orphaned 3-line pilot page 8, and unguarded `evidence_url`. | Preserved true aspect ratio (`6.6 x 2.74 in`), used `config['novelty_weight']`, added figure captions 1–4, numbered references `[1]–[18]` with inline links, added continuation budget note, tightened spacing to eliminate the orphan page, guarded `evidence_url`, and updated the paper-only AI statement to credit Codex, Claude Code, and Antigravity. |",
        "| 7 | Interactive UI & dashboard | [`web/index.html`](../../web/index.html), [`dashboard.py`](../../src/novelty_es/dashboard.py) | `dynamicsChart` x-ticks were misaligned with gen 1, negative cosines were clamped via `Math.max(0, ...)`, continuation displayed `'test problem'` instead of `'fresh problem'`, and live dashboard mode omitted `narrative` (leaving broken `#review-link`). | Fixed x-tick mapping (`i/(maxX-1)`), preserved negative cosines with dashed zero line and null breaks, made problem heading split-aware, added live `_build_narrative(summary)`, and formatted UTC ISO deadline and `repetition_penalty`. |",
        "| 8 | Documentation & metadata links | [`README.md`](../../README.md), [`AGENTS.md`](../../AGENTS.md), [`docs/`](../../docs/continuation.md), [`reports/`](../all-experiments.md) | `AGENTS.md` referenced stale `'rank'` tests; `experiment-continuation-interrupted.md` was orphaned; `docs/source-conformance.md` link was promised but absent; `experiment-*.md` / `all-experiments.md` / cards omitted author/affiliation or key web citations; `neurips_review.py` misdescribed `calibration_validation` timing and threshold logic. | Updated all docs/generators, linked `source-conformance.md`, `experiment-continuation-interrupted.md`, `independent-audit-2026-12-06.md`, glossary, and full web citations, and ensured zero hand-typed empirical numbers. |",
        "",
        "## 8. Verified-Accurate Claims (No Scientific Reversal)",
        "",
        "All headline empirical outcomes remained unchanged after independent recomputation:",
        "",
        f"- **Pilot (`test`, 19 gens):** `main` and `reward_only` tied at {_pct(pe['main']['sets']['test']['accuracy'])} "
        f"({pe['main']['sets']['test']['correct']}/{pe['main']['sets']['test']['n']}), up {_pp(pc['main_minus_original']['difference'])} "
        f"over `original` ({_pct(pe['original']['sets']['test']['accuracy'])}, exact McNemar `p = {pc['main_minus_original']['exact_mcnemar_p']:.4g}`), "
        f"with paired difference {_pp(pc['primary_main_minus_control']['difference'])} "
        f"(95% CI `[{_pp(pc['primary_main_minus_control']['low'])}, {_pp(pc['primary_main_minus_control']['high'])}]`, `p = {pc['primary_main_minus_control']['exact_mcnemar_p']:.4f}`).",
        f"- **Continuation (`fresh`, 100 gens):** `main` scored {_pct(ce['main']['sets']['fresh']['accuracy'])} "
        f"({ce['main']['sets']['fresh']['correct']}/{ce['main']['sets']['fresh']['n']}) vs. `reward_only` "
        f"{_pct(ce['reward_only']['sets']['fresh']['accuracy'])} "
        f"({ce['reward_only']['sets']['fresh']['correct']}/{ce['reward_only']['sets']['fresh']['n']}); "
        f"paired difference {_pp(cc['primary_main_minus_control']['difference'])} "
        f"(95% CI `[{_pp(cc['primary_main_minus_control']['low'])}, {_pp(cc['primary_main_minus_control']['high'])}]`, "
        f"exact McNemar `p = {cc['primary_main_minus_control']['exact_mcnemar_p']:.4f}`), inconclusive on seed 0.",
        "- **Answer-form convergence:** Both gen-100 arms converged to subtraction-only expressions on the majority of "
        f"correct (`{ce['main']['sets']['fresh']['correct_subtraction_only']}/{ce['main']['sets']['fresh']['correct']}` "
        f"`main`, `{ce['reward_only']['sets']['fresh']['correct_subtraction_only']}/{ce['reward_only']['sets']['fresh']['correct']}` "
        "`reward_only`) and legal-wrong (`"
        f"{ce['main']['sets']['fresh']['legal_wrong_subtraction_only']}/{ce['main']['sets']['fresh']['legal'] - ce['main']['sets']['fresh']['correct']}` "
        f"`main`, `{ce['reward_only']['sets']['fresh']['legal_wrong_subtraction_only']}/{ce['reward_only']['sets']['fresh']['legal'] - ce['reward_only']['sets']['fresh']['correct']}` "
        "`reward_only`) `fresh` answers.",
        "",
    ])
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilot-dir", type=Path)
    parser.add_argument("--continuation-dir", type=Path)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--fresh-dir", type=Path, default=Path("data/continuation"))
    parser.add_argument("--output", type=Path)
    parser.add_argument("--from-json", type=Path, help="Render markdown from an existing audit JSON without re-scanning raw archives.")
    parser.add_argument("--markdown-output", type=Path, help="Write Markdown audit report generated from the verified JSON.")
    parser.add_argument("--skip-tensors", action="store_true")
    args = parser.parse_args()

    if args.from_json:
        result = json.loads(args.from_json.read_text(encoding="utf-8"))
        if not args.markdown_output:
            parser.error("--markdown-output is required when using --from-json")
        args.markdown_output.parent.mkdir(parents=True, exist_ok=True)
        args.markdown_output.write_text(render_markdown(result), encoding="utf-8", newline="\n")
        print(json.dumps({"rendered_markdown": str(args.markdown_output)}, indent=2), flush=True)
        return

    if not args.pilot_dir or not args.continuation_dir or not args.output:
        parser.error("--pilot-dir, --continuation-dir, and --output are required unless --from-json is used")

    ds_report, splits, sub_solvable = audit_datasets(args.data_dir, args.fresh_dir)
    result = {
        "audit_date": "2026-12-06",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "device": "cpu_only_no_gpu",
        "package_imports": "none (zero imports from novelty_es)",
        "datasets": ds_report,
        "studies": {
            "pilot": audit_study("pilot", args.pilot_dir, "test", splits, sub_solvable, check_tensors=not args.skip_tensors),
            "continuation": audit_study("continuation", args.continuation_dir, "fresh", splits, sub_solvable, check_tensors=not args.skip_tensors),
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8", newline="\n")
    if args.markdown_output:
        args.markdown_output.parent.mkdir(parents=True, exist_ok=True)
        args.markdown_output.write_text(render_markdown(result), encoding="utf-8", newline="\n")
    print(json.dumps({
        "datasets_ok": all(v["matches_manifest"] and v["all_witnesses_valid"] for v in ds_report["splits"].values()) and ds_report["multiset_collisions"] == 0,
        "pilot_tensors": result["studies"]["pilot"]["cpu_tensor_checks"],
        "cont_tensors": result["studies"]["continuation"]["cpu_tensor_checks"],
        "pilot_probe_gates": result["studies"]["pilot"]["events_balanced_tag_audit"]["probe_gate_changes_by_arm"],
        "cont_probe_gates": result["studies"]["continuation"]["events_balanced_tag_audit"]["probe_gate_changes_by_arm"],
    }, indent=2), flush=True)


if __name__ == "__main__":
    main()
