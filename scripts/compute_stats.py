#!/usr/bin/env python3
"""Trajectory-level paired exact Wilcoxon tests, Holm-Bonferroni correction, and cluster bootstrap 95% CIs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np
from scipy.stats import wilcoxon

LOWER_IS_BETTER = {"cd", "mhd"}


def holm_bonferroni(p_dict: Dict[str, float]) -> Dict[str, float]:
    """Step-down Holm-Bonferroni multiple-comparison adjustment."""
    items = sorted(p_dict.items(), key=lambda kv: kv[1])
    m = len(items)
    adj, rmax = {}, 0.0
    for i, (k, p) in enumerate(items):
        rmax = max(rmax, min(1.0, float(p) * (m - i)))
        adj[k] = float(rmax)
    return adj


def cluster_bootstrap_ci(vals: np.ndarray, weights: np.ndarray, boot_idx: np.ndarray) -> Tuple[float, float, float]:
    """Frame-weighted cluster bootstrap point estimate and percentile 95% CI."""
    pt = float(np.sum(vals * weights) / np.sum(weights))
    b = np.sum(vals[boot_idx] * weights[boot_idx], axis=1) / np.sum(weights[boot_idx], axis=1)
    lo, hi = np.percentile(b, [2.5, 97.5])
    return pt, float(lo), float(hi)


def paired_wilcoxon_and_ci(
    x: np.ndarray,
    y: np.ndarray,
    weights: np.ndarray,
    lower_is_better: bool,
    boot_idx: np.ndarray,
) -> Dict[str, object]:
    """Paired two-sided exact Wilcoxon signed-rank test and weighted cluster bootstrap CI on (x - y)."""
    diff = x - y
    pt_d, lo_d, hi_d = cluster_bootstrap_ci(diff, weights, boot_idx)
    p_raw = 1.0 if np.allclose(diff, 0.0) else float(wilcoxon(x, y, alternative="two-sided", method="exact").pvalue)
    wins = int(np.sum(x < y)) if lower_is_better else int(np.sum(x > y))
    return {"delta": pt_d, "diff_ci95": [lo_d, hi_d], "p_raw": p_raw, "wins": f"{wins}/{len(x)}"}


def summarize_seeds(vals: Sequence[float]) -> Dict[str, float]:
    arr = np.asarray(vals, dtype=np.float64)
    return {
        "mean": float(np.mean(arr)),
        "std_ddof0": float(np.std(arr, ddof=0)),
        "std_ddof1": float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0,
    }


def _load_per_traj_mean(paths: List[Path], metrics: Sequence[str]) -> Tuple[List[str], Dict[str, dict], List[dict]]:
    docs = [json.loads(p.read_text(encoding="utf-8")) for p in paths]
    trajs = sorted(docs[0]["per_traj"].keys())
    merged = {}
    for tr in trajs:
        merged[tr] = {
            "n_frames": int(docs[0]["per_traj"][tr]["n_frames"]),
            "n_far_frames": int(docs[0]["per_traj"][tr].get("n_far_frames", docs[0]["per_traj"][tr]["n_frames"])),
        }
        for mk in metrics:
            vs = [float(d["per_traj"][tr][mk]) for d in docs if d["per_traj"][tr].get(mk) is not None]
            merged[tr][mk] = float(np.mean(vs)) if vs else None
    return trajs, merged, docs


def main() -> None:
    parser = argparse.ArgumentParser(description="Compute seed std (ddof=0/1), paired Wilcoxon, Holm, and bootstrap CIs.")
    parser.add_argument("--method-json", type=Path, nargs="+", required=True, help="One or more eval_radarhd.py JSON files.")
    parser.add_argument("--baseline", action="append", default=[], help="Baseline spec NAME=PATH (repeatable).")
    parser.add_argument("--metrics", nargs="+", default=["cd", "mhd", "f1_20cm", "f1_5cm", "far_recall_ge6m"])
    parser.add_argument("--n-boot", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=20261202)
    parser.add_argument("--out-json", type=Path, default=None)
    args = parser.parse_args()

    trajs, method_pt, docs = _load_per_traj_mean(args.method_json, args.metrics)
    seed_summary = {mk: summarize_seeds([float(d[mk]) for d in docs if d.get(mk) is not None]) for mk in args.metrics}

    rng = np.random.default_rng(args.seed)
    boot_idx = rng.integers(0, len(trajs), size=(args.n_boot, len(trajs)))
    method_ci = {}
    for mk in args.metrics:
        wk = "n_far_frames" if "far_" in mk else "n_frames"
        valid = [tr for tr in trajs if method_pt[tr][mk] is not None]
        vals = np.array([method_pt[tr][mk] for tr in valid], dtype=np.float64)
        w = np.array([float(method_pt[tr][wk]) for tr in valid], dtype=np.float64)
        idx = boot_idx if len(valid) == len(trajs) else rng.integers(0, len(valid), size=(args.n_boot, len(valid)))
        pt, lo, hi = cluster_bootstrap_ci(vals, w, idx)
        method_ci[mk] = {"mean": pt, "ci95": [lo, hi], "n_clusters": len(valid)}

    baselines = {}
    for spec in args.baseline:
        name, raw_paths = spec.split("=", 1)
        _, b_pt, _ = _load_per_traj_mean([Path(p) for p in raw_paths.split(",")], args.metrics)
        baselines[name] = b_pt

    comparisons = {}
    if baselines:
        for mk in args.metrics:
            wk = "n_far_frames" if "far_" in mk else "n_frames"
            raw_ps, comps = {}, {}
            for name, b_pt in baselines.items():
                valid = [tr for tr in trajs if method_pt[tr][mk] is not None and b_pt[tr][mk] is not None]
                x = np.array([method_pt[tr][mk] for tr in valid], dtype=np.float64)
                y = np.array([b_pt[tr][mk] for tr in valid], dtype=np.float64)
                w = np.array([float(method_pt[tr][wk]) for tr in valid], dtype=np.float64)
                idx = boot_idx if len(valid) == len(trajs) else rng.integers(0, len(valid), size=(args.n_boot, len(valid)))
                r = paired_wilcoxon_and_ci(x, y, w, mk in LOWER_IS_BETTER, idx)
                raw_ps[name] = float(r["p_raw"])
                comps[name] = r
            for name, padj in holm_bonferroni(raw_ps).items():
                comps[name]["p_holm"] = padj
            comparisons[mk] = comps

    out = {"n_clusters": len(trajs), "seed_summary": seed_summary, "method_ci95": method_ci, "vs_baselines": comparisons}
    text = json.dumps(out, indent=2)
    print(text)
    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()
