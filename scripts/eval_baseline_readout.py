#!/usr/bin/env python3
"""Apply dual-tier, ROI quantile-aligned dual-tier, or global Top-K readout to cached continuous maps."""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections import defaultdict
from pathlib import Path
from typing import Optional, Tuple

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from polarskipnet import (
    GRID_H,
    GRID_W,
    MAX_RANGE_M,
    compute_pointcloud_metrics,
    dual_tier_readout,
    build_cart_grid,
)
from polarskipnet.geometry import X_CENTERS_NP, Y_CENTERS_NP
from scripts.eval_radarhd import load_lidar_polar_png_xy, load_pcd_xy, readout_control


def load_pred_map(path: Path, npz_key: Optional[str] = None) -> np.ndarray:
    """Load a 2D float32 prediction map in [0, 1] from .png, .npy, or .npz."""
    suf = path.suffix.lower()
    if suf == ".png":
        return np.asarray(Image.open(path).convert("L"), dtype=np.float32) / 255.0
    if suf == ".npy":
        arr = np.load(path)
    elif suf == ".npz":
        with np.load(path) as data:
            key = npz_key if npz_key is not None else data.files[0]
            arr = data[key]
    else:
        raise ValueError(f"Unsupported map extension: {path}")
    arr = np.squeeze(np.asarray(arr, dtype=np.float32))
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D map in {path}, got shape {arr.shape}")
    return arr


def _sample_id_from_pred_path(path: Path) -> str:
    stem = path.stem
    for prefix in ("pred_", "P_", "R_", "120_"):
        if stem.startswith(prefix):
            stem = stem[len(prefix) :]
            break
    return stem[:-5] if stem.endswith("_pred") else stem


def extract_points_with_counts(
    prob_map: np.ndarray,
    sid: str,
    mode: str,
    roi_mask: np.ndarray,
    far6_mask: np.ndarray,
    tau_hi: float = 0.006,
    tau_lo: float = 0.002,
    q_main_frac: float = 0.035,
    q_weak_frac: float = 0.075,
    budget_frac: float = 0.35,
    weak_frac: float = 0.15,
    max_points: int = 1750,
) -> Tuple[np.ndarray, int, int]:
    """Run readout and return (pts_Nx3, k0_main_pixels, s_weak_pixels)."""
    if mode == "quantile":
        vals = prob_map[roi_mask]
        t_hi = float(np.quantile(vals, max(0.0, min(1.0, 1.0 - q_main_frac))))
        t_lo = float(np.quantile(vals, max(0.0, min(1.0, 1.0 - q_weak_frac))))
        if t_hi <= 0.0:
            nz = vals[vals > 0.0]
            if nz.size == 0:
                return np.empty((0, 3), dtype=np.float32), 0, 0
            t_hi = float(nz.min())
            t_lo = t_hi
        t_lo = min(t_lo, t_hi)
    else:
        t_hi, t_lo = tau_hi, tau_lo

    p_roi = np.where(roi_mask, prob_map, -1.0)
    k0 = int(np.count_nonzero(p_roi >= t_hi))
    s_weak = int(np.count_nonzero((p_roi >= t_lo) & (p_roi < t_hi))) if t_lo < t_hi else 0

    if mode == "topk":
        pts = readout_control(prob_map, sid, "topk", t_hi, t_lo, budget_frac, weak_frac, max_points, roi_mask, far6_mask)
    else:
        pts = dual_tier_readout(
            prob_map,
            sample_id=sid,
            tau_hi=t_hi,
            tau_lo=t_lo,
            budget_frac=budget_frac,
            weak_frac=weak_frac,
            max_points=max_points,
            roi_mask=roi_mask,
        )
    return pts, k0, s_weak


def main() -> None:
    parser = argparse.ArgumentParser(description="Cross-readout evaluation on cached continuous baseline maps.")
    parser.add_argument("--pred-dir", type=Path, required=True, help="Directory with .png/.npy/.npz prediction maps.")
    parser.add_argument("--pattern", type=str, default="*", help="Glob pattern under --pred-dir (e.g. 'pred_*.png').")
    parser.add_argument("--npz-key", type=str, default=None, help="Array key when reading .npz files.")
    parser.add_argument("--polar-input", action="store_true", help="Warp polar input maps to Cartesian (256, 512).")
    parser.add_argument("--gt-pcd-dir", type=Path, default=None, help="Official 120_*_label.pcd GT directory.")
    parser.add_argument("--gt-lidar-dir", type=Path, default=None, help="Fallback L_*.png polar GT directory.")
    parser.add_argument("--mode", choices=["dual", "quantile", "topk"], default="dual")
    parser.add_argument("--tau-hi", type=float, default=0.006)
    parser.add_argument("--tau-lo", type=float, default=0.002)
    parser.add_argument("--q-main-frac", type=float, default=0.035, help="Top ROI fraction for tau_hi in quantile mode.")
    parser.add_argument("--q-weak-frac", type=float, default=0.075, help="Cumulative ROI fraction for tau_lo in quantile mode.")
    parser.add_argument("--budget-frac", type=float, default=0.35)
    parser.add_argument("--weak-frac", type=float, default=0.15)
    parser.add_argument("--max-points", type=int, default=1750)
    parser.add_argument("--max-az-deg", type=float, default=90.0, help="Optional azimuth ROI clip (e.g. 70 for +-70 deg).")
    parser.add_argument("--max-frames", type=int, default=0)
    parser.add_argument("--out-json", type=Path, default=None)
    args = parser.parse_args()

    if args.gt_pcd_dir is None and args.gt_lidar_dir is None:
        raise ValueError("Provide either --gt-pcd-dir or --gt-lidar-dir.")

    files = sorted(p for p in args.pred_dir.glob(args.pattern) if p.suffix.lower() in {".png", ".npy", ".npz"})
    if args.max_frames > 0:
        files = files[: args.max_frames]
    if not files:
        raise FileNotFoundError(f"No .png/.npy/.npz maps matching {args.pattern!r} under {args.pred_dir}")

    cart_grid, m_roi_t, _ = build_cart_grid(GRID_H, GRID_W, MAX_RANGE_M)
    gx, gy = np.meshgrid(X_CENTERS_NP, Y_CENTERS_NP, indexing="ij")
    az_ok = np.abs(np.arctan2(gy, gx)) <= math.radians(args.max_az_deg)
    roi_mask = m_roi_t.squeeze().numpy().astype(bool) & az_ok
    far6_mask = (np.hypot(gx, gy) >= 6.0) & roi_mask

    rows, k0s, sws = [], [], []
    by_traj = defaultdict(list)
    for p in files:
        sid = _sample_id_from_pred_path(p)
        pm = load_pred_map(p, args.npz_key)
        if args.polar_input:
            t = torch.from_numpy(pm).view(1, 1, *pm.shape)
            pm = F.grid_sample(t, cart_grid, mode="bilinear", padding_mode="zeros", align_corners=True).squeeze().numpy()
        elif pm.shape != (GRID_H, GRID_W):
            t = torch.from_numpy(pm).view(1, 1, *pm.shape)
            pm = F.interpolate(t, size=(GRID_H, GRID_W), mode="bilinear", align_corners=True).squeeze().numpy()

        pts, k0, sw = extract_points_with_counts(
            pm,
            sid,
            args.mode,
            roi_mask,
            far6_mask,
            tau_hi=args.tau_hi,
            tau_lo=args.tau_lo,
            q_main_frac=args.q_main_frac,
            q_weak_frac=args.q_weak_frac,
            budget_frac=args.budget_frac,
            weak_frac=args.weak_frac,
            max_points=args.max_points,
        )
        gt_xy = (
            load_pcd_xy(args.gt_pcd_dir / f"120_{sid}_label.pcd")
            if args.gt_pcd_dir is not None
            else load_lidar_polar_png_xy(args.gt_lidar_dir / f"L_{sid}.png")
        )
        if args.max_az_deg < 90.0 and len(gt_xy) > 0:
            gt_xy = gt_xy[np.abs(np.arctan2(gt_xy[:, 1], gt_xy[:, 0])) <= math.radians(args.max_az_deg)]
        m = compute_pointcloud_metrics(pts[:, :2], gt_xy, thresholds=(0.20, 0.10, 0.05), far_range_m=6.0)
        rows.append(m)
        k0s.append(k0)
        sws.append(sw)
        by_traj[sid.split("_")[0]].append(m)

    def _mean(seq, key: str) -> Optional[float]:
        vs = [r[key] for r in seq if r[key] is not None]
        return float(np.mean(vs)) if vs else None

    summary = {
        "mode": args.mode,
        "max_az_deg": args.max_az_deg,
        "n_frames": len(rows),
        "empty_frames": sum(1 for r in rows if r["pts"] == 0),
        "k0_mean": float(np.mean(k0s)),
        "s_weak_mean": float(np.mean(sws)),
        "avg_pts": _mean(rows, "pts"),
        "cd": _mean(rows, "cd"),
        "mhd": _mean(rows, "mhd"),
        "p2g": _mean(rows, "p2g"),
        "g2p": _mean(rows, "g2p"),
        "f1_20cm": _mean(rows, "f1_20cm"),
        "p_20cm": _mean(rows, "p_20cm"),
        "r_20cm": _mean(rows, "r_20cm"),
        "f1_10cm": _mean(rows, "f1_10cm"),
        "f1_5cm": _mean(rows, "f1_5cm"),
        "far_precision_ge6m": _mean(rows, "far_precision"),
        "far_recall_ge6m": _mean(rows, "far_recall"),
        "far_f1_ge6m": _mean(rows, "far_f1"),
        "per_traj": {
            tr: {
                "n_frames": len(tr_rows),
                "n_far_frames": sum(1 for r in tr_rows if r["far_recall"] is not None),
                "cd": _mean(tr_rows, "cd"),
                "mhd": _mean(tr_rows, "mhd"),
                "f1_20cm": _mean(tr_rows, "f1_20cm"),
                "f1_5cm": _mean(tr_rows, "f1_5cm"),
                "far_recall_ge6m": _mean(tr_rows, "far_recall"),
            }
            for tr, tr_rows in sorted(by_traj.items())
        },
    }
    print(
        f"[{args.mode}] {summary['n_frames']} f | empty={summary['empty_frames']} | "
        f"k0={summary['k0_mean']:.1f} |S_weak|={summary['s_weak_mean']:.1f} pts={summary['avg_pts']:.1f} | "
        f"CD={summary['cd']:.4f} m | F1@20={summary['f1_20cm']*100:.2f}% | F1@5={summary['f1_5cm']*100:.2f}%"
    )
    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
