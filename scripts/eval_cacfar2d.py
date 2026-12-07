#!/usr/bin/env python3
"""2D Cell-Averaging CFAR (2D CA-CFAR) signal-processing baseline on RadarHD polar heatmaps."""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import uniform_filter

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from polarskipnet import MAX_RANGE_M, POLAR_AZ_BINS, POLAR_R_BINS, compute_pointcloud_metrics
from scripts.eval_radarhd import load_lidar_polar_png_xy, load_pcd_xy

_R_VEC = np.linspace(0.0, MAX_RANGE_M, POLAR_R_BINS, dtype=np.float32)
_TH_VEC = np.linspace(-0.5 * math.pi, 0.5 * math.pi, POLAR_AZ_BINS, dtype=np.float32)
_RR_POL, _TT_POL = np.meshgrid(_R_VEC, _TH_VEC, indexing="ij")
_X_POL = (_RR_POL * np.cos(_TT_POL)).astype(np.float32)
_Y_POL = (_RR_POL * np.sin(_TT_POL)).astype(np.float32)


def detect_cacfar_2d(
    pol_img: np.ndarray,
    guard_r: int = 4,
    guard_a: int = 2,
    train_r: int = 10,
    train_a: int = 4,
    p_fa: float = 0.1,
    min_floor: float = 0.25,
) -> np.ndarray:
    """Run standard 2D CA-CFAR on a (256, 64) polar heatmap and return (N, 2) metric points."""
    out_r = 2 * (guard_r + train_r) + 1
    out_a = 2 * (guard_a + train_a) + 1
    in_r = 2 * guard_r + 1
    in_a = 2 * guard_a + 1
    n_out = out_r * out_a
    n_in = in_r * in_a
    n_train = n_out - n_in

    sum_out = uniform_filter(pol_img, size=(out_r, out_a), mode="reflect") * n_out
    sum_in = uniform_filter(pol_img, size=(in_r, in_a), mode="reflect") * n_in
    noise_mean = np.maximum((sum_out - sum_in) / float(n_train), 0.0)
    alpha = float(n_train) * (p_fa ** (-1.0 / float(n_train)) - 1.0)

    rr, aa = np.nonzero(pol_img > np.maximum(alpha * noise_mean, min_floor))
    if len(rr) == 0:
        return np.empty((0, 2), dtype=np.float32)
    return np.column_stack([_X_POL[rr, aa], _Y_POL[rr, aa]]).astype(np.float32)


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate 2D CA-CFAR on RadarHD test frames.")
    parser.add_argument("--radar-dir", type=Path, required=True)
    parser.add_argument("--gt-pcd-dir", type=Path, default=None)
    parser.add_argument("--gt-lidar-dir", type=Path, default=None)
    parser.add_argument("--guard-r", type=int, default=4)
    parser.add_argument("--guard-a", type=int, default=2)
    parser.add_argument("--train-r", type=int, default=10)
    parser.add_argument("--train-a", type=int, default=4)
    parser.add_argument("--p-fa", type=float, default=0.1)
    parser.add_argument("--min-floor", type=float, default=0.25)
    parser.add_argument("--max-frames", type=int, default=0)
    parser.add_argument("--out-json", type=Path, default=None)
    args = parser.parse_args()

    if args.gt_pcd_dir is None and args.gt_lidar_dir is None:
        raise ValueError("Provide either --gt-pcd-dir or --gt-lidar-dir.")

    radar_files = sorted(args.radar_dir.glob("R_*.png"))
    if args.max_frames > 0:
        radar_files = radar_files[: args.max_frames]

    t0 = time.monotonic()
    rows = []
    for p in radar_files:
        sid = p.stem[2:]
        raw = np.asarray(Image.open(p).convert("L"), dtype=np.float32) / 255.0
        pts = detect_cacfar_2d(raw, args.guard_r, args.guard_a, args.train_r, args.train_a, args.p_fa, args.min_floor)
        if args.gt_pcd_dir is not None:
            gt_xy = load_pcd_xy(args.gt_pcd_dir / f"120_{sid}_label.pcd")
        else:
            gt_xy = load_lidar_polar_png_xy(args.gt_lidar_dir / f"L_{sid}.png")
        rows.append(compute_pointcloud_metrics(pts, gt_xy, thresholds=(0.20, 0.10, 0.05), far_range_m=6.0))

    def _mean(k: str):
        vs = [r[k] for r in rows if r[k] is not None]
        return float(np.mean(vs)) if vs else None

    summary = {
        "n_frames": len(rows),
        "points": _mean("pts"),
        "cd": _mean("cd"),
        "mhd": _mean("mhd"),
        "f1_20cm": _mean("f1_20cm"),
        "f1_5cm": _mean("f1_5cm"),
        "far_recall_ge6m": _mean("far_recall"),
        "elapsed_sec": round(time.monotonic() - t0, 2),
    }
    print(
        f"2D CA-CFAR ({summary['n_frames']} frames) | Pts={summary['points']:.1f} | "
        f"CD={summary['cd']:.4f} m | MHD={summary['mhd']:.4f} m | "
        f"F1@20cm={summary['f1_20cm']*100:.2f}% | F1@5cm={summary['f1_5cm']*100:.2f}% | "
        f">=6m Recall={summary['far_recall_ge6m']*100:.2f}%"
    )
    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
