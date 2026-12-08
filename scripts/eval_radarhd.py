#!/usr/bin/env python3
"""Evaluate PolarSkipNet on the official RadarHD test set (19 trajectories, 18,575 frames)."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Optional

import numpy as np
from PIL import Image
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from polarskipnet import (
    COORD_ROUTES,
    GRID_W,
    MAX_RANGE_M,
    RadarGeometry,
    build_model,
    compute_pointcloud_metrics,
    dual_tier_readout,
    indices_to_metric_points,
    single_threshold_readout,
    subsample_same_k,
)
from polarskipnet.geometry import X_CENTERS_NP, Y_CENTERS_NP


def load_checkpoint(ckpt_path: Path | str, device: torch.device, coord_route: Optional[str] = None) -> torch.nn.Module:
    """Load PolarSkipNet or Table 4(b) control safely (weights_only=True), honoring checkpoint metadata."""
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    is_meta = isinstance(ckpt, dict) and "model_state" in ckpt
    route = coord_route or (ckpt.get("coord_route", "polarskip") if is_meta else "polarskip")
    input_mode = ckpt.get("input_mode", "5ch") if is_meta else "5ch"
    dilation = tuple(ckpt.get("dilation", (1, 2))) if is_meta else (1, 2)
    has_skips = bool(ckpt.get("has_polar_skips", True)) if is_meta else True
    state = ckpt["model_state"] if is_meta else ckpt
    model = build_model(coord_route=route, input_mode=input_mode, dilation=dilation, has_polar_skips=has_skips).to(device).eval()
    model.load_state_dict(state, strict=True)
    return model


def readout_control(
    prob: np.ndarray,
    sid: str,
    mode: str,
    tau_hi: float,
    tau_lo: float,
    budget_frac: float,
    weak_frac: float,
    max_points: int,
    roi_mask: np.ndarray,
    far6_mask: np.ndarray,
) -> np.ndarray:
    """Equal-K readout ablation controls ('topk', 'rand_far', 'rand_roi') matching Table 4(c)."""
    p_flat, roi_flat = prob.reshape(-1), roi_mask.reshape(-1)
    main_idx = np.flatnonzero((p_flat >= tau_hi) & roi_flat)
    n_h = int(main_idx.size)
    if n_h == 0:
        return np.empty((0, 3), dtype=np.float32)
    budget_k = min(max(1, math.floor(budget_frac * n_h)), max_points)
    order = np.argsort(-p_flat[main_idx], kind="mergesort")
    if mode == "topk":
        sel = main_idx[order[: min(budget_k, n_h)]]
        return indices_to_metric_points(sel // GRID_W, sel % GRID_W)
    weak_cnt = int(np.count_nonzero((p_flat >= tau_lo) & (p_flat < tau_hi) & roi_flat))
    k_w = min(math.floor(weak_frac * budget_k), weak_cnt) if tau_lo < tau_hi else 0
    sel_m = main_idx[order[: min(budget_k - k_w, n_h)]]
    if k_w > 0:
        pool = np.flatnonzero((far6_mask.reshape(-1) if mode == "rand_far" else roi_flat) & roi_flat)
        seed = int(hashlib.sha256(f"{mode}|{sid}".encode("utf-8")).hexdigest()[:16], 16)
        sel_w = np.random.Generator(np.random.PCG64(seed)).choice(pool, size=min(k_w, len(pool)), replace=False)
        sel = np.concatenate([sel_m, sel_w])
    else:
        sel = sel_m
    return indices_to_metric_points(sel // GRID_W, sel % GRID_W)


def load_pcd_xy(path: Path) -> np.ndarray:
    """Fast pure-NumPy PCD loader (supports DATA binary and DATA ascii) returning (N, 2) float32 [x, y]."""
    raw = path.read_bytes()
    header_end = -1
    data_mode = None
    fields, sizes, types = [], [], []
    n_points = 0

    pos = 0
    while pos < len(raw):
        nl = raw.find(b"\n", pos)
        if nl == -1:
            break
        line = raw[pos:nl].decode("ascii", errors="ignore").strip()
        pos = nl + 1
        if not line or line.startswith("#"):
            continue
        parts = line.split()
        key = parts[0].upper()
        if key == "FIELDS":
            fields = parts[1:]
        elif key == "SIZE":
            sizes = [int(x) for x in parts[1:]]
        elif key == "TYPE":
            types = parts[1:]
        elif key == "POINTS":
            n_points = int(parts[1])
        elif key == "DATA":
            data_mode = parts[1].lower()
            header_end = pos
            break

    if header_end == -1 or data_mode is None:
        raise ValueError(f"Invalid PCD header: {path}")
    if n_points == 0:
        return np.empty((0, 2), dtype=np.float32)

    ix = fields.index("x") if "x" in fields else 0
    iy = fields.index("y") if "y" in fields else 1

    if data_mode == "ascii":
        body = raw[header_end:].decode("ascii", errors="ignore").strip()
        if not body:
            return np.empty((0, 2), dtype=np.float32)
        arr = np.fromstring(body, sep=" ", dtype=np.float32).reshape(-1, len(fields))
        return np.column_stack([arr[:, ix], arr[:, iy]]).astype(np.float32)

    if data_mode == "binary":
        type_map = {("F", 4): "<f4", ("F", 8): "<f8", ("I", 4): "<i4", ("U", 4): "<u4", ("I", 2): "<i2", ("U", 2): "<u2", ("U", 1): "<u1"}
        dt = np.dtype([(f, type_map[(t, s)]) for f, t, s in zip(fields, types, sizes)])
        buf = np.frombuffer(raw, dtype=dt, count=n_points, offset=header_end)
        return np.column_stack([buf[fields[ix]], buf[fields[iy]]]).astype(np.float32)

    raise ValueError(f"Unsupported PCD DATA mode {data_mode!r}: {path}")


def load_lidar_polar_png_xy(path: Path) -> np.ndarray:
    """Fallback LiDAR GT converter from polar binary PNG (256x512) to metric (N, 2) [x, y]."""
    img = np.asarray(Image.open(path).convert("L"), dtype=np.uint8)
    rr, aa = np.nonzero(img > 1)
    if len(rr) == 0:
        return np.empty((0, 2), dtype=np.float32)
    r_m = np.linspace(0.0, MAX_RANGE_M, img.shape[0], dtype=np.float32)[rr]
    th = np.linspace(-0.5 * math.pi, 0.5 * math.pi, img.shape[1], dtype=np.float32)[aa]
    return np.column_stack([r_m * np.cos(th), r_m * np.sin(th)]).astype(np.float32)


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate PolarSkipNet on RadarHD test frames.")
    parser.add_argument("--ckpt", type=Path, required=True, help="Path to checkpoint (.pth).")
    parser.add_argument(
        "--coord-route",
        choices=list(COORD_ROUTES),
        default=None,
        help="Optional coordinate route override (default: from checkpoint metadata, else 'polarskip').",
    )
    parser.add_argument("--radar-dir", type=Path, required=True, help="Directory containing R_*.png polar test heatmaps.")
    parser.add_argument("--gt-pcd-dir", type=Path, default=None, help="Directory containing official 120_*_label.pcd GT files.")
    parser.add_argument("--gt-lidar-dir", type=Path, default=None, help="Fallback directory containing L_*.png polar GT maps.")
    parser.add_argument("--tau-hi", type=float, default=0.006)
    parser.add_argument("--tau-lo", type=float, default=0.002)
    parser.add_argument("--budget-frac", type=float, default=0.35, help="Density coefficient d (0.35 default, 0.25 compact).")
    parser.add_argument("--weak-frac", type=float, default=0.15)
    parser.add_argument("--max-points", type=int, default=1750)
    parser.add_argument(
        "--readout-mode",
        choices=["dual", "topk", "rand_far", "rand_roi", "single"],
        default="dual",
        help="Readout rule: 'dual' (default), equal-K ablation ('topk'|'rand_far'|'rand_roi'), or 'single'.",
    )
    parser.add_argument("--single-thresh", type=float, default=0.30, help="Threshold when --readout-mode single.")
    parser.add_argument("--same-k", type=int, default=0, help="If >0, post-hoc random subsample to at most K points.")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--fp16", action="store_true", help="Run inference in FP16 on CUDA.")
    parser.add_argument("--max-frames", type=int, default=0, help="If >0, evaluate only the first N frames.")
    parser.add_argument("--out-json", type=Path, default=None, help="Optional path to save evaluation summary JSON.")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    if args.gt_pcd_dir is None and args.gt_lidar_dir is None:
        raise ValueError("Provide either --gt-pcd-dir (official LiDAR PCDs) or --gt-lidar-dir (L_*.png).")

    device = torch.device(args.device)
    model = load_checkpoint(args.ckpt, device, coord_route=args.coord_route)

    use_fp16 = bool(args.fp16 and device.type == "cuda")
    if use_fp16:
        model = model.half()
    geom = RadarGeometry(device=device, dtype=torch.float16 if use_fp16 else torch.float32)

    radar_files = sorted(args.radar_dir.glob("R_*.png"))
    if args.max_frames > 0:
        radar_files = radar_files[: args.max_frames]
    if not radar_files:
        raise FileNotFoundError(f"No R_*.png found under {args.radar_dir}")

    t0 = time.monotonic()
    gx, gy = np.meshgrid(X_CENTERS_NP, Y_CENTERS_NP, indexing="ij")
    far6_mask = (np.hypot(gx, gy) >= 6.0) & geom.m_roi_256_np
    rows, by_traj = [], defaultdict(list)
    with torch.inference_mode():
        for start in range(0, len(radar_files), args.batch_size):
            chunk = radar_files[start : start + args.batch_size]
            sids = [p.stem[2:] for p in chunk]
            imgs = [np.asarray(Image.open(p).convert("L"), dtype=np.float32) / 255.0 for p in chunk]
            raw_t = torch.from_numpy(np.stack(imgs)).unsqueeze(1).to(
                device=device, dtype=torch.float16 if use_fp16 else torch.float32
            )
            probs = model.predict_prob(raw_t, geom).squeeze(1).cpu().numpy()

            for sid, pm in zip(sids, probs):
                if args.readout_mode == "dual":
                    pts = dual_tier_readout(
                        pm,
                        sample_id=sid,
                        tau_hi=args.tau_hi,
                        tau_lo=args.tau_lo,
                        budget_frac=args.budget_frac,
                        weak_frac=args.weak_frac,
                        max_points=args.max_points,
                        roi_mask=geom.m_roi_256_np,
                    )
                elif args.readout_mode == "single":
                    pts = single_threshold_readout(pm, thresh=args.single_thresh, roi_mask=geom.m_roi_256_np)
                else:
                    pts = readout_control(
                        pm,
                        sid,
                        args.readout_mode,
                        args.tau_hi,
                        args.tau_lo,
                        args.budget_frac,
                        args.weak_frac,
                        args.max_points,
                        geom.m_roi_256_np,
                        far6_mask,
                    )
                if args.same_k > 0:
                    pts = subsample_same_k(pts, args.same_k, sample_id=sid)

                if args.gt_pcd_dir is not None:
                    gt_xy = load_pcd_xy(args.gt_pcd_dir / f"120_{sid}_label.pcd")
                else:
                    gt_xy = load_lidar_polar_png_xy(args.gt_lidar_dir / f"L_{sid}.png")
                m = compute_pointcloud_metrics(pts[:, :2], gt_xy, thresholds=(0.20, 0.10, 0.05), far_range_m=6.0)
                rows.append(m)
                by_traj[sid.split("_")[0]].append(m)

    def _mean(seq, key: str) -> Optional[float]:
        vals = [r[key] for r in seq if r[key] is not None]
        return float(np.mean(vals)) if vals else None

    per_traj = {
        tr: {
            "n_frames": len(trows),
            "n_far_frames": sum(1 for r in trows if r["far_recall"] is not None),
            "cd": _mean(trows, "cd"),
            "mhd": _mean(trows, "mhd"),
            "f1_20cm": _mean(trows, "f1_20cm"),
            "f1_5cm": _mean(trows, "f1_5cm"),
            "far_recall_ge6m": _mean(trows, "far_recall"),
        }
        for tr, trows in sorted(by_traj.items())
    }

    summary = {
        "readout_mode": args.readout_mode,
        "n_frames": len(rows),
        "empty_frames": sum(1 for r in rows if r["pts"] == 0),
        "points": _mean(rows, "pts"),
        "cd": _mean(rows, "cd"),
        "mhd": _mean(rows, "mhd"),
        "f1_20cm": _mean(rows, "f1_20cm"),
        "f1_10cm": _mean(rows, "f1_10cm"),
        "f1_5cm": _mean(rows, "f1_5cm"),
        "far_precision_ge6m": _mean(rows, "far_precision"),
        "far_recall_ge6m": _mean(rows, "far_recall"),
        "far_f1_ge6m": _mean(rows, "far_f1"),
        "elapsed_sec": round(time.monotonic() - t0, 2),
        "per_traj": per_traj,
    }

    print(
        f"Evaluated {summary['n_frames']} frames in {summary['elapsed_sec']:.1f}s | "
        f"Pts={summary['points']:.1f} | CD={summary['cd']:.4f} m | MHD={summary['mhd']:.4f} m | "
        f"F1@20cm={summary['f1_20cm']*100:.2f}% | F1@5cm={summary['f1_5cm']*100:.2f}% | "
        f">=6m Recall={summary['far_recall_ge6m']*100:.2f}%"
    )
    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
