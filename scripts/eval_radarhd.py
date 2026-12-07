#!/usr/bin/env python3
"""Evaluate PolarSkipNet on the official RadarHD test set (19 trajectories, 18,575 frames)."""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Optional

import numpy as np
from PIL import Image
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from polarskipnet import (
    MAX_RANGE_M,
    PolarSkipNet,
    RadarGeometry,
    compute_pointcloud_metrics,
    dual_tier_readout,
    subsample_same_k,
)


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
    parser.add_argument("--ckpt", type=Path, required=True, help="Path to PolarSkipNet checkpoint (.pth).")
    parser.add_argument("--radar-dir", type=Path, required=True, help="Directory containing R_*.png polar test heatmaps.")
    parser.add_argument("--gt-pcd-dir", type=Path, default=None, help="Directory containing official 120_*_label.pcd GT files.")
    parser.add_argument("--gt-lidar-dir", type=Path, default=None, help="Fallback directory containing L_*.png polar GT maps.")
    parser.add_argument("--tau-hi", type=float, default=0.006)
    parser.add_argument("--tau-lo", type=float, default=0.002)
    parser.add_argument("--budget-frac", type=float, default=0.35, help="Density coefficient d (0.35 default, 0.25 compact).")
    parser.add_argument("--weak-frac", type=float, default=0.15)
    parser.add_argument("--max-points", type=int, default=1750)
    parser.add_argument("--same-k", type=int, default=0, help="If >0, subsample each frame to at most this many points.")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--fp16", action="store_true", help="Run inference in FP16 on CUDA.")
    parser.add_argument("--max-frames", type=int, default=0, help="If >0, evaluate only the first N frames.")
    parser.add_argument("--out-json", type=Path, default=None, help="Optional path to save evaluation summary JSON.")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    if args.gt_pcd_dir is None and args.gt_lidar_dir is None:
        raise ValueError("Provide either --gt-pcd-dir (official LiDAR PCDs) or --gt-lidar-dir (L_*.png).")

    device = torch.device(args.device)
    ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    input_mode = ckpt.get("input_mode", "5ch") if isinstance(ckpt, dict) else "5ch"
    dilation = tuple(ckpt.get("dilation", (1, 2))) if isinstance(ckpt, dict) else (1, 2)
    has_skips = bool(ckpt.get("has_polar_skips", True)) if isinstance(ckpt, dict) else True
    state = ckpt["model_state"] if isinstance(ckpt, dict) and "model_state" in ckpt else ckpt

    model = PolarSkipNet(input_mode=input_mode, dilation=dilation, has_polar_skips=has_skips).to(device).eval()
    model.load_state_dict(state, strict=True)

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
    rows = []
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
                if args.same_k > 0:
                    pts = subsample_same_k(pts, args.same_k, sample_id=sid)

                if args.gt_pcd_dir is not None:
                    gt_xy = load_pcd_xy(args.gt_pcd_dir / f"120_{sid}_label.pcd")
                else:
                    gt_xy = load_lidar_polar_png_xy(args.gt_lidar_dir / f"L_{sid}.png")
                rows.append(compute_pointcloud_metrics(pts[:, :2], gt_xy, thresholds=(0.20, 0.10, 0.05), far_range_m=6.0))

    def _mean(key: str) -> Optional[float]:
        vals = [r[key] for r in rows if r[key] is not None]
        return float(np.mean(vals)) if vals else None

    summary = {
        "n_frames": len(rows),
        "points": _mean("pts"),
        "cd": _mean("cd"),
        "mhd": _mean("mhd"),
        "f1_20cm": _mean("f1_20cm"),
        "f1_10cm": _mean("f1_10cm"),
        "f1_5cm": _mean("f1_5cm"),
        "far_precision_ge6m": _mean("far_precision"),
        "far_recall_ge6m": _mean("far_recall"),
        "far_f1_ge6m": _mean("far_f1"),
        "elapsed_sec": round(time.monotonic() - t0, 2),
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
