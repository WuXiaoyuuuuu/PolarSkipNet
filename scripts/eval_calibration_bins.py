#!/usr/bin/env python3
"""ROI probability calibration (Brier, equal-width/quantile ECE, 12-bin log monotonicity, histogram)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np
from PIL import Image
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from polarskipnet import COORD_ROUTES, RadarGeometry, compute_cartesian_target
from scripts.eval_radarhd import load_checkpoint

LOG_EDGES: Tuple[float, ...] = (0.0, 1e-4, 5e-4, 1e-3, 2e-3, 4e-3, 6e-3, 0.01, 0.05, 0.1, 0.3, 0.5, 1.0)


def compute_bin_stats(
    edges: Sequence[float],
    counts: np.ndarray,
    sum_p: np.ndarray,
    sum_y: np.ndarray,
) -> Dict[str, object]:
    """Compute per-bin mean response, empirical wall-hit rate, ECE, MCE, and monotonicity flag."""
    c = np.asarray(counts, dtype=np.float64)
    sp = np.asarray(sum_p, dtype=np.float64)
    sy = np.asarray(sum_y, dtype=np.float64)
    total = float(c.sum())
    bins: List[Dict[str, object]] = []
    ece, mce = 0.0, 0.0
    hits: List[float] = []
    for i in range(len(c)):
        cnt = int(c[i])
        if cnt > 0:
            mp, my = float(sp[i] / cnt), float(sy[i] / cnt)
            gap = abs(mp - my)
            ece += (cnt / total) * gap
            mce = max(mce, gap)
            hits.append(my)
            ratio = float(my / mp) if mp > 0.0 else None
        else:
            mp = my = gap = ratio = None
        bins.append(
            {
                "lo": float(edges[i]),
                "hi": float(edges[i + 1]),
                "count": cnt,
                "frac": float(cnt / total) if total > 0.0 else 0.0,
                "mean_p": mp,
                "emp_hit": my,
                "abs_gap": gap,
                "ratio_y_over_p": ratio,
            }
        )
    strictly_mono = all(hits[i] < hits[i + 1] for i in range(len(hits) - 1)) if len(hits) > 1 else True
    non_decreasing = all(hits[i] <= hits[i + 1] for i in range(len(hits) - 1)) if len(hits) > 1 else True
    return {
        "ece": float(ece),
        "mce": float(mce),
        "strictly_monotonic": strictly_mono,
        "non_decreasing": non_decreasing,
        "n_populated": len(hits),
        "bins": bins,
    }


@torch.inference_mode()
def main() -> None:
    parser = argparse.ArgumentParser(description="Compute ROI calibration (Brier, ECE, 12 log bins, histogram).")
    parser.add_argument("--ckpt", type=Path, required=True, help="Checkpoint (.pth) loaded with weights_only=True.")
    parser.add_argument("--coord-route", choices=list(COORD_ROUTES), default=None)
    parser.add_argument("--radar-dir", type=Path, required=True, help="Directory containing R_*.png polar heatmaps.")
    parser.add_argument("--lidar-dir", type=Path, required=True, help="Directory containing L_*.png polar LiDAR maps.")
    parser.add_argument("--label-thresh", type=float, default=0.25)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--hist-bins", type=int, default=20, help="Equal-width histogram bin count in [0, 1].")
    parser.add_argument("--max-frames", type=int, default=0)
    parser.add_argument("--fp16", action="store_true")
    parser.add_argument("--out-json", type=Path, default=None)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    device = torch.device(args.device)
    model = load_checkpoint(args.ckpt, device, coord_route=args.coord_route)
    use_fp16 = bool(args.fp16 and device.type == "cuda")
    if use_fp16:
        model = model.half()
    geom32 = RadarGeometry(device=device, dtype=torch.float32)
    geom_in = RadarGeometry(device=device, dtype=torch.float16) if use_fp16 else geom32
    mroi_b = geom32.m_roi_256.squeeze().bool()

    radar_files = sorted(args.radar_dir.glob("R_*.png"))
    if args.max_frames > 0:
        radar_files = radar_files[: args.max_frames]
    if not radar_files:
        raise FileNotFoundError(f"No R_*.png found under {args.radar_dir}")

    # Estimate 10-bin quantile edges from up to 256 frames (strided 1/50 inside ROI).
    q_samples = []
    for s in range(0, min(256, len(radar_files)), args.batch_size):
        ch = radar_files[s : min(256, s + args.batch_size)]
        arr = np.stack([np.asarray(Image.open(p).convert("L"), dtype=np.float32) / 255.0 for p in ch])
        rt = torch.from_numpy(arr).unsqueeze(1).to(device, torch.float16 if use_fp16 else torch.float32)
        pr = model.predict_prob(rt, geom_in).squeeze(1)[:, mroi_b]
        q_samples.append(pr[:, ::50].reshape(-1).cpu())
    q_edges_np = np.quantile(torch.cat(q_samples).float().numpy(), np.linspace(0.0, 1.0, 11))
    q_edges_np[0], q_edges_np[-1] = 0.0, 1.0

    schemes = {
        "eqw10": torch.linspace(0.0, 1.0, 11, device=device),
        "quantile10": torch.tensor(q_edges_np, dtype=torch.float32, device=device),
        "log12": torch.tensor(LOG_EDGES, dtype=torch.float32, device=device),
    }
    acc = {
        k: (
            torch.zeros(len(ed) - 1, dtype=torch.float64, device=device),
            torch.zeros(len(ed) - 1, dtype=torch.float64, device=device),
            torch.zeros(len(ed) - 1, dtype=torch.float64, device=device),
        )
        for k, ed in schemes.items()
    }
    hist_edges = torch.linspace(0.0, 1.0, args.hist_bins + 1, device=device)
    hist_cnt = torch.zeros(args.hist_bins, dtype=torch.float64, device=device)
    brier_sum = p_sum = y_sum = n_pix = 0.0

    for s in range(0, len(radar_files), args.batch_size):
        ch = radar_files[s : s + args.batch_size]
        r_arr = np.stack([np.asarray(Image.open(p).convert("L"), dtype=np.float32) / 255.0 for p in ch])
        l_arr = np.stack(
            [(np.asarray(Image.open(args.lidar_dir / f"L_{p.stem[2:]}.png").convert("L"), dtype=np.uint8) > 0).astype(np.float32) for p in ch]
        )
        rt = torch.from_numpy(r_arr).unsqueeze(1).to(device, torch.float16 if use_fp16 else torch.float32)
        lt = torch.from_numpy(l_arr).unsqueeze(1).to(device, torch.float32)
        y_cart = compute_cartesian_target(lt, geom32, thresh=args.label_thresh).squeeze(1)
        probs = model.predict_prob(rt, geom_in).squeeze(1)

        pf, yf = probs[:, mroi_b].reshape(-1), y_cart[:, mroi_b].reshape(-1)
        pf64, yf64 = pf.double(), yf.double()
        n_pix += float(pf.numel())
        p_sum += float(pf64.sum().item())
        y_sum += float(yf64.sum().item())
        brier_sum += float(((pf64 - yf64) ** 2).sum().item())
        ones = torch.ones_like(pf64)
        for k, ed in schemes.items():
            nb = len(ed) - 1
            bi = torch.bucketize(pf, ed[1:-1], right=False).clamp(0, nb - 1)
            c_t, sp_t, sy_t = acc[k]
            c_t.scatter_add_(0, bi, ones)
            sp_t.scatter_add_(0, bi, pf64)
            sy_t.scatter_add_(0, bi, yf64)
        hi = torch.bucketize(pf, hist_edges[1:-1], right=False).clamp(0, args.hist_bins - 1)
        hist_cnt.scatter_add_(0, hi, ones)

    eqw = compute_bin_stats(schemes["eqw10"].cpu().tolist(), *(t.cpu().numpy() for t in acc["eqw10"]))
    qnt = compute_bin_stats(schemes["quantile10"].cpu().tolist(), *(t.cpu().numpy() for t in acc["quantile10"]))
    lg12 = compute_bin_stats(LOG_EDGES, *(t.cpu().numpy() for t in acc["log12"]))
    summary = {
        "n_frames": len(radar_files),
        "n_roi_pixels": int(n_pix),
        "label_thresh": args.label_thresh,
        "pos_prior": float(y_sum / n_pix),
        "mean_response": float(p_sum / n_pix),
        "brier_score": float(brier_sum / n_pix),
        "ece_eqw10": eqw["ece"],
        "ece_quantile10": qnt["ece"],
        "eqw10": eqw,
        "quantile10": qnt,
        "log_bins_12": lg12,
        "histogram": {
            "edges": hist_edges.cpu().tolist(),
            "counts": [int(x) for x in hist_cnt.cpu().tolist()],
        },
    }
    text = json.dumps(summary, indent=2)
    print(
        f"Calib ({summary['n_frames']} f, {summary['n_roi_pixels']:,} ROI px) | "
        f"pos={summary['pos_prior']*100:.3f}% mean_p={summary['mean_response']*100:.3f}% | "
        f"Brier={summary['brier_score']:.5f} ECE_eqw10={summary['ece_eqw10']:.5f} "
        f"ECE_q10={summary['ece_quantile10']:.5f} | log12_mono={lg12['strictly_monotonic']}"
    )
    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()
