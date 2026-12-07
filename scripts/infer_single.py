#!/usr/bin/env python3
"""Run single-frame PolarSkipNet inference on a 256x64 polar radar PNG."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from polarskipnet import PolarSkipNet, RadarGeometry, dual_tier_readout


def save_ascii_pcd(points: np.ndarray, out_path: Path) -> None:
    header = (
        "# .PCD v0.7 - Point Cloud Data file format\n"
        "VERSION 0.7\nFIELDS x y z\nSIZE 4 4 4\nTYPE F F F\nCOUNT 1 1 1\n"
        f"WIDTH {len(points)}\nHEIGHT 1\nVIEWPOINT 0 0 0 1 0 0 0\n"
        f"POINTS {len(points)}\nDATA ascii\n"
    )
    with out_path.open("w", encoding="utf-8") as f:
        f.write(header)
        for x, y, z in points:
            f.write(f"{x:.5f} {y:.5f} {z:.5f}\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="Single-frame PolarSkipNet inference.")
    parser.add_argument("--ckpt", type=Path, required=True, help="Path to PolarSkipNet .pth checkpoint.")
    parser.add_argument("--input-png", type=Path, required=True, help="Path to 256x64 grayscale polar radar PNG.")
    parser.add_argument("--out-dir", type=Path, default=Path("outputs"), help="Output directory.")
    parser.add_argument("--tau-hi", type=float, default=0.006)
    parser.add_argument("--tau-lo", type=float, default=0.002)
    parser.add_argument("--budget-frac", type=float, default=0.35)
    parser.add_argument("--weak-frac", type=float, default=0.15)
    parser.add_argument("--max-points", type=int, default=1750)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    device = torch.device(args.device)
    ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    state = ckpt["model_state"] if isinstance(ckpt, dict) and "model_state" in ckpt else ckpt
    input_mode = ckpt.get("input_mode", "5ch") if isinstance(ckpt, dict) else "5ch"

    model = PolarSkipNet(input_mode=input_mode).to(device).eval()
    model.load_state_dict(state, strict=True)
    geom = RadarGeometry(device=device)

    raw_np = np.asarray(Image.open(args.input_png).convert("L"), dtype=np.float32) / 255.0
    raw_t = torch.from_numpy(raw_np).unsqueeze(0).unsqueeze(0).to(device)
    prob = model.predict_prob(raw_t, geom).squeeze().cpu().numpy()

    sid = args.input_png.stem[2:] if args.input_png.stem.startswith("R_") else args.input_png.stem
    pts = dual_tier_readout(
        prob,
        sample_id=sid,
        tau_hi=args.tau_hi,
        tau_lo=args.tau_lo,
        budget_frac=args.budget_frac,
        weak_frac=args.weak_frac,
        max_points=args.max_points,
        roi_mask=geom.m_roi_256_np,
    )

    args.out_dir.mkdir(parents=True, exist_ok=True)
    np.save(args.out_dir / f"{sid}_points.npy", pts)
    save_ascii_pcd(pts, args.out_dir / f"{sid}_points.pcd")

    fig, axes = plt.subplots(1, 3, figsize=(12.5, 4.0), dpi=200)
    axes[0].imshow(raw_np, cmap="inferno", origin="lower", aspect="auto")
    axes[0].set_title("Input Polar Heatmap (256x64)")
    axes[0].set_xlabel("Azimuth Bin")
    axes[0].set_ylabel("Range Bin")

    axes[1].imshow(prob, cmap="inferno", origin="lower", extent=[-10.8, 10.8, 0.0, 10.8], aspect="equal")
    axes[1].set_title("Predicted Occupancy Probability")
    axes[1].set_xlabel("Lateral Y (m)")
    axes[1].set_ylabel("Forward X (m)")

    if len(pts) > 0:
        axes[2].scatter(pts[:, 1], pts[:, 0], s=3.0, c="#1D4E89", alpha=0.85)
    axes[2].set_xlim(10.8, -10.8)
    axes[2].set_ylim(0.0, 10.8)
    axes[2].set_aspect("equal")
    axes[2].set_title(f"PolarSkipNet 2D Point Cloud ({len(pts)} pts)")
    axes[2].set_xlabel("Lateral Y (m)")
    axes[2].set_ylabel("Forward X (m)")
    fig.tight_layout()
    vis_path = args.out_dir / f"{sid}_vis.png"
    fig.savefig(vis_path)
    plt.close(fig)
    print(f"Saved {len(pts)} points to {args.out_dir} ({vis_path.name})")


if __name__ == "__main__":
    main()
