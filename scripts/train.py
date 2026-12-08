#!/usr/bin/env python3
"""Train PolarSkipNet end-to-end on RadarHD (dataset_5)."""

from __future__ import annotations

import argparse
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from polarskipnet import (
    COORD_ROUTES,
    RadarGeometry,
    build_model,
    compute_cartesian_target,
    compute_roi_wbce_dice_loss,
)
from polarskipnet.dataset import RadarHDDataset


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train PolarSkipNet on RadarHD dataset_5.")
    parser.add_argument("--data-root", type=Path, required=True, help="Path to RadarHD dataset_5 root.")
    parser.add_argument("--out-ckpt", type=Path, required=True, help="Output checkpoint (.pth) path.")
    parser.add_argument("--steps", type=int, default=8000, help="Total optimizer steps (default: 8000).")
    parser.add_argument("--batch-size", type=int, default=16, help="Training batch size (default: 16).")
    parser.add_argument("--lr", type=float, default=3e-4, help="Initial AdamW learning rate (default: 3e-4).")
    parser.add_argument("--weight-decay", type=float, default=1e-4, help="AdamW weight decay (default: 1e-4).")
    parser.add_argument("--pos-weight", type=float, default=3.0, help="Positive pixel weight for ROI WBCE.")
    parser.add_argument("--label-thresh", type=float, default=0.25, help="Bilinear LiDAR label binarization threshold.")
    parser.add_argument("--coord-route", choices=list(COORD_ROUTES), default="polarskip", help="Coordinate route (Table 4b).")
    parser.add_argument("--input-mode", choices=["5ch", "4ch", "2ch", "1ch"], default="5ch")
    parser.add_argument("--no-polar-skips", action="store_true", help="Disable multi-scale polar skip connections.")
    parser.add_argument("--no-azimuth-dilation", action="store_true", help="Use dilation=(1,1) instead of (1,2).")
    parser.add_argument("--exclude-trajs", nargs="+", default=None, help="Optional trajectory IDs to hold out from training (e.g. 116 127 138).")
    parser.add_argument("--seed", type=int, default=45, help="Random seed (paper uses 43, 44, 45).")
    parser.add_argument("--num-workers", type=int, default=4, help="DataLoader worker processes.")
    parser.add_argument("--log-every", type=int, default=500, help="Print training log interval.")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    set_seed(args.seed)
    device = torch.device(args.device)
    geom = RadarGeometry(device=device)

    dilation = (1, 1) if args.no_azimuth_dilation else (1, 2)
    model = build_model(
        coord_route=args.coord_route,
        input_mode=args.input_mode,
        dilation=dilation,
        has_polar_skips=not args.no_polar_skips,
    ).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"route={args.coord_route} | mode={args.input_mode} | dilation={dilation} | skips={not args.no_polar_skips} | params={n_params:,}")

    ds = RadarHDDataset(args.data_root, split="train", exclude_trajs=args.exclude_trajs)
    print(f"Dataset: {len(ds):,} frames (excluded trajs: {args.exclude_trajs or 'none'})")
    loader = DataLoader(
        ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
        drop_last=True,
    )

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.steps, eta_min=1e-6)

    polar_mask = torch.ones((1, 1, 256, 512), device=device, dtype=torch.float32) if args.coord_route == "polar_decode_postproj" else None
    step = 0
    t0 = time.monotonic()
    model.train()
    while step < args.steps:
        for batch in loader:
            if step >= args.steps:
                break
            raw = batch["raw_polar"].to(device, non_blocking=True)
            lid = batch["lidar_polar"].to(device, non_blocking=True)
            logits = model(raw, geom)
            if polar_mask is not None:
                loss, wbce, dice = compute_roi_wbce_dice_loss(logits, lid, polar_mask, pos_weight=args.pos_weight)
            else:
                y_bin = compute_cartesian_target(lid, geom, thresh=args.label_thresh)
                loss, wbce, dice = compute_roi_wbce_dice_loss(logits, y_bin, geom.m_roi_256, pos_weight=args.pos_weight)

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            step += 1

            if step % args.log_every == 0 or step == args.steps:
                elapsed_m = (time.monotonic() - t0) / 60.0
                lr_now = scheduler.get_last_lr()[0]
                print(
                    f"[step {step:5d}/{args.steps}] loss={loss.item():.4f} "
                    f"wbce={wbce.item():.4f} dice={dice.item():.4f} lr={lr_now:.2e} ({elapsed_m:.1f}m)",
                    flush=True,
                )

    args.out_ckpt.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "arch": "PolarSkipNet",
            "coord_route": args.coord_route,
            "input_mode": args.input_mode,
            "dilation": dilation,
            "has_polar_skips": not args.no_polar_skips,
            "params": n_params,
            "seed": args.seed,
            "steps": args.steps,
            "model_state": model.state_dict(),
        },
        args.out_ckpt,
    )
    print(f"Saved checkpoint: {args.out_ckpt}")


if __name__ == "__main__":
    main()
