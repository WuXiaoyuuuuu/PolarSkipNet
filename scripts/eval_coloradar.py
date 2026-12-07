#!/usr/bin/env python3
"""Direct cross-dataset transfer and 5-fold Leave-One-Building-Out (LOBO) fine-tuning/eval on ColoRadar."""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from PIL import Image
import torch
from torch.utils.data import DataLoader, Dataset
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from polarskipnet import (
    RadarGeometry,
    compute_cartesian_target,
    compute_pointcloud_metrics,
    compute_roi_wbce_dice_loss,
    dual_tier_readout,
    subsample_same_k,
)
from polarskipnet.geometry import X_CENTERS_NP, Y_CENTERS_NP
from scripts.eval_radarhd import load_checkpoint, load_lidar_polar_png_xy
from scripts.train import set_seed


class ColoRadarProjectedDataset(Dataset):
    """Pre-projected 256x64 polar radar PNGs and paired 256x512 polar LiDAR PNGs.

    # ponytail: expects PNGs produced via polarskipnet.dataset.project_coloradar_heatmap;
    # add raw .zip unpacking and low-motion pose filtering here if reproducing from raw bags.
    """

    def __init__(self, scene_dirs: List[Path]):
        self.pairs: List[Tuple[str, Path, Path]] = []
        for sdir in scene_dirs:
            rdir, ldir = sdir / "radar", sdir / "lidar"
            for rp in sorted(rdir.glob("R_*.png")):
                sid = rp.stem[2:]
                lp = ldir / f"L_{sid}.png"
                if lp.is_file():
                    self.pairs.append((f"{sdir.name}_{sid}", rp, lp))

    def __len__(self) -> int:
        return len(self.pairs)

    def __getitem__(self, idx: int) -> Dict[str, object]:
        sid, rp, lp = self.pairs[idx]
        raw = np.asarray(Image.open(rp).convert("L"), dtype=np.float32) / 255.0
        lid_u8 = np.asarray(Image.open(lp).convert("L"), dtype=np.uint8)
        return {
            "sample_id": sid,
            "raw_polar": torch.from_numpy(raw).unsqueeze(0),
            "lidar_polar": torch.from_numpy((lid_u8 > 0).astype(np.float32)).unsqueeze(0),
            "lidar_path": str(lp),
        }


def build_common_roi_mask(min_r: float, max_r: float, max_az_deg: float, device: torch.device) -> torch.Tensor:
    """Common valid semicircular sector mask: x > 0, min_r <= r <= max_r, |theta| <= max_az_deg."""
    gx, gy = np.meshgrid(X_CENTERS_NP, Y_CENTERS_NP, indexing="ij")
    rg, thg = np.hypot(gx, gy), np.arctan2(gy, gx)
    m = (gx > 0.0) & (rg >= min_r) & (rg <= max_r) & (np.abs(thg) <= math.radians(max_az_deg))
    return torch.from_numpy(m.astype(np.float32)).view(1, 1, 256, 512).to(device)


def crop_common_roi(pts: np.ndarray, min_r: float, max_r: float, max_az_deg: float) -> np.ndarray:
    """Restrict metric (N, >=2) points to the ColoRadar common valid sector."""
    if len(pts) == 0:
        return np.empty((0, 2), dtype=np.float32)
    r = np.hypot(pts[:, 0], pts[:, 1])
    th = np.arctan2(pts[:, 1], pts[:, 0])
    m = (pts[:, 0] > 0.0) & (r >= min_r) & (r <= max_r) & (np.abs(th) <= math.radians(max_az_deg))
    return pts[m, :2].astype(np.float32)


def _infinite_loader(ds: Dataset, batch_size: int, num_workers: int = 2):
    loader = DataLoader(ds, batch_size=batch_size, shuffle=True, num_workers=num_workers, drop_last=True)
    while True:
        for batch in loader:
            yield batch


def _mean_opt(rows: List[dict], key: str) -> Optional[float]:
    vals = [r[key] for r in rows if r[key] is not None]
    return float(np.mean(vals)) if vals else None


@torch.inference_mode()
def eval_scene(
    model: torch.nn.Module,
    scene_dir: Path,
    geom: RadarGeometry,
    readout_mask_np: np.ndarray,
    roi_bounds: Tuple[float, float, float],
    device: torch.device,
    rcfg: dict,
    cap_k: Optional[int],
) -> dict:
    min_r, max_r, max_az = roi_bounds
    ds = ColoRadarProjectedDataset([scene_dir])
    model.eval()
    rows, capped = [], []
    for i in range(len(ds)):
        item = ds[i]
        sid = str(item["sample_id"])
        raw = item["raw_polar"].unsqueeze(0).to(device)
        prob = (torch.sigmoid(model(raw, geom).float()).squeeze().cpu().numpy()) * readout_mask_np
        pred = dual_tier_readout(
            prob,
            sample_id=sid,
            tau_hi=float(rcfg["tau_hi"]),
            tau_lo=float(rcfg["tau_lo"]),
            budget_frac=float(rcfg.get("budget_frac", 0.35)),
            weak_frac=float(rcfg.get("weak_frac", 0.15)),
            max_points=int(rcfg.get("max_points", 1750)),
            roi_mask=readout_mask_np,
        )
        pred_xy = crop_common_roi(pred, min_r, max_r, max_az)
        gt_xy = crop_common_roi(load_lidar_polar_png_xy(Path(str(item["lidar_path"]))), min_r, max_r, max_az)
        rows.append(compute_pointcloud_metrics(pred_xy, gt_xy, thresholds=(0.20, 0.30), far_range_m=5.0))
        if cap_k is not None and cap_k > 0:
            p_cap = subsample_same_k(pred_xy, min(len(pred_xy), cap_k), sample_id=sid)
            capped.append(compute_pointcloud_metrics(p_cap, gt_xy, thresholds=(0.20,), far_range_m=5.0))

    out = {
        "n_frames": len(rows),
        "empty_frames": sum(1 for r in rows if r["pts"] == 0),
        "points": _mean_opt(rows, "pts"),
        "cd": _mean_opt(rows, "cd"),
        "mhd": _mean_opt(rows, "mhd"),
        "f1_20cm": _mean_opt(rows, "f1_20cm"),
        "f1_30cm": _mean_opt(rows, "f1_30cm"),
        "recall_ge5m": _mean_opt(rows, "far_recall"),
    }
    if capped:
        out["capped_f1_20cm"] = _mean_opt(capped, "f1_20cm")
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="ColoRadar direct transfer and 5-fold LOBO eval for PolarSkipNet.")
    parser.add_argument("--config", type=Path, default=REPO_ROOT / "configs/coloradar.yaml")
    parser.add_argument("--projected-root", type=Path, required=True, help="Root with <scene>/{train,eval}/{radar,lidar}.")
    parser.add_argument("--ckpt", type=Path, required=True, help="RadarHD pretrained PolarSkipNet checkpoint (.pth).")
    parser.add_argument("--mode", choices=["zeroshot", "lobo"], default="zeroshot")
    parser.add_argument("--seed", type=int, default=45)
    parser.add_argument("--cap-k", type=int, default=0, help="Optional post-hoc point cap (e.g. 945).")
    parser.add_argument("--out-json", type=Path, default=None)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    dcfg = cfg["dataset"]
    scenes = list(dcfg["scenes"])
    min_r = float(dcfg["min_range_m"])
    max_r = float(dcfg["max_range_m"])
    max_az = float(dcfg["max_azimuth_deg"])
    roi_bounds = (min_r, max_r, max_az)

    device = torch.device(args.device)
    geom = RadarGeometry(device=device)
    m_roi_cr = build_common_roi_mask(min_r, max_r, max_az, device)
    m_roi_cr_np = m_roi_cr.squeeze().cpu().numpy().astype(bool)
    cap_k = args.cap_k if args.cap_k > 0 else None

    per_scene: Dict[str, dict] = {}
    if args.mode == "zeroshot":
        model = load_checkpoint(args.ckpt, device)
        rcfg = cfg["zero_shot"]["readout"]
        for sc in scenes:
            per_scene[sc] = eval_scene(
                model, args.projected_root / sc / "eval", geom, geom.m_roi_256_np, roi_bounds, device, rcfg, cap_k
            )
    else:
        lcfg = cfg["lobo_finetune"]
        rcfg = lcfg["readout"]
        steps, batch_size = int(lcfg["steps"]), int(lcfg["batch_size"])
        lr, wd = float(lcfg["lr"]), float(lcfg["weight_decay"])
        for held_out in scenes:
            set_seed(args.seed)
            src_scenes = [s for s in scenes if s != held_out]
            per_src = max(1, batch_size // len(src_scenes))
            src_iters = [
                _infinite_loader(ColoRadarProjectedDataset([args.projected_root / s / "train"]), per_src)
                for s in src_scenes
            ]
            model = load_checkpoint(args.ckpt, device).train()
            opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=1e-6)
            for _ in range(steps):
                batches = [next(it) for it in src_iters]
                raw = torch.cat([b["raw_polar"] for b in batches], dim=0).to(device)
                lid = torch.cat([b["lidar_polar"] for b in batches], dim=0).to(device)
                y_bin = compute_cartesian_target(lid, geom)
                loss, _, _ = compute_roi_wbce_dice_loss(model(raw, geom), y_bin, m_roi_cr, pos_weight=3.0)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                sched.step()
            per_scene[held_out] = eval_scene(
                model, args.projected_root / held_out / "eval", geom, m_roi_cr_np, roi_bounds, device, rcfg, cap_k
            )

    metric_keys = ("points", "cd", "mhd", "f1_20cm", "f1_30cm", "recall_ge5m")
    macro = {k: _mean_opt(list(per_scene.values()), k) for k in metric_keys}
    summary = {"mode": args.mode, "seed": args.seed, "per_scene": per_scene, "macro_mean": macro}
    text = json.dumps(summary, indent=2)
    print(text)
    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()
