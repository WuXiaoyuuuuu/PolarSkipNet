#!/usr/bin/env python3
"""Downstream 2D point-to-point ICP registration, self-pose ATE RMSE, and 2D occupancy grid mapping (Table 2)."""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import open3d as o3d
from PIL import Image
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from polarskipnet import RadarGeometry, dual_tier_readout
from scripts.eval_radarhd import load_checkpoint, load_lidar_polar_png_xy, load_pcd_xy


def _pts_to_pcd(pts: np.ndarray) -> o3d.geometry.PointCloud:
    pcd = o3d.geometry.PointCloud()
    if len(pts) > 0:
        pcd.points = o3d.utility.Vector3dVector(np.column_stack([pts[:, :2], np.zeros(len(pts))]).astype(np.float64))
    return pcd


def icp_pair(src: np.ndarray, dst: np.ndarray, max_corr: float = 0.30) -> Tuple[bool, np.ndarray]:
    """Run 2D point-to-point ICP with fixed convergence gate (fitness >= 0.30, RMSE < 0.20 m)."""
    if len(src) < 10 or len(dst) < 10:
        return False, np.eye(4)
    reg = o3d.pipelines.registration.registration_icp(
        _pts_to_pcd(src),
        _pts_to_pcd(dst),
        max_corr,
        np.eye(4),
        o3d.pipelines.registration.TransformationEstimationPointToPoint(),
        o3d.pipelines.registration.ICPConvergenceCriteria(max_iteration=50),
    )
    return bool(reg.fitness >= 0.30 and reg.inlier_rmse < 0.20), reg.transformation


def rasterize_occupancy(
    pts_world_list: List[np.ndarray],
    bounds: Tuple[float, float, float, float],
    res: float = 0.10,
) -> np.ndarray:
    """Accumulate per-frame occupancy hits on a 0.10 m 2D grid (at most 1 hit per cell per frame)."""
    xmin, xmax, ymin, ymax = bounds
    nx, ny = int(np.ceil((xmax - xmin) / res)), int(np.ceil((ymax - ymin) / res))
    counts = np.zeros((nx, ny), dtype=np.int32)
    for pts in pts_world_list:
        if len(pts) == 0:
            continue
        ix = np.floor((pts[:, 0] - xmin) / res).astype(np.int64)
        iy = np.floor((pts[:, 1] - ymin) / res).astype(np.int64)
        mask = (ix >= 0) & (ix < nx) & (iy >= 0) & (iy < ny)
        if mask.any():
            counts.flat[np.unique(ix[mask] * ny + iy[mask])] += 1
    return counts


def occupancy_metrics(pred_grid: np.ndarray, gt_grid: np.ndarray) -> Dict[str, float]:
    inter = int(np.logical_and(pred_grid, gt_grid).sum())
    union = int(np.logical_or(pred_grid, gt_grid).sum())
    tp_fp, tp_fn = int(pred_grid.sum()), int(gt_grid.sum())
    return {
        "iou": float(inter / union) if union > 0 else 0.0,
        "precision": float(inter / tp_fp) if tp_fp > 0 else 0.0,
        "recall": float(inter / tp_fn) if tp_fn > 0 else 0.0,
    }


def ate_rmse_xy(pred_poses: List[np.ndarray], gt_poses: List[np.ndarray]) -> float:
    """Compute 2D Absolute Trajectory Error (ATE RMSE in meters) from initial-aligned pose chains."""
    errs = [float(np.hypot(p[0, 3] - g[0, 3], p[1, 3] - g[1, 3])) for p, g in zip(pred_poses, gt_poses)]
    return float(np.sqrt(np.mean(np.square(errs)))) if errs else 0.0


@torch.inference_mode()
def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate sequential ICP, self-pose ATE, and 2D mapping.")
    parser.add_argument("--data-root", type=Path, required=True, help="RadarHD dataset_5 root.")
    parser.add_argument("--ckpt", type=Path, required=True, help="PolarSkipNet checkpoint (.pth).")
    parser.add_argument("--gt-pcd-dir", type=Path, default=None, help="Optional official 120_*_label.pcd directory.")
    parser.add_argument("--traj", type=str, default=None, help="Optional single trajectory ID (omit for all 19).")
    parser.add_argument("--icp-pairs", type=int, default=100, help="Uniformly sampled triplets per trajectory for pairwise ICP (default: 100, 1,900 total across 19 trajectories).")
    parser.add_argument("--map-frames", type=int, default=120, help="Contiguous frames per trajectory for self-pose ATE and mapping (default: 120).")
    parser.add_argument("--hit-thresh", type=int, default=5, help="Occupancy hit threshold (default: 5).")
    parser.add_argument("--tau-hi", type=float, default=0.006)
    parser.add_argument("--tau-lo", type=float, default=0.002)
    parser.add_argument("--budget-frac", type=float, default=0.35)
    parser.add_argument("--weak-frac", type=float, default=0.15)
    parser.add_argument("--max-points", type=int, default=1750)
    parser.add_argument("--out-json", type=Path, default=None)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    device = torch.device(args.device)
    geom = RadarGeometry(device=device)
    model = load_checkpoint(args.ckpt, device)

    radar_dir = args.data_root / "test" / "radar"
    lidar_dir = args.data_root / "test" / "lidar"
    by_traj: Dict[str, List[Tuple[int, str]]] = defaultdict(list)
    for p in sorted(radar_dir.glob("R_*.png")):
        sid = p.stem[2:]
        tr, idx_s = sid.split("_")
        if args.traj and tr != args.traj:
            continue
        by_traj[tr].append((int(idx_s), sid))

    t1_dt, t1_dyaw, t2_dt, t2_dyaw = [], [], [], []
    t1_total = t1_conv = t2_total = t2_conv = 0
    per_traj_map: Dict[str, Dict[str, float]] = {}

    for tr in sorted(by_traj):
        all_frames = sorted(by_traj[tr])
        if not all_frames:
            continue
        map_frames = all_frames[: args.map_frames]
        idx_map = {idx: sid for idx, sid in all_frames}
        valid_starts = [idx for idx, _ in all_frames if (idx + 1) in idx_map and (idx + 2) in idx_map]
        if args.icp_pairs > 0 and valid_starts:
            sel_pos = np.unique(np.linspace(0, len(valid_starts) - 1, min(args.icp_pairs, len(valid_starts)), dtype=int))
            triplets = [(idx_map[valid_starts[p]], idx_map[valid_starts[p] + 1], idx_map[valid_starts[p] + 2]) for p in sel_pos]
        else:
            triplets = [(map_frames[i][1], map_frames[i + 1][1], map_frames[i + 2][1]) for i in range(max(0, len(map_frames) - 2))]

        needed_sids = {sid for _, sid in map_frames}
        for a, b, c in triplets:
            needed_sids.update((a, b, c))

        preds, gts = {}, {}
        for sid in sorted(needed_sids):
            raw = np.asarray(Image.open(radar_dir / f"R_{sid}.png").convert("L"), dtype=np.float32) / 255.0
            if args.gt_pcd_dir is not None:
                gts[sid] = load_pcd_xy(args.gt_pcd_dir / f"120_{sid}_label.pcd")
            else:
                gts[sid] = load_lidar_polar_png_xy(lidar_dir / f"L_{sid}.png")
            prob = model.predict_prob(torch.from_numpy(raw).view(1, 1, *raw.shape).to(device), geom).squeeze().cpu().numpy()
            preds[sid] = dual_tier_readout(
                prob,
                sample_id=sid,
                tau_hi=args.tau_hi,
                tau_lo=args.tau_lo,
                budget_frac=args.budget_frac,
                weak_frac=args.weak_frac,
                max_points=args.max_points,
                roi_mask=geom.m_roi_256_np,
            )[:, :2]

        for s0, s1, s2 in triplets:
            ok_gt1, t_gt1 = icp_pair(gts[s1], gts[s0])
            if ok_gt1:
                t1_total += 1
                ok_p1, t_p1 = icp_pair(preds[s1], preds[s0])
                if ok_p1:
                    t1_conv += 1
                    dt = np.linalg.inv(t_gt1) @ t_p1
                    t1_dt.append(float(np.hypot(dt[0, 3], dt[1, 3])) * 100.0)
                    t1_dyaw.append(float(abs(np.degrees(np.arctan2(dt[1, 0], dt[0, 0])))))
            ok_gt2, t_gt2 = icp_pair(gts[s2], gts[s0])
            if ok_gt2:
                t2_total += 1
                ok_p2, t_p2 = icp_pair(preds[s2], preds[s0])
                if ok_p2:
                    t2_conv += 1
                    dt = np.linalg.inv(t_gt2) @ t_p2
                    t2_dt.append(float(np.hypot(dt[0, 3], dt[1, 3])) * 100.0)
                    t2_dyaw.append(float(abs(np.degrees(np.arctan2(dt[1, 0], dt[0, 0])))))

        sids = [sid for _, sid in map_frames]
        gt_poses, pred_poses = [np.eye(4)], [np.eye(4)]
        for i in range(len(sids) - 1):
            ok_gt, t_gt = icp_pair(gts[sids[i + 1]], gts[sids[i]])
            gt_poses.append(gt_poses[-1] @ (t_gt if ok_gt else np.eye(4)))
            ok_p, t_p = icp_pair(preds[sids[i + 1]], preds[sids[i]])
            pred_poses.append(pred_poses[-1] @ (t_p if ok_p else np.eye(4)))

        w_gt = [gts[s] @ gt_poses[i][:2, :2].T + gt_poses[i][:2, 3] for i, s in enumerate(sids)]
        w_self = [preds[s] @ pred_poses[i][:2, :2].T + pred_poses[i][:2, 3] for i, s in enumerate(sids)]
        w_ref = [preds[s] @ gt_poses[i][:2, :2].T + gt_poses[i][:2, 3] for i, s in enumerate(sids)]
        cat = np.concatenate(w_gt + w_self + w_ref, axis=0)
        bounds = (float(cat[:, 0].min() - 0.5), float(cat[:, 0].max() + 0.5), float(cat[:, 1].min() - 0.5), float(cat[:, 1].max() + 0.5))
        gt_occ = rasterize_occupancy(w_gt, bounds) >= 1
        self_m = occupancy_metrics(rasterize_occupancy(w_self, bounds) >= args.hit_thresh, gt_occ)
        ref_m = occupancy_metrics(rasterize_occupancy(w_ref, bounds) >= args.hit_thresh, gt_occ)
        per_traj_map[tr] = {
            "ate_rmse_m": ate_rmse_xy(pred_poses, gt_poses),
            "self_iou": self_m["iou"],
            "self_precision": self_m["precision"],
            "self_recall": self_m["recall"],
            "ref_iou": ref_m["iou"],
        }

    summary = {
        "n_trajs": len(per_traj_map),
        "adj_icp_cm": float(np.mean(t1_dt)) if t1_dt else None,
        "adj_icp_deg": float(np.mean(t1_dyaw)) if t1_dyaw else None,
        "adj_conv_rate": float(t1_conv / t1_total) if t1_total else None,
        "stride2_icp_cm": float(np.mean(t2_dt)) if t2_dt else None,
        "stride2_icp_deg": float(np.mean(t2_dyaw)) if t2_dyaw else None,
        "stride2_conv_rate": float(t2_conv / t2_total) if t2_total else None,
        "self_ate_rmse_m": float(np.mean([v["ate_rmse_m"] for v in per_traj_map.values()])) if per_traj_map else None,
        "self_map_iou": float(np.mean([v["self_iou"] for v in per_traj_map.values()])) if per_traj_map else None,
        "self_map_precision": float(np.mean([v["self_precision"] for v in per_traj_map.values()])) if per_traj_map else None,
        "self_map_recall": float(np.mean([v["self_recall"] for v in per_traj_map.values()])) if per_traj_map else None,
        "ref_map_iou": float(np.mean([v["ref_iou"] for v in per_traj_map.values()])) if per_traj_map else None,
        "per_traj": per_traj_map,
    }
    text = json.dumps(summary, indent=2)
    print(text)
    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()
