"""Deterministic high-low dual-threshold readout for recovering far-field walls without retraining."""

from __future__ import annotations

import hashlib
import math
from typing import Optional

import numpy as np

from .geometry import GRID_H, GRID_W, build_cart_grid, indices_to_metric_points

_, _DEFAULT_ROI_256_T, _ = build_cart_grid(GRID_H, GRID_W)
_DEFAULT_ROI_256_NP = _DEFAULT_ROI_256_T.squeeze().numpy().astype(bool)


def _deterministic_seed(key: str) -> int:
    return int.from_bytes(hashlib.blake2b(key.encode("utf-8"), digest_size=8).digest(), "little")


def dual_tier_readout(
    prob_map: np.ndarray,
    sample_id: str = "0",
    tau_hi: float = 0.006,
    tau_lo: float = 0.002,
    budget_frac: float = 0.35,
    weak_frac: float = 0.15,
    max_points: int = 1750,
    roi_mask: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Extract a 2D metric point cloud from continuous Cartesian occupancy responses.

    This readout is 100% deterministic and RNG-free: high-response pixels are
    ranked by descending response score, while weak-response pixels are selected
    by equal-stride indexing along the sorted weak-response support.

    Args:
        prob_map: (256, 512) float occupancy response map in [0, 1].
        sample_id: kept for backward API compatibility (unused; readout is fully deterministic).
        tau_hi: high-response threshold (0.006 for RadarHD, 0.30 for ColoRadar LOBO).
        tau_lo: weak-response lower bound (0.002 for RadarHD, 0.10 for ColoRadar LOBO).
        budget_frac: density coefficient d (0.35 default, 0.25 compact mode).
        weak_frac: fraction rho_w reserved for weak-response equal-stride selection (default: 0.15).
        max_points: maximum per-frame point budget K_max (default: 1750).
        roi_mask: optional (256, 512) boolean valid semicircular ROI mask.
    Returns:
        (N, 3) float32 metric points [x, y, 0].
    """
    del sample_id
    mask = _DEFAULT_ROI_256_NP if roi_mask is None else (roi_mask > 0.5)
    p_roi = np.where(mask, prob_map, -1.0).reshape(-1)
    main_idx = np.flatnonzero(p_roi >= tau_hi)
    k0 = int(main_idx.size)
    if k0 == 0:
        return np.empty((0, 3), dtype=np.float32)

    budget_k = min(max(1, math.floor(budget_frac * k0)), max_points)
    weak_idx = np.flatnonzero((p_roi >= tau_lo) & (p_roi < tau_hi))
    n_sw = int(weak_idx.size)
    n_weak = min(math.floor(weak_frac * budget_k), n_sw) if (tau_lo < tau_hi and weak_frac > 0.0) else 0
    keep_main = min(k0, budget_k - n_weak)

    if keep_main >= k0:
        sel_main = main_idx
    else:
        scores = p_roi[main_idx]
        sel_main = np.sort(main_idx[np.argpartition(scores, -keep_main)[-keep_main:]])

    parts = [sel_main]
    if n_weak > 0:
        pos = np.linspace(0, n_sw - 1, n_weak, dtype=np.int64)
        sel_weak = weak_idx[pos]
        parts.append(sel_weak)

    sel = np.concatenate(parts)
    return indices_to_metric_points(sel // GRID_W, sel % GRID_W)


def single_threshold_readout(
    prob_map: np.ndarray,
    thresh: float = 0.30,
    roi_mask: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Extract all valid ROI pixels with prob_map >= thresh."""
    mask = _DEFAULT_ROI_256_NP if roi_mask is None else (roi_mask > 0.5)
    sel = np.flatnonzero(np.where(mask, prob_map, -1.0).reshape(-1) >= thresh)
    return indices_to_metric_points(sel // GRID_W, sel % GRID_W)


def subsample_same_k(points: np.ndarray, target_k: int, sample_id: str = "0") -> np.ndarray:
    """Deterministic per-frame subsampling to target_k points for strict Same-K evaluation."""
    if len(points) <= target_k:
        return points
    if target_k <= 0:
        return np.empty((0, 3), dtype=np.float32)
    rng = np.random.Generator(np.random.PCG64(_deterministic_seed(f"samek_{sample_id}")))
    idx = np.sort(rng.choice(len(points), size=target_k, replace=False))
    return points[idx]
