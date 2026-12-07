"""Exact voxel-center polar <-> Cartesian inverse geometric mapping for PolarSkipNet."""

from __future__ import annotations

import math
from typing import Tuple

import numpy as np
import torch

MAX_RANGE_M = 10.8
GRID_H = 256
GRID_W = 512
POLAR_R_BINS = 256
POLAR_AZ_BINS = 64

X_CENTERS_NP = (np.arange(GRID_H, dtype=np.float32) + 0.5) * (MAX_RANGE_M / GRID_H)
Y_CENTERS_NP = (np.arange(GRID_W, dtype=np.float32) + 0.5 - GRID_W / 2.0) * (2.0 * MAX_RANGE_M / GRID_W)
DX_M = float(X_CENTERS_NP[1] - X_CENTERS_NP[0])
DY_M = float(Y_CENTERS_NP[1] - Y_CENTERS_NP[0])


def build_cart_grid(
    height: int,
    width: int,
    max_range_m: float = MAX_RANGE_M,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build normalized inverse Cartesian sampling grids aligned to exact voxel centers.

    Returns:
        grid: (1, H, W, 2) normalized grid for F.grid_sample from polar (r, theta).
        m_roi: (1, 1, H, W) boolean semicircular field-of-view mask (r <= max_range_m).
        coord: (3, H, W) normalized [r / max_range_m, sin(theta), cos(theta)].
    """
    x = (torch.arange(height, dtype=torch.float32) + 0.5) * (max_range_m / height)
    y = (torch.arange(width, dtype=torch.float32) + 0.5 - width / 2.0) * (2.0 * max_range_m / width)
    gx, gy = torch.meshgrid(x, y, indexing="ij")
    r = torch.hypot(gx, gy)
    theta = torch.atan2(gy, gx)

    norm_x = theta / (math.pi / 2.0)
    norm_y = 2.0 * (r / max_range_m) - 1.0
    grid = torch.stack([norm_x, norm_y], dim=-1).unsqueeze(0)
    m_roi = (r <= max_range_m).view(1, 1, height, width)
    coord = torch.stack([r / max_range_m, torch.sin(theta), torch.cos(theta)], dim=0)
    return grid, m_roi, coord


def build_polar_geo_channels(
    r_bins: int = POLAR_R_BINS,
    az_bins: int = POLAR_AZ_BINS,
    max_range_m: float = MAX_RANGE_M,
) -> torch.Tensor:
    """Precompute [r / max_range_m, cos(theta), sin(theta)] on the 256x64 polar grid."""
    r_pol = (torch.arange(r_bins, dtype=torch.float32) + 0.5) * (max_range_m / r_bins)
    th_pol = (torch.arange(az_bins, dtype=torch.float32) + 0.5 - az_bins / 2.0) * (math.pi / az_bins)
    gr, gth = torch.meshgrid(r_pol, th_pol, indexing="ij")
    return torch.stack([gr / max_range_m, torch.cos(gth), torch.sin(gth)], dim=0)


def indices_to_metric_points(rows: np.ndarray, cols: np.ndarray) -> np.ndarray:
    """Convert full-resolution Cartesian grid indices (row, col) to (N, 3) [x, y, 0] metric points."""
    if len(rows) == 0:
        return np.empty((0, 3), dtype=np.float32)
    x = X_CENTERS_NP[rows]
    y = Y_CENTERS_NP[cols]
    z = np.zeros_like(x, dtype=np.float32)
    return np.column_stack([x, y, z]).astype(np.float32)


class RadarGeometry:
    """Precomputed device-resident coordinate grids and ROI masks for PolarSkipNet."""

    def __init__(
        self,
        device: torch.device | str = "cpu",
        max_range_m: float = MAX_RANGE_M,
        dtype: torch.dtype = torch.float32,
    ):
        self.device = torch.device(device)
        self.max_range_m = float(max_range_m)

        g256, m256, _ = build_cart_grid(256, 512, max_range_m)
        g128, m128, _ = build_cart_grid(128, 256, max_range_m)
        g64, m64, _ = build_cart_grid(64, 128, max_range_m)
        pgeo = build_polar_geo_channels(POLAR_R_BINS, POLAR_AZ_BINS, max_range_m)

        self.cart_grid_256 = g256.to(device=self.device, dtype=dtype)
        self.cart_grid_128 = g128.to(device=self.device, dtype=dtype)
        self.cart_grid_64 = g64.to(device=self.device, dtype=dtype)
        self.m_roi_256 = m256.to(device=self.device)
        self.m_roi_128 = m128.to(device=self.device)
        self.m_roi_64 = m64.to(device=self.device)
        self.m_roi_256_np = m256.squeeze().cpu().numpy().astype(bool)
        self.polar_geo_channels = pgeo.to(device=self.device, dtype=dtype)

    def to(self, device: torch.device | str | None = None, dtype: torch.dtype | None = None) -> "RadarGeometry":
        target_dev = self.device if device is None else torch.device(device)
        target_dt = self.cart_grid_256.dtype if dtype is None else dtype
        return RadarGeometry(device=target_dev, max_range_m=self.max_range_m, dtype=target_dt)
