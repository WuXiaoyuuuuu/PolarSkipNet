"""PolarSkipNet: Lightweight Real-Time Single-Frame 2D mmWave Radar Point Cloud Reconstruction."""

from .geometry import (
    DX_M,
    DY_M,
    GRID_H,
    GRID_W,
    MAX_RANGE_M,
    POLAR_AZ_BINS,
    POLAR_R_BINS,
    RadarGeometry,
    build_cart_grid,
    build_polar_geo_channels,
    indices_to_metric_points,
)
from .loss import compute_cartesian_target, compute_roi_wbce_dice_loss
from .metrics import compute_pointcloud_metrics
from .model import (
    COORD_ROUTES,
    CartesianUNetDecoder,
    DilatedResBlock,
    InputInterpCartUNet,
    PlainResUNet2D,
    PolarDecodePostProjUNet,
    PolarSkipEncoder,
    PolarSkipNet,
    ResBlock,
    build_model,
)
from .readout import dual_tier_readout, single_threshold_readout, subsample_same_k

__all__ = [
    "MAX_RANGE_M",
    "GRID_H",
    "GRID_W",
    "POLAR_R_BINS",
    "POLAR_AZ_BINS",
    "DX_M",
    "DY_M",
    "RadarGeometry",
    "build_cart_grid",
    "build_polar_geo_channels",
    "indices_to_metric_points",
    "COORD_ROUTES",
    "ResBlock",
    "DilatedResBlock",
    "PolarSkipEncoder",
    "CartesianUNetDecoder",
    "PolarSkipNet",
    "PlainResUNet2D",
    "InputInterpCartUNet",
    "PolarDecodePostProjUNet",
    "build_model",
    "compute_cartesian_target",
    "compute_roi_wbce_dice_loss",
    "dual_tier_readout",
    "single_threshold_readout",
    "subsample_same_k",
    "compute_pointcloud_metrics",
]
