"""PolarSkipNet architecture: 5-channel PolarSkip Encoder + Inverse P->C + Isotropic Cartesian U-Net (2.32M params)."""

from __future__ import annotations

import math
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .geometry import RadarGeometry


class ResBlock(nn.Module):
    """Standard GroupNorm + GELU residual block."""

    def __init__(self, channels: int):
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, 3, padding=1)
        self.gn1 = nn.GroupNorm(min(8, channels), channels)
        self.act = nn.GELU()
        self.conv2 = nn.Conv2d(channels, channels, 3, padding=1)
        self.gn2 = nn.GroupNorm(min(8, channels), channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        res = x
        x = self.act(self.gn1(self.conv1(x)))
        x = self.gn2(self.conv2(x))
        return self.act(x + res)


class DilatedResBlock(nn.Module):
    """Residual block dilated along azimuth (dilation=(1, 2)) to bridge far-field beam spacing."""

    def __init__(self, channels: int, dilation: Tuple[int, int] = (1, 2)):
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, 3, padding=dilation, dilation=dilation)
        self.gn1 = nn.GroupNorm(min(8, channels), channels)
        self.act = nn.GELU()
        self.conv2 = nn.Conv2d(channels, channels, 3, padding=dilation, dilation=dilation)
        self.gn2 = nn.GroupNorm(min(8, channels), channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        res = x
        x = self.act(self.gn1(self.conv1(x)))
        x = self.gn2(self.conv2(x))
        return self.act(x + res)


class PolarSkipEncoder(nn.Module):
    """Lightweight polar-domain encoder (0.18M params) preserving all 64 azimuth bins."""

    def __init__(self, in_channels: int = 5, dilation: Tuple[int, int] = (1, 2)):
        super().__init__()
        self.enc0 = nn.Sequential(
            nn.Conv2d(in_channels, 32, 3, padding=1),
            nn.GroupNorm(4, 32),
            nn.GELU(),
            DilatedResBlock(32, dilation=dilation),
        )
        self.enc1 = nn.Sequential(
            nn.Conv2d(32, 48, 3, stride=(2, 1), padding=1),
            nn.GroupNorm(8, 48),
            nn.GELU(),
            DilatedResBlock(48, dilation=dilation),
        )
        self.enc2 = nn.Sequential(
            nn.Conv2d(48, 64, 3, stride=(2, 1), padding=1),
            nn.GroupNorm(8, 64),
            nn.GELU(),
            DilatedResBlock(64, dilation=dilation),
        )

    def forward(self, polar_x: torch.Tensor, geom: RadarGeometry) -> Dict[str, torch.Tensor]:
        p0 = self.enc0(polar_x)  # (B, 32, 256, 64)
        p1 = self.enc1(p0)       # (B, 48, 128, 64)
        p2 = self.enc2(p1)       # (B, 64,  64, 64)

        b = polar_x.shape[0]
        g256 = geom.cart_grid_256.expand(b, -1, -1, -1)
        g128 = geom.cart_grid_128.expand(b, -1, -1, -1)
        g64 = geom.cart_grid_64.expand(b, -1, -1, -1)

        s256 = F.grid_sample(p0, g256, mode="bilinear", padding_mode="zeros", align_corners=True) * geom.m_roi_256
        s128 = F.grid_sample(p1, g128, mode="bilinear", padding_mode="zeros", align_corners=True) * geom.m_roi_128
        s64 = F.grid_sample(p2, g64, mode="bilinear", padding_mode="zeros", align_corners=True) * geom.m_roi_64
        return {"s256": s256, "s128": s128, "s64": s64}


class CartesianUNetDecoder(nn.Module):
    """Isotropic metric Cartesian multi-scale U-Net decoder (2.14M params)."""

    def __init__(self, in_channels: int = 64, has_polar_skips: bool = True):
        super().__init__()
        self.has_polar_skips = has_polar_skips

        self.mix = nn.Sequential(
            nn.Conv2d(in_channels, 64, 3, padding=1),
            nn.GroupNorm(8, 64),
            nn.GELU(),
            nn.Conv2d(64, 64, 3, padding=1),
            nn.GroupNorm(8, 64),
            nn.GELU(),
        )

        c64, c32, c16, c128, c256 = 64, 96, 128, 48, 24

        self.enc64 = nn.Sequential(ResBlock(c64), ResBlock(c64))
        self.down32 = nn.Sequential(nn.Conv2d(c64, c32, 3, stride=2, padding=1), nn.GroupNorm(8, c32), nn.GELU())
        self.enc32 = nn.Sequential(ResBlock(c32), ResBlock(c32))
        self.down16 = nn.Sequential(nn.Conv2d(c32, c16, 3, stride=2, padding=1), nn.GroupNorm(8, c16), nn.GELU())
        self.bottleneck = nn.Sequential(ResBlock(c16), ResBlock(c16))

        self.up32 = nn.Sequential(
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
            nn.Conv2d(c16, c32, 3, padding=1),
            nn.GroupNorm(8, c32),
            nn.GELU(),
        )
        self.dec32_fuse = nn.Sequential(nn.Conv2d(c32 * 2, c32, 1), nn.GroupNorm(8, c32), nn.GELU())
        self.dec32 = nn.Sequential(ResBlock(c32), ResBlock(c32))

        self.up64 = nn.Sequential(
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
            nn.Conv2d(c32, c64, 3, padding=1),
            nn.GroupNorm(8, c64),
            nn.GELU(),
        )
        fuse64_in = c64 * 2 + (64 if has_polar_skips else 0)
        self.dec64_fuse = nn.Sequential(nn.Conv2d(fuse64_in, c64, 1), nn.GroupNorm(8, c64), nn.GELU())
        self.dec64 = nn.Sequential(ResBlock(c64), ResBlock(c64))

        self.up128 = nn.Sequential(
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
            nn.Conv2d(c64, c128, 3, padding=1),
            nn.GroupNorm(8, c128),
            nn.GELU(),
        )
        fuse128_in = c128 + (48 if has_polar_skips else 0)
        self.dec128_fuse = (
            nn.Sequential(nn.Conv2d(fuse128_in, c128, 1), nn.GroupNorm(8, c128), nn.GELU())
            if has_polar_skips
            else nn.Identity()
        )
        self.dec128 = nn.Sequential(ResBlock(c128), ResBlock(c128))

        self.up256 = nn.Sequential(
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
            nn.Conv2d(c128, c256, 3, padding=1),
            nn.GroupNorm(4, c256),
            nn.GELU(),
        )
        fuse256_in = c256 + (32 if has_polar_skips else 0)
        self.dec256_fuse = (
            nn.Sequential(nn.Conv2d(fuse256_in, c256, 1), nn.GroupNorm(4, c256), nn.GELU())
            if has_polar_skips
            else nn.Identity()
        )
        self.dec256 = nn.Sequential(ResBlock(c256), ResBlock(c256))
        self.head = nn.Conv2d(c256, 1, 1)

    def forward(self, x: torch.Tensor, polar_skips: Optional[Dict[str, torch.Tensor]] = None) -> torch.Tensor:
        x64 = self.mix(x)
        feat64 = self.enc64(x64)
        feat32 = self.enc32(self.down32(feat64))
        feat16 = self.bottleneck(self.down16(feat32))

        up32 = self.up32(feat16)
        dec32 = self.dec32(self.dec32_fuse(torch.cat([up32, feat32], dim=1)))

        up64 = self.up64(dec32)
        if self.has_polar_skips and polar_skips is not None and "s64" in polar_skips:
            dec64 = self.dec64_fuse(torch.cat([up64, feat64, polar_skips["s64"]], dim=1))
        else:
            dec64 = self.dec64_fuse(torch.cat([up64, feat64], dim=1))
        dec64 = self.dec64(dec64)

        up128 = self.up128(dec64)
        if self.has_polar_skips and polar_skips is not None and "s128" in polar_skips:
            dec128 = self.dec128_fuse(torch.cat([up128, polar_skips["s128"]], dim=1))
        else:
            dec128 = up128
        dec128 = self.dec128(dec128)

        up256 = self.up256(dec128)
        if self.has_polar_skips and polar_skips is not None and "s256" in polar_skips:
            dec256 = self.dec256_fuse(torch.cat([up256, polar_skips["s256"]], dim=1))
        else:
            dec256 = up256
        dec256 = self.dec256(dec256)
        return self.head(dec256)


class PolarSkipNet(nn.Module):
    """End-to-end lightweight single-frame 2D mmWave radar reconstruction network (2.32M params).

    Supports full 5-channel input as well as 1-ch / 2-ch / 4-ch input ablations and
    structural ablations (azimuth dilation and multi-scale polar skips).
    """

    def __init__(
        self,
        input_mode: str = "5ch",
        dilation: Tuple[int, int] = (1, 2),
        has_polar_skips: bool = True,
    ):
        super().__init__()
        mode_to_ch = {"1ch": 1, "2ch": 2, "4ch": 4, "5ch": 5}
        if input_mode not in mode_to_ch:
            raise ValueError(f"Unsupported input_mode={input_mode!r}; expected one of {tuple(mode_to_ch)}")
        self.input_mode = input_mode
        self.has_polar_skips = has_polar_skips

        self.polar_stem = PolarSkipEncoder(in_channels=mode_to_ch[input_mode], dilation=dilation)
        self.decoder = CartesianUNetDecoder(in_channels=64, has_polar_skips=has_polar_skips)

    def build_polar_input(self, raw_polar_img: torch.Tensor, geom: RadarGeometry) -> torch.Tensor:
        """Construct the configured polar input tensor from raw intensity (B, 1, 256, 64) in [0, 1]."""
        b = raw_polar_img.shape[0]
        if self.input_mode == "1ch":
            return raw_polar_img
        if self.input_mode == "2ch":
            ch_log = torch.log1p(raw_polar_img * 255.0) / math.log1p(255.0)
            return torch.cat([ch_log, raw_polar_img], dim=1)
        coords = geom.polar_geo_channels.unsqueeze(0).expand(b, -1, -1, -1)
        if self.input_mode == "4ch":
            return torch.cat([raw_polar_img, coords], dim=1)
        ch_log = torch.log1p(raw_polar_img * 255.0) / math.log1p(255.0)
        return torch.cat([ch_log, raw_polar_img, coords], dim=1)

    def forward(self, raw_polar_img: torch.Tensor, geom: RadarGeometry) -> torch.Tensor:
        polar_x = self.build_polar_input(raw_polar_img, geom)
        skips = self.polar_stem(polar_x, geom)
        return self.decoder(skips["s64"], polar_skips=skips if self.has_polar_skips else None)

    @torch.inference_mode()
    def predict_prob(self, raw_polar_img: torch.Tensor, geom: RadarGeometry) -> torch.Tensor:
        """Predict ROI-masked Cartesian occupancy probability map in [0, 1] with shape (B, 1, 256, 512)."""
        logits = self.forward(raw_polar_img, geom)
        return torch.sigmoid(logits.float()) * geom.m_roi_256.float()
