#!/usr/bin/env python3
"""Comprehensive smoke & integrity test suite for PolarSkipNet."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from polarskipnet import (
    PolarSkipNet,
    RadarGeometry,
    compute_cartesian_target,
    compute_pointcloud_metrics,
    compute_roi_wbce_dice_loss,
    dual_tier_readout,
    subsample_same_k,
)
from scripts.eval_cacfar2d import detect_cacfar_2d


def run_all_tests() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    geom = RadarGeometry(device=device)

    # 1. Exact architecture & parameter count
    model = PolarSkipNet().to(device)
    total_params = sum(p.numel() for p in model.parameters())
    enc_params = sum(p.numel() for p in model.polar_stem.parameters())
    dec_params = sum(p.numel() for p in model.decoder.parameters())
    assert total_params == 2_318_713, f"Expected 2,318,713 params, got {total_params}"
    assert enc_params == 177_840, f"Expected 177,840 encoder params, got {enc_params}"
    assert dec_params == 2_140_873, f"Expected 2,140,873 decoder params, got {dec_params}"

    # 2. Forward + loss + backward
    raw = torch.rand(2, 1, 256, 64, device=device)
    lid = (torch.rand(2, 1, 256, 512, device=device) > 0.95).float()
    y_bin = compute_cartesian_target(lid, geom, thresh=0.25)
    assert y_bin.shape == (2, 1, 256, 512)
    logits = model(raw, geom)
    assert logits.shape == (2, 1, 256, 512)
    loss, wbce, dice = compute_roi_wbce_dice_loss(logits, y_bin, geom.m_roi_256)
    assert torch.isfinite(loss) and loss.item() > 0.0
    loss.backward()

    # 3. All input & structural ablation modes
    for mode in ("1ch", "2ch", "4ch", "5ch"):
        m_ab = PolarSkipNet(input_mode=mode).to(device).eval()
        with torch.inference_mode():
            out = m_ab.predict_prob(raw[:1], geom)
        assert out.shape == (1, 1, 256, 512) and float(out.min()) >= 0.0 and float(out.max()) <= 1.0
    for kwargs in ({"has_polar_skips": False}, {"dilation": (1, 1)}):
        m_ab = PolarSkipNet(**kwargs).to(device).eval()
        with torch.inference_mode():
            out = m_ab.predict_prob(raw[:1], geom)
        assert out.shape == (1, 1, 256, 512)

    # 4. Two-tier readout determinism & Same-K subsampling
    prob = np.random.default_rng(0).uniform(0.0, 0.05, size=(256, 512)).astype(np.float32)
    p1 = dual_tier_readout(prob, sample_id="248_308", roi_mask=geom.m_roi_256_np)
    p2 = dual_tier_readout(prob, sample_id="248_308", roi_mask=geom.m_roi_256_np)
    assert p1.shape[1] == 3 and np.array_equal(p1, p2), "Two-tier readout must be deterministic"
    p_sub = subsample_same_k(p1, 200, sample_id="248_308")
    assert len(p_sub) <= 200

    # 5. Metrics & 2D CA-CFAR
    m = compute_pointcloud_metrics(p1[:, :2], p1[:, :2])
    assert abs(m["cd"]) < 1e-6 and abs(m["mhd"]) < 1e-6 and abs(m["f1_20cm"] - 1.0) < 1e-6
    cfar_pts = detect_cacfar_2d(np.random.default_rng(1).uniform(0.0, 1.0, size=(256, 64)).astype(np.float32))
    assert cfar_pts.ndim == 2 and cfar_pts.shape[1] == 2

    # 6. Check bundled checkpoints if present
    ckpt_dir = REPO_ROOT / "checkpoints"
    ckpts = sorted(ckpt_dir.glob("polarskipnet_radarhd_seed*.pth"))
    for cp in ckpts:
        ck = torch.load(cp, map_location="cpu", weights_only=False)
        model.load_state_dict(ck["model_state"], strict=True)
        with torch.inference_mode():
            out = model.to(device).eval().predict_prob(raw[:1], geom)
        assert out.shape == (1, 1, 256, 512)

    print(
        f"ALL SMOKE TESTS PASSED on {device}! "
        f"(params={total_params:,}, verified {len(ckpts)} checkpoint(s))"
    )


if __name__ == "__main__":
    run_all_tests()
