#!/usr/bin/env python3
"""Comprehensive smoke & integrity test suite for PolarSkipNet."""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from polarskipnet import (
    PolarSkipNet,
    RadarGeometry,
    build_model,
    compute_cartesian_target,
    compute_pointcloud_metrics,
    compute_roi_wbce_dice_loss,
    dual_tier_readout,
    subsample_same_k,
)
from polarskipnet.dataset import RadarHDDataset
from scripts.compute_stats import cluster_bootstrap_ci, holm_bonferroni, paired_wilcoxon_and_ci
from scripts.eval_baseline_readout import extract_points_with_counts, load_pred_map
from scripts.eval_cacfar2d import detect_cacfar_2d
from scripts.eval_calibration_bins import LOG_EDGES, compute_bin_stats
from scripts.eval_radarhd import load_checkpoint, readout_control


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

    # 3b. Table 4(b) parameter-matched coordinate-route controls (exact 2,314,617 params)
    assert sum(p.numel() for p in build_model("polarskip").parameters()) == 2_318_713
    for route in ("input_interp_cart", "polar_decode_postproj"):
        m_rt = build_model(route).to(device).eval()
        rp = sum(p.numel() for p in m_rt.parameters())
        assert rp == 2_314_617, f"Expected 2,314,617 params for {route}, got {rp}"
        with torch.inference_mode():
            out_rt = m_rt.predict_prob(raw[:1], geom)
        assert out_rt.shape == (1, 1, 256, 512) and float(out_rt.min()) >= 0.0 and float(out_rt.max()) <= 1.0

    # 4. Deterministic RNG-free dual-threshold readout & Same-K subsampling
    prob = np.random.default_rng(0).uniform(0.0, 0.05, size=(256, 512)).astype(np.float32)
    p1 = dual_tier_readout(prob, sample_id="248_308", roi_mask=geom.m_roi_256_np)
    p2 = dual_tier_readout(prob, sample_id="different_id", roi_mask=geom.m_roi_256_np)
    assert p1.shape[1] == 3 and np.array_equal(p1, p2), "Dual-threshold readout must be 100% deterministic and sample-ID invariant"
    p_sub = subsample_same_k(p1, 200, sample_id="248_308")
    assert len(p_sub) <= 200

    # 5. Metrics & 2D CA-CFAR
    m = compute_pointcloud_metrics(p1[:, :2], p1[:, :2])
    assert abs(m["cd"]) < 1e-6 and abs(m["mhd"]) < 1e-6 and abs(m["f1_20cm"] - 1.0) < 1e-6
    cfar_pts = detect_cacfar_2d(np.random.default_rng(1).uniform(0.0, 1.0, size=(256, 64)).astype(np.float32))
    assert cfar_pts.ndim == 2 and cfar_pts.shape[1] == 2

    # 6. Verify --exclude-trajs / exclude_ids filtering and load_checkpoint metadata fidelity
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        rdir, ldir = root / "train" / "radar", root / "train" / "lidar"
        rdir.mkdir(parents=True)
        ldir.mkdir(parents=True)
        dummy_r = Image.fromarray(np.zeros((256, 64), dtype=np.uint8))
        dummy_l = Image.fromarray(np.zeros((256, 512), dtype=np.uint8))
        for sid in ("116_0", "117_0", "127_5", "138_9", "200_1"):
            dummy_r.save(rdir / f"R_{sid}.png")
            dummy_l.save(ldir / f"L_{sid}.png")
        ds_all = RadarHDDataset(root, split="train")
        assert len(ds_all) == 5
        ds_hold = RadarHDDataset(root, split="train", exclude_trajs=["116", "127", "138"])
        assert [p[0] for p in ds_hold.pairs] == ["117_0", "200_1"]
        ds_both = RadarHDDataset(root, split="train", exclude_ids=["200_1"], exclude_trajs=["116", "127", "138"])
        assert [p[0] for p in ds_both.pairs] == ["117_0"]

        m_custom = PolarSkipNet(input_mode="2ch", dilation=(1, 1), has_polar_skips=False)
        ck_path = root / "custom.pth"
        torch.save(
            {
                "input_mode": "2ch",
                "dilation": [1, 1],
                "has_polar_skips": False,
                "model_state": m_custom.state_dict(),
            },
            ck_path,
        )
        m_loaded = load_checkpoint(ck_path, torch.device("cpu"))
        assert m_loaded.input_mode == "2ch" and not m_loaded.has_polar_skips
        assert m_loaded.polar_stem.enc0[3].conv1.dilation == (1, 1)

        m_rt_cpu = build_model("polar_decode_postproj")
        rt_ck = root / "polar_post.pth"
        torch.save({"coord_route": "polar_decode_postproj", "input_mode": "5ch", "model_state": m_rt_cpu.state_dict()}, rt_ck)
        assert getattr(load_checkpoint(rt_ck, torch.device("cpu")), "coord_route") == "polar_decode_postproj"

        np.save(root / "m.npy", prob)
        np.savez_compressed(root / "m.npz", prob=prob)
        assert load_pred_map(root / "m.npy").shape == (256, 512)
        assert load_pred_map(root / "m.npz", "prob").shape == (256, 512)

    # 7. Verify equal-K readout ablation controls, baseline cross-readout, calibration bins & stats helpers
    far_mask = np.ones_like(geom.m_roi_256_np, dtype=bool)
    p_topk = readout_control(prob, "248_308", "topk", 0.006, 0.002, 0.35, 0.15, 1750, geom.m_roi_256_np, far_mask)
    p_rfar = readout_control(prob, "248_308", "rand_far", 0.006, 0.002, 0.35, 0.15, 1750, geom.m_roi_256_np, far_mask)
    assert len(p_topk) == len(p1) and len(p_rfar) == len(p1)

    for bmode in ("dual", "quantile", "topk"):
        bp, bk0, bsw = extract_points_with_counts(prob, "248_308", bmode, geom.m_roi_256_np, far_mask)
        assert bp.ndim == 2 and bp.shape[1] == 3 and bk0 > 0 and bsw >= 0
    assert len(LOG_EDGES) == 13
    cal = compute_bin_stats([0.0, 0.5, 1.0], np.array([10, 10]), np.array([2.0, 8.0]), np.array([1.0, 9.0]))
    assert cal["strictly_monotonic"] and abs(cal["ece"] - 0.1) < 1e-12

    adj = holm_bonferroni({"a": 0.01, "b": 0.04, "c": 0.03})
    assert abs(adj["a"] - 0.03) < 1e-12 and abs(adj["c"] - 0.06) < 1e-12 and abs(adj["b"] - 0.06) < 1e-12
    x_v = np.array([0.28, 0.29, 0.30, 0.27, 0.31, 0.26])
    y_v = x_v + 0.05
    w_v = np.ones_like(x_v)
    b_idx = np.random.default_rng(0).integers(0, len(x_v), size=(500, len(x_v)))
    pt, lo, hi = cluster_bootstrap_ci(x_v, w_v, b_idx)
    assert lo <= pt <= hi
    wr = paired_wilcoxon_and_ci(x_v, y_v, w_v, lower_is_better=True, boot_idx=b_idx)
    assert wr["wins"] == "6/6" and abs(wr["p_raw"] - 0.03125) < 1e-9

    # 8. Check bundled checkpoints with weights_only=True if present
    ckpt_dir = REPO_ROOT / "checkpoints"
    ckpts = sorted(ckpt_dir.glob("polarskipnet_radarhd_seed*.pth"))
    for cp in ckpts:
        m_ck = load_checkpoint(cp, device)
        with torch.inference_mode():
            out = m_ck.predict_prob(raw[:1], geom)
        assert out.shape == (1, 1, 256, 512)

    print(
        f"ALL SMOKE TESTS PASSED on {device}! "
        f"(params={total_params:,}, verified {len(ckpts)} checkpoint(s))"
    )


if __name__ == "__main__":
    run_all_tests()
