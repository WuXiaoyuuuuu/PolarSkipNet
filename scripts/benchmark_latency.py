#!/usr/bin/env python3
"""Strict Batch=1 FP16/FP32 latency, per-module breakdown, parameter count, and GFLOPs benchmark."""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from polarskipnet import PolarSkipNet, RadarGeometry, dual_tier_readout


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


@torch.inference_mode()
def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark PolarSkipNet Batch=1 latency and GFLOPs.")
    parser.add_argument("--iters", type=int, default=200)
    parser.add_argument("--warmup", type=int, default=30)
    parser.add_argument("--fp16", action="store_true", help="Benchmark FP16 precision on CUDA.")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    device = torch.device(args.device)
    use_fp16 = bool(args.fp16 and device.type == "cuda")
    dtype = torch.float16 if use_fp16 else torch.float32

    model = PolarSkipNet().to(device).eval()
    n_total = sum(p.numel() for p in model.parameters())
    n_enc = sum(p.numel() for p in model.polar_stem.parameters())
    n_dec = sum(p.numel() for p in model.decoder.parameters())
    print(f"Parameters: total={n_total:,} ({n_total/1e6:.2f}M) | encoder={n_enc:,} ({n_enc/1e6:.2f}M) | decoder={n_dec:,} ({n_dec/1e6:.2f}M)")

    # Exact FLOPs count in FP32
    geom32 = RadarGeometry(device=device, dtype=torch.float32)
    dummy32 = torch.rand(1, 1, 256, 64, device=device, dtype=torch.float32)
    try:
        from torch.utils.flop_counter import FlopCounterMode

        with FlopCounterMode(display=False) as fc:
            _ = model(dummy32, geom32)
        gflops = fc.get_total_flops() / 1e9
        print(f"Compute   : {gflops:.2f} GFLOPs (Batch=1)")
    except Exception:
        print("Compute   : FlopCounterMode unavailable in this PyTorch version")

    if use_fp16:
        model = model.half()
    geom = RadarGeometry(device=device, dtype=dtype)
    raw = torch.rand(1, 1, 256, 64, device=device, dtype=dtype)

    for _ in range(args.warmup):
        prob = model.predict_prob(raw, geom).squeeze().cpu().numpy()
        _ = dual_tier_readout(prob, sample_id="bench", roi_mask=geom.m_roi_256_np)
    _sync(device)

    e2e_ms, enc_ms, dec_ms, readout_ms = [], [], [], []
    for i in range(args.iters):
        _sync(device)
        t0 = time.perf_counter()
        polar_x = model.build_polar_input(raw, geom)
        _sync(device)
        t1 = time.perf_counter()
        skips = model.polar_stem(polar_x, geom)
        _sync(device)
        t2 = time.perf_counter()
        logits = model.decoder(skips["s64"], polar_skips=skips)
        prob = (torch.sigmoid(logits.float()) * geom.m_roi_256.float()).squeeze().cpu().numpy()
        _sync(device)
        t3 = time.perf_counter()
        _ = dual_tier_readout(prob, sample_id=f"bench_{i}", roi_mask=geom.m_roi_256_np)
        t4 = time.perf_counter()

        e2e_ms.append((t4 - t0) * 1000.0)
        enc_ms.append((t2 - t1) * 1000.0)
        dec_ms.append((t3 - t2) * 1000.0)
        readout_ms.append((t4 - t3) * 1000.0)

    mean_e2e = float(np.mean(e2e_ms))
    print(
        f"Precision : {'FP16' if use_fp16 else 'FP32'} on {device} (Batch=1, {args.iters} iters)\n"
        f"End-to-End: {mean_e2e:.2f} ms ({1000.0/mean_e2e:.1f} Hz) | p50={np.percentile(e2e_ms, 50):.2f} ms | p95={np.percentile(e2e_ms, 95):.2f} ms\n"
        f"Breakdown : PolarSkip+P->C={np.mean(enc_ms):.2f} ms | Cartesian U-Net={np.mean(dec_ms):.2f} ms | CPU Readout={np.mean(readout_ms):.2f} ms"
    )


if __name__ == "__main__":
    main()
