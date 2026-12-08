# PolarSkipNet: Lightweight Real-Time Single-Frame 2D mmWave Radar Point Cloud Reconstruction

<p align="center">
  <b>English</b> | <a href="README_zh.md">简体中文</a>
</p>

<p align="center">
  <img src="assets/fig1_teaser.png" width="96%" alt="PolarSkipNet Speed-Accuracy-Size Trade-off and Single-Frame Reconstruction"/>
</p>

**PolarSkipNet** is a lightweight, end-to-end single-frame 2D millimeter-wave (mmWave) radar point cloud reconstruction network. By chaining a **5-channel azimuth-dilated polar encoder** (`0.18M`), an **analytic inverse Polar-to-Cartesian mapping (`P→C`, `0` params)**, an **isotropic metric Cartesian U-Net decoder** (`2.14M`), and a **CPU two-tier stratified readout**, PolarSkipNet reaches **`60.98%` F1@20cm** and **`83.0 Hz` (`12.05 ms`)** single-frame speed with only **`2.32M` parameters** and **`29.79 GFLOPs`**, requiring **no historical frame stacking** and **no external pretrained foundation models**.

---

## Highlights

- **Ultra-Lightweight & Real-Time**: Only **2.32M parameters** and **29.79 GFLOPs**, running at **12.05 ms (83.0 Hz, FP16: 11.19 ms GPU + 0.86 ms CPU readout)** / **13.82 ms (72.4 Hz, FP32)** on a single RTX 4090 D (`Batch = 1`), **194.4× faster** than RadarSFD (50-step DDIM; **108×** vs. its paper's 1.3 s), **4.37× faster** than MMSRFormer, and **4.18× faster** than Radar-Diffusion.
- **Full-Azimuth PolarSkip Encoder**: Encodes `[I_log, I_raw, r/R_max, cos θ, sin θ]` directly on the `256 × 64` polar heatmap with range-only `(2, 1)` downsampling and azimuth dilation `(1, 2)`, preserving all 64 angular bins and injecting multi-scale polar skips into the Cartesian decoder.
- **Two-Tier Stratified Readout**: Reserves a fixed 15% point quota for the weak-response tier (`τ_lo ≤ P̂ < τ_hi`) on the Soft-Dice occupancy response map, recovering far-field walls (`≥ 6 m`) without bloating near-field clutter and enabling retraining-free density control via a single coefficient `d`.
- **Strong Downstream Consistency & Cross-Platform Transfer**: Achieves **1.82 cm** adjacent-frame ICP translation error (**5.2×–6.3× lower** than default diffusion baselines) and **40.5% self-pose mapping IoU** across all 19 RadarHD trajectories, and ranks #1 in direct cross-dataset transfer across 5 unseen ColoRadar scenes (**53.85% F1@20cm** after 1.8-min/fold 5-fold LOBO fine-tuning).

---

## Architecture

<p align="center">
  <img src="assets/fig2_architecture.png" width="96%" alt="PolarSkipNet Architecture"/>
</p>

<p align="center">
  <img src="assets/fig3_polarskip_detail.png" width="88%" alt="PolarSkip Encoder Multi-Scale Detail"/>
</p>

<p align="center">
  <img src="assets/fig4_readout_mechanism.png" width="94%" alt="Two-Tier Readout Mechanism"/>
</p>

---

## Benchmark Results

### 1. RadarHD Official Test Set (19 Trajectories, 18,575 Frames)

All self-trained models are evaluated over 3 independent seeds (`43, 44, 45`, mean ± std). Official checkpoints (`RadarHD`, `RadarSFD`) and `2D CA-CFAR` are deterministic single runs. Holm-corrected paired Wilcoxon tests across 19 trajectories confirm `p ≤ 0.0048` against all baselines on CD, MHD, F1@20cm, and F1@5cm.

| Method | History | Avg Pts | Params | GFLOPs↓ | FP16 (FPS) / FP32↓ | CD (m)↓ | MHD (m)↓ | F1@20cm↑ | F1@5cm↑ | ≥6m Recall↑ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 2D CA-CFAR | 0 s | 420.2 | — | — | 0.63 ms (CPU) | 0.5815 | 0.7472 | 31.18% | 8.09% | 30.06% |
| U-Net | 0 s | 1,347.3 | 1.93M | 36.88 | 6.16 ms (162.3 Hz) / 4.77 ms | 0.6599 ± 0.0269 | 0.9424 ± 0.0470 | 35.33 ± 0.48% | 17.12 ± 0.23% | 8.00 ± 0.22% |
| RadarHD (41f) | 2.0 s | 1,761.2 | 17.51M | 54.54 | 8.03 ms (124.5 Hz) / 7.37 ms | 0.4587 | 0.5793 | 47.83% | 23.72% | 22.29% |
| MMSRFormer | 0 s | 3,919.5 | 26.12M | 618.85 | 52.62 ms (19.0 Hz) / 85.36 ms | 0.3724 ± 0.0023 | 0.4802 ± 0.0068 | 51.65 ± 0.71% | 23.06 ± 0.56% | 32.44 ± 0.69% |
| RadarSFD (50-step) | 0 s | 945.3 | 868.37M | 18,755.73 | 2,342.9 ms (0.43 Hz) / 2,262.3 ms | 0.3546 | 0.4121 | 52.92% | 25.52% | 21.81% |
| Radar-Diffusion | 0 s | 459.2 | 33.99M | 53.02 | 50.35 ms (19.9 Hz) / 55.82 ms | 0.3242 ± 0.0019 | 0.3760 ± 0.0020 | 57.44 ± 0.43% | 23.02 ± 0.18% | 33.21 ± 0.47% |
| **PolarSkipNet (Ours)** | **0 s** | **1,265.5** | **2.32M** | **29.79** | **12.05 ms (83.0 Hz) / 13.82 ms** | **0.2938 ± 0.0052** | **0.3625 ± 0.0070** | **60.98 ± 0.62%** | **30.35 ± 0.68%** | **35.66 ± 0.48%** |

<p align="center">
  <img src="assets/fig5_radarhd_qualitative.png" width="96%" alt="RadarHD Qualitative Comparison"/>
</p>

### 2. Downstream Sequential ICP & Self-Pose 2D Mapping (All 19 Trajectories, Unified `max_corr = 0.30 m`)

| Method | Adjacent ICP (cm)↓ | Stride-2 ICP (cm)↓ | Self-Pose ATE (m)↓ | Self-Pose Map IoU↑ |
| :--- | :---: | :---: | :---: | :---: |
| U-Net | 3.36 ± 0.22 | 5.23 ± 0.13 | 1.015 ± 0.073 | 19.1 ± 0.9% |
| MMSRFormer | 2.87 ± 0.03 | 4.88 ± 0.07 | 0.569 ± 0.066 | 34.7 ± 0.6% |
| RadarSFD | 9.50 | 10.78 | 0.715 | 30.8% |
| Radar-Diffusion (Independent Noise) | 11.50 ± 0.29 | 12.42 ± 0.24 | 0.739 ± 0.069 | 34.7 ± 1.0% |
| Radar-Diffusion (Fixed Noise) | **1.31 ± 0.01** | **3.14 ± 0.01** | 0.500 ± 0.024 | 35.2 ± 0.6% |
| **PolarSkipNet (Ours)** | 1.82 ± 0.09 | 3.55 ± 0.04 | **0.365 ± 0.040** | **40.5 ± 0.7%** |

<p align="center">
  <img src="assets/fig6_quantitative_analysis.png" width="96%" alt="Latency Breakdown and Sequential ICP Error"/>
</p>

### 3. ColoRadar Cross-Platform Transfer (5 Unseen Scenes, 3,000 Frames)

| Method | CD (m)↓ | MHD (m)↓ | F1@20cm↑ | F1@30cm↑ |
| :--- | :---: | :---: | :---: | :---: |
| U-Net | 0.6780 ± 0.0250 | 0.9992 ± 0.0385 | 30.58 ± 0.68% | 40.19 ± 0.81% |
| RadarHD (41f) | 0.7293 | 0.8985 | 25.76% | 34.20% |
| RadarSFD | 0.6798 | 0.8453 | 27.67% | 36.83% |
| Radar-Diffusion | 0.5944 ± 0.0089 | 0.7159 ± 0.0107 | 32.73 ± 0.77% | 42.86 ± 0.81% |
| MMSRFormer | 0.5728 ± 0.0062 | 0.7224 ± 0.0158 | 36.94 ± 0.30% | 46.10 ± 0.19% |
| **PolarSkipNet (Direct Cross-Dataset)** | **0.4904 ± 0.0093** | **0.6282 ± 0.0156** | **38.95 ± 0.56%** | **50.02 ± 0.61%** |
| **PolarSkipNet (5-Fold LOBO, 1.8 min/fold)** | **0.4153 ± 0.0102** | **0.5729 ± 0.0135** | **53.85 ± 0.10%** | **63.74 ± 0.25%** |

<p align="center">
  <img src="assets/fig7_coloradar_zeroshot.png" width="96%" alt="ColoRadar Direct Cross-Dataset Transfer Qualitative Comparison"/>
</p>

### 4. Ablation Study (RadarHD 18,575 Frames + 19-Traj ICP/ATE, 3 Seeds)

#### (a) Internal Structure & 5-Channel Polar Input

| Configuration | CD (m)↓ | F1@20cm↑ | F1@5cm↑ | Adj ICP (cm)↓ | Self-Pose ATE (m)↓ |
| :--- | :---: | :---: | :---: | :---: | :---: |
| w/o Multi-Scale Polar Skips | 0.2956 ± 0.0042 | 60.04 ± 0.45% | 29.47 ± 0.37% | 2.05 ± 0.02 | 0.440 ± 0.039 |
| w/o Azimuth Dilation (`dilation=(1,1)`) | 0.3009 ± 0.0099 | 60.34 ± 0.39% | 29.37 ± 0.14% | 1.84 ± 0.02 | 0.439 ± 0.019 |
| 1-ch: `[I_raw]` | 0.3009 ± 0.0042 | 59.75 ± 0.44% | 28.36 ± 0.55% | 2.18 ± 0.10 | 0.456 ± 0.022 |
| 2-ch: `[I_log, I_raw]` | 0.3042 ± 0.0019 | 59.55 ± 0.12% | 28.23 ± 0.48% | 2.04 ± 0.05 | 0.418 ± 0.025 |
| 4-ch: `[I_raw, r/R_max, cos θ, sin θ]` | 0.2941 ± 0.0024 | 60.70 ± 0.30% | 29.39 ± 0.33% | 1.83 ± 0.05 | 0.417 ± 0.012 |
| **Full PolarSkipNet (5-ch)** | **0.2938 ± 0.0052** | **60.98 ± 0.62%** | **30.35 ± 0.68%** | **1.82 ± 0.09** | **0.365 ± 0.040** |

#### (b) Equal-Parameter Coordinate-Mapping Routes (Same 5-ch Input, Loss & Readout)

| Coordinate Route | Params | GFLOPs↓ | CD (m)↓ | F1@20cm↑ | F1@5cm↑ | ≥6m F1↑ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Input-Interp Cartesian U-Net | 2.31M | 37.83 | 0.3012 ± 0.0033 | 59.10 ± 0.21% | 27.48 ± 0.24% | 19.78 ± 0.58% |
| Polar Decode + Post-Proj U-Net | 2.31M | 37.83 | 0.3019 ± 0.0037 | 59.27 ± 0.21% | 27.79 ± 0.35% | 19.76 ± 0.76% |
| **PolarSkipNet (In-Network Multi-Scale Mapping)** | **2.32M** | **29.79** | **0.2938 ± 0.0052** | **60.98 ± 0.62%** | **30.35 ± 0.68%** | **24.90 ± 0.55%** |

---

## Quick Start

### 1. Installation

```bash
git clone https://github.com/WuXiaoyuuuuu/PolarSkipNet.git
cd PolarSkipNet
pip install -r requirements.txt
```

Run the self-contained smoke test (verifies exact parameter count `2,318,713`, forward/backward pass, all ablation modes, readout determinism, metrics, 2D CA-CFAR, and bundled checkpoints):

```bash
python tests/test_smoke.py
```

### 2. Single-Frame Inference

Three trained 3-seed RadarHD checkpoints (`9.0 MB` each) are included directly under [`checkpoints/`](checkpoints/README.md):

```bash
python scripts/infer_single.py \
  --ckpt checkpoints/polarskipnet_radarhd_seed45.pth \
  --input-png /path/to/R_248_308.png \
  --out-dir outputs/
```

### 3. Training on RadarHD (`dataset_5`)

```bash
python scripts/train.py \
  --data-root /path/to/RadarHD/dataset_5 \
  --out-ckpt checkpoints/polarskipnet_custom.pth \
  --steps 8000 --batch-size 16 --lr 3e-4 --seed 45
```

Input and structure ablations are directly supported via flags (`--input-mode 1ch|2ch|4ch|5ch`, `--no-polar-skips`, `--no-azimuth-dilation`). To hold out the validation trajectories instead of training on all 25 trajectories (the bundled checkpoints use all 25), pass `--exclude-trajs 116 127 138`.

Note: `--no-polar-skips` removes all three decoder polar-skip concatenations (`s64`, `s128`, `s256`; `-10,264` params, `2,318,713 → 2,308,449`) while retaining `s64` as the decoder entry stem.

### 4. Evaluation & Latency Benchmark

```bash
# Full 18,575-frame RadarHD evaluation (FP16)
python scripts/eval_radarhd.py \
  --ckpt checkpoints/polarskipnet_radarhd_seed45.pth \
  --radar-dir /path/to/dataset_5/test/radar \
  --gt-pcd-dir /path/to/gt_label_pcds \
  --fp16

# Strict Same-K comparison (e.g., K=945 matching RadarSFD)
python scripts/eval_radarhd.py \
  --ckpt checkpoints/polarskipnet_radarhd_seed45.pth \
  --radar-dir /path/to/dataset_5/test/radar \
  --gt-pcd-dir /path/to/gt_label_pcds \
  --same-k 945 --fp16

# 2D CA-CFAR signal-processing baseline
python scripts/eval_cacfar2d.py \
  --radar-dir /path/to/dataset_5/test/radar \
  --gt-pcd-dir /path/to/gt_label_pcds

# Strict Batch=1 latency & GFLOPs benchmark
python scripts/benchmark_latency.py --fp16

# Equal-K readout ablation controls (Table 4c: dual | topk | rand_far | rand_roi | single)
python scripts/eval_radarhd.py \
  --ckpt checkpoints/polarskipnet_radarhd_seed45.pth \
  --radar-dir /path/to/dataset_5/test/radar \
  --gt-pcd-dir /path/to/gt_label_pcds \
  --readout-mode topk --fp16 --out-json outputs/topk_s45.json

# Downstream sequential ICP, self-pose ATE, and 2D mapping (requires open3d)
python scripts/eval_downstream_icp_mapping.py \
  --data-root /path/to/RadarHD/dataset_5 \
  --ckpt checkpoints/polarskipnet_radarhd_seed45.pth \
  --gt-pcd-dir /path/to/gt_label_pcds \
  --out-json outputs/downstream_s45.json

# ColoRadar direct cross-dataset transfer or 5-fold LOBO fine-tuning
python scripts/eval_coloradar.py \
  --config configs/coloradar.yaml \
  --projected-root /path/to/coloradar_projected \
  --ckpt checkpoints/polarskipnet_radarhd_seed45.pth \
  --mode zeroshot --out-json outputs/coloradar_zs_s45.json

# Paired trajectory-level exact Wilcoxon, Holm-Bonferroni, cluster bootstrap 95% CI, ddof=0/1
python scripts/compute_stats.py \
  --method-json outputs/psnet_s43.json outputs/psnet_s44.json outputs/psnet_s45.json \
  --baseline topk=outputs/topk_s45.json
```

### 5. Evaluation & Implementation Notes

- **Variance convention (`ddof=0` / `ddof=1`)**: Tables above report 3-seed population std (`ddof=0`). Sample std (`ddof=1`) for PolarSkipNet on RadarHD default (`d=0.35`): CD `±0.0064 m`, MHD `±0.0086 m`, F1@20cm `±0.76%`, F1@5cm `±0.83%`, `≥6m` Recall `±0.58%`. `scripts/compute_stats.py` prints both.
- **Weight decay**: RadarHD training (`scripts/train.py`, `configs/radarhd.yaml`) uses AdamW `weight_decay=1e-4`; ColoRadar 5-fold LOBO fine-tuning (`configs/coloradar.yaml`) uses `weight_decay=1e-2` with source-scene-calibrated readout (`0.30/0.10`, reflecting a `4.43×` higher positive-pixel prior: `3.34%` in `42,308` px vs `0.753%` in `102,946` px).
- **Metric definitions**: All P/R/F1 and IoU values are **frame/trajectory macro-averages** (`mean(F1_i) ≠ harmonic(mean(P_i), mean(R_i))`). MHD uses mean-based Dubuisson–Jain `max(mean(p2g), mean(g2p))`, unlike the RadarHD paper's median nearest-neighbor MHD; all methods in our tables use the same code. Across all 18,575 RadarHD test frames, tested learned models produced `0` empty predictions, and `238 / 13,198,866` (`0.0018%`) official GT PCD points lie slightly beyond `r = 10.8 m` (`max 10.848 m`). `--same-k` performs deterministic post-hoc random subsampling to at most `K` points.
- **Coordinate convention (`align_corners=True`)**: Official RadarHD `R_*.png` / `L_*.png` use endpoint-inclusive `np.linspace(0, 10.8, 256)` and `np.linspace(-90°, 90°, W)`, matching `F.grid_sample(..., align_corners=True)` (`0.0000°` error on both `W=64` and `W=512`). Note that `build_polar_geo_channels()` (`polarskipnet/geometry.py`) and `project_coloradar_heatmap()` (`polarskipnet/dataset.py`) currently use `+0.5` bin centers.
- **Latency & FLOPs**: All six learned models in Table 1 are timed on the same RTX 4090 D (`Batch=1`, `PyTorch 2.14.0+cu130`, native `.half()` FP16 and FP32). PolarSkipNet end-to-end latency is `12.05 ms` (`83.0 Hz`, `11.19 ms` GPU + `0.86 ms` CPU readout) in FP16 and `13.82 ms` (`72.4 Hz`) in FP32. `29.79 GFLOPs` is measured with PyTorch `FlopCounterMode` (convolution ops).
- **Safe checkpoint loading**: All repo scripts load checkpoints with `torch.load(..., weights_only=True)`.

---

## Repository Structure

```text
PolarSkipNet/
├── polarskipnet/           # Core package (geometry, model, loss, readout, dataset, metrics)
├── scripts/                # train (+ --coord-route), eval_radarhd (+ readout modes), eval_baseline_readout, eval_calibration_bins, eval_cacfar2d, eval_coloradar, eval_downstream_icp_mapping, compute_stats, infer_single, benchmark_latency
├── configs/                # Hyperparameter configs for RadarHD and ColoRadar
├── checkpoints/            # Pretrained 3-seed PolarSkipNet checkpoints (9.0 MB each)
├── assets/                 # Paper figures
├── tests/                  # Automated smoke & integrity tests
├── README.md               # English documentation
└── README_zh.md            # Chinese documentation
```

## License

This project is released under the [MIT License](LICENSE).
