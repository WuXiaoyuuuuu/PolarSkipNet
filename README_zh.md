# PolarSkipNet：融合极坐标回波与笛卡尔解码的轻量级实时单帧毫米波雷达二维点云重建

<p align="center">
  <a href="README.md">English</a> | <b>简体中文</b>
</p>

<p align="center">
  <img src="assets/fig1_teaser.png" width="96%" alt="PolarSkipNet 综合性能与单帧重建对比"/>
</p>

**PolarSkipNet** 是一个面向室内实时单帧毫米波雷达二维点云重建的轻量级网络。全网依次连接 **五通道极坐标空洞编码器（0.18M）**、**无参数解析几何映射（`P→C`，0 参数）**、**等距米制笛卡尔 U-Net 解码器（2.14M）** 与 **CPU 双阈值分层取点**，总参数量仅 **2.32M**、计算量仅 **29.79 GFLOPs**，无需堆叠历史帧，也不依赖外部预训练大模型。在 RadarHD 官方 18,575 帧测试集上达到 **60.98% F1@20cm** 与 **83.0 Hz（12.05 ms）** 严格单帧推理速度。

---

## 核心特性

- **极简轻量、桌面端 GPU 实时**：仅 **2.32M 参数**、**29.79 GFLOPs**；单张桌面级 **RTX 4090 D** 上严格 `Batch = 1` 端到端耗时 **12.05 ms（83.0 Hz，FP16：GPU 11.19 ms + CPU 取点 0.86 ms）** / **13.82 ms（72.4 Hz，FP32）**，比 50 步 RadarSFD 快 **194.4 倍**（按原论文 1.3 s 计仍快 **108 倍**），比 MMSRFormer 快 **4.37 倍**，比 Radar-Diffusion 快 **4.18 倍**（未实测边缘端功耗平台）。
- **保留全部 64 路方位格点的 PolarSkip 编码器**：直接在 `256 × 64` 极坐标热图（64 路方位 FFT 角度格点）上构造五通道输入 `[I_log, I_raw, r/R_max, cos θ, sin θ]`，仅沿距离方向以步长 `(2, 1)` 下采样，并采用沿角度方向扩张率为 `(1, 2)` 的空洞卷积，全程保留 64 路角度格点并向解码器三尺度提供极坐标跳连。
- **双阈值分层取点**：在 Soft-Dice 占据响应图上为弱响应层（`τ_lo ≤ P̂ < τ_hi`）预留 15% 点数配额；确定性等距采样 `det_stride_kw` 与 `blake2b` 均匀采样持平略优（F1@20cm `61.31%` 对 `60.97%`，配对自位姿 ATE `0.385 m` 对 `0.386 m`）。在 120 帧占据建图（`hits ≥ 5`）中，仅由弱层命中的假阳性栅格被滤除 **85.4% 至 85.9%**（真/假阳性存活率之比 **`2.52×` 至 `2.73×`**）。统一预算曲线下，本文在 **`K ≥ 700`** 持续领先；在 **`K = 460`** 处 F1@20cm 略低于 Radar-Diffusion（`56.69%` 对 `57.21%`，CD `0.324` 对 `0.326 m`）。
- **帧间一致性与跨数据集、跨场景迁移**：在 RadarHD 全部 19 条测试轨迹上，相邻帧 ICP 误差降至 **1.82 cm / 0.31°**（收敛率 `100.0%`，平移误差比默认扩散基线低 **5.2 至 6.3 倍**），纯雷达自位姿建图 IoU 达 **40.5%**；在 ColoRadar 5 处未见场景上直接跨数据集迁移排名第一（**38.95% F1@20cm**，5 折 LOBO 单折 1.8 分钟微调后达 **53.85%**）。

---

## 网络结构与机理

<p align="center">
  <img src="assets/fig2_architecture.png" width="96%" alt="PolarSkipNet 整体网络结构"/>
</p>

<p align="center">
  <img src="assets/fig3_polarskip_detail.png" width="88%" alt="PolarSkip 多尺度编码与跳连结构"/>
</p>

<p align="center">
  <img src="assets/fig4_readout_mechanism.png" width="94%" alt="双阈值分层取点机理"/>
</p>

---

## 实验结果汇总

### 1. RadarHD 官方测试集（19 条轨迹，18,575 帧）

本文及所有自训/复现基线均为 3 独立随机种子（`43, 44, 45`）均值 ± 总体标准差；`2D CA-CFAR` 与官方权重模型（`RadarHD`、`RadarSFD`）为确定性单次评测。经 19 轨 Holm 校正配对 Wilcoxon 检验，本文在 CD、MHD、F1@20cm 和 F1@5cm 上均显著优于全部外部对比方法（校正 `p ≤ 0.0048`）。

| 方法 | 历史窗口 | 平均点数 | 参数量 | GFLOPs↓ | FP16（帧率）/ FP32↓ | CD (m)↓ | MHD (m)↓ | F1@20cm↑ | F1@5cm↑ | ≥6m 召回↑ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 2D CA-CFAR | 0 s | 420.2 | — | — | 0.63 ms（CPU） | 0.5815 | 0.7472 | 31.18% | 8.09% | 30.06% |
| U-Net | 0 s | 1,347.3 | 1.93M | 36.88 | 6.16 ms（162.3 Hz）/ 4.77 ms | 0.6599 ± 0.0269 | 0.9424 ± 0.0470 | 35.33 ± 0.48% | 17.12 ± 0.23% | 8.00 ± 0.22% |
| RadarHD（41 帧） | 2.0 s | 1,761.2 | 17.51M | 54.54 | 8.03 ms（124.5 Hz）/ 7.37 ms | 0.4587 | 0.5793 | 47.83% | 23.72% | 22.29% |
| MMSRFormer | 0 s | 3,919.5 | 26.12M | 618.85 | 52.62 ms（19.0 Hz）/ 85.36 ms | 0.3724 ± 0.0023 | 0.4802 ± 0.0068 | 51.65 ± 0.71% | 23.06 ± 0.56% | 32.44 ± 0.69% |
| RadarSFD（50 步） | 0 s | 945.3 | 868.37M | 18,755.73 | 2,342.9 ms（0.43 Hz）/ 2,262.3 ms | 0.3546 | 0.4121 | 52.92% | 25.52% | 21.81% |
| Radar-Diffusion | 0 s | 459.2 | 33.99M | 53.02 | 50.35 ms（19.9 Hz）/ 55.82 ms | 0.3242 ± 0.0019 | 0.3760 ± 0.0020 | 57.44 ± 0.43% | 23.02 ± 0.18% | 33.21 ± 0.47% |
| **PolarSkipNet（本文）** | **0 s** | **1,265.5** | **2.32M** | **29.79** | **12.05 ms（83.0 Hz）/ 13.82 ms** | **0.2938 ± 0.0052** | **0.3625 ± 0.0070** | **60.98 ± 0.62%** | **30.35 ± 0.68%** | **35.66 ± 0.48%** |

<p align="center">
  <img src="assets/fig5_radarhd_qualitative.png" width="96%" alt="RadarHD 定性对比"/>
</p>

<p align="center">
  <img src="assets/fig8_kcurve_and_hist.png" width="96%" alt="统一点数预算 K 曲线与 ROI 响应分布"/>
</p>

### 2. 下游连续帧 ICP 配准与纯雷达自位姿建图（全部 19 条轨迹，统一阈值 `max_corr = 0.30 m`）

每步长评测 1,900 对帧，每条轨迹取连续 120 帧（`20 Hz` 下 `6.0 s`，平均 LiDAR-ICP 轨迹长 `1.31 m`；3 种子均值 ± `ddof=0` 总体标准差）。

| 方法 | 相邻帧 ICP (cm / °)↓ | 相邻收敛率↑ | 跨一帧 ICP (cm / °)↓ | 跨帧收敛率↑ | 自位姿 ATE (m)↓ | 建图 IoU↑ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| U-Net | 3.36 ± 0.22 / 0.63 ± 0.03° | 99.93% | 5.23 ± 0.13 / 0.89 ± 0.01° | 99.70% | 1.015 ± 0.073 | 19.1 ± 0.9% |
| MMSRFormer | 2.87 ± 0.03 / 0.42 ± 0.01° | 100.0% | 4.88 ± 0.07 / 0.66 ± 0.01° | 100.0% | 0.569 ± 0.066 | 34.7 ± 0.6% |
| RadarSFD | 9.50 / 1.03° | 99.95% | 10.78 / 1.19° | 99.95% | 0.715 | 30.8% |
| Radar-Diffusion（独立噪声） | 11.50 ± 0.29 / 1.26 ± 0.05° | 100.0% | 12.42 ± 0.24 / 1.38 ± 0.03° | 99.98% | 0.739 ± 0.069 | 34.7 ± 1.0% |
| Radar-Diffusion（固定噪声） | **1.31 ± 0.01 / 0.23 ± 0.00°** | 100.0% | **3.14 ± 0.01 / 0.48 ± 0.01°** | 100.0% | 0.500 ± 0.024 | 35.2 ± 0.6% |
| **PolarSkipNet（本文）** | 1.82 ± 0.09 / 0.31 ± 0.01° | **100.0%** | 3.55 ± 0.04 / 0.53 ± 0.01° | **100.0%** | **0.365 ± 0.040** | **40.5 ± 0.7%** |

<p align="center">
  <img src="assets/fig6_quantitative_analysis.png" width="96%" alt="延迟拆解与连续帧 ICP 误差"/>
</p>

### 3. ColoRadar 跨数据集与跨场景迁移（5 处未见场景，3,000 帧）

TI AWR1843 与 AWR1843 BOOST 属同系列单芯片雷达。**直接迁移**直接加载 RadarHD 权重，PolarSkipNet 沿用纯源域阈值（`τ_hi = 0.006, τ_lo = 0.002, d = 0.35, ρ_w = 0.15`）。**5 折 LOBO 微调**在 4 处源场景上微调并测试留出场景（`PT` 表示加载 RadarHD 权重微调 800 步，`lr = 3e-5`，`wd = 1e-2`，源场景标定阈值 `τ = 0.30/0.10`；从头训练 `UNet-1.93M` 参考值为 `572.2` 点、CD `0.4566 m`、F1@20 `53.13%`）。

| 协议 / 方法 | 平均点数 | CD (m)↓ | MHD (m)↓ | F1@20cm↑ | F1@30cm↑ |
| :--- | :---: | :---: | :---: | :---: | :---: |
| *直接迁移：* U-Net（3s） | 472.0 | 0.6780 ± 0.0250 | 0.9992 ± 0.0385 | 30.58 ± 0.68% | 40.19 ± 0.81% |
| *直接迁移：* RadarHD（41 帧） | 1,416.1 | 0.7293 | 0.8985 | 25.76% | 34.20% |
| *直接迁移：* RadarSFD | 574.0 | 0.6798 | 0.8453 | 27.67% | 36.83% |
| *直接迁移：* Radar-Diffusion（3s） | 310.5 | 0.5944 ± 0.0089 | 0.7159 ± 0.0107 | 32.73 ± 0.77% | 42.86 ± 0.81% |
| *直接迁移：* MMSRFormer（3s） | 2,528.5 | 0.5728 ± 0.0062 | 0.7224 ± 0.0158 | 36.94 ± 0.30% | 46.10 ± 0.19% |
| ***直接迁移：* PolarSkipNet（3s，`0.006/0.002`）** | **1,043.7** | **0.4904 ± 0.0093** | **0.6282 ± 0.0156** | **38.95 ± 0.56%** | **50.02 ± 0.61%** |
| *LOBO：* MMSRFormer（1s） | 1,074.3 | 0.6392 | 0.9955 | 47.67% | 55.60% |
| *LOBO：* Radar-Diffusion（1s） | 850.1 | 0.4545 | 0.6013 | 48.54% | 57.77% |
| *LOBO：* CartUNet-2.31M-PT（3s） | 704.7 | 0.4252 ± 0.0174 | 0.5840 ± 0.0305 | 52.45 ± 1.55% | 63.04 ± 1.44% |
| *LOBO：* UNet-1.93M-PT（3s） | 798.3 | 0.4179 ± 0.0046 | 0.5758 ± 0.0078 | 53.48 ± 0.77% | **63.92 ± 0.58%** |
| ***LOBO：* PolarSkipNet-PT（3s，1.8 分钟/折）** | **723.4** | **0.4153 ± 0.0102** | **0.5729 ± 0.0135** | **53.85 ± 0.10%** | 63.74 ± 0.25% |

<p align="center">
  <img src="assets/fig7_coloradar_zeroshot.png" width="96%" alt="ColoRadar 直接跨数据集迁移定性对比"/>
</p>

<p align="center">
  <img src="assets/fig9_failure_cases.png" width="96%" alt="RadarHD 与 ColoRadar 典型失败案例"/>
</p>

### 4. 消融实验（RadarHD 18,575 帧 + 19 轨 ICP/ATE，3 种子）

#### (a) 内部结构与五通道极坐标输入消融

| 模型配置 | CD (m)↓ | F1@20cm↑ | F1@5cm↑ | Adj ICP (cm)↓ | 自位姿 ATE (m)↓ |
| :--- | :---: | :---: | :---: | :---: | :---: |
| 无多尺度极坐标跳连 | 0.2956 ± 0.0042 | 60.04 ± 0.45% | 29.47 ± 0.37% | 2.05 ± 0.02 | 0.440 ± 0.039 |
| 无角度空洞卷积（`dilation=(1,1)`） | 0.3009 ± 0.0099 | 60.34 ± 0.39% | 29.37 ± 0.14% | 1.84 ± 0.02 | 0.439 ± 0.019 |
| 1-ch：`[I_raw]` | 0.3009 ± 0.0042 | 59.75 ± 0.44% | 28.36 ± 0.55% | 2.18 ± 0.10 | 0.456 ± 0.022 |
| 2-ch：`[I_log, I_raw]` | 0.3042 ± 0.0019 | 59.55 ± 0.12% | 28.23 ± 0.48% | 2.04 ± 0.05 | 0.418 ± 0.025 |
| 4-ch：`[I_raw, r/R_max, cos θ, sin θ]` | 0.2941 ± 0.0024 | 60.70 ± 0.30% | 29.39 ± 0.33% | 1.83 ± 0.05 | 0.417 ± 0.012 |
| **完整 PolarSkipNet（5-ch）** | **0.2938 ± 0.0052** | **60.98 ± 0.62%** | **30.35 ± 0.68%** | **1.82 ± 0.09** | **0.365 ± 0.040** |

#### (b) 同参数量、同输入、同读出下的三类坐标映射路线对比

| 坐标处理路线 | 参数量 | GFLOPs↓ | CD (m)↓ | F1@20cm↑ | F1@5cm↑ | ≥6m F1↑ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| 输入先插值笛卡尔 U-Net | 2.31M | 37.83 | 0.3012 ± 0.0033 | 59.10 ± 0.21% | 27.48 ± 0.24% | 19.78 ± 0.58% |
| 极坐标解码 + 浮点后投影 U-Net | 2.31M | 37.83 | 0.3019 ± 0.0037 | 59.27 ± 0.21% | 27.79 ± 0.35% | 19.76 ± 0.76% |
| **PolarSkipNet（网内多尺度映射）** | **2.32M** | **29.79** | **0.2938 ± 0.0052** | **60.98 ± 0.62%** | **30.35 ± 0.68%** | **24.90 ± 0.55%** |

---

## 快速开始

### 1. 环境安装

```bash
git clone https://github.com/WuXiaoyuuuuu/PolarSkipNet.git
cd PolarSkipNet
pip install -r requirements.txt
```

运行自检测试（验证精确参数量 `2,318,713`、前反向传播、全部消融配置、双阈值读出确定性、评测指标、2D CA-CFAR 及自带权重加载）：

```bash
python tests/test_smoke.py
```

### 2. 单帧推理

仓库 [`checkpoints/`](checkpoints/README.md) 目录已直接随附 3 个随机种子的预训练权重（每个仅 `9.0 MB`），克隆后即可直接推理：

```bash
python scripts/infer_single.py \
  --ckpt checkpoints/polarskipnet_radarhd_seed45.pth \
  --input-png /path/to/R_248_308.png \
  --out-dir outputs/
```

### 3. RadarHD 从头训练

```bash
python scripts/train.py \
  --data-root /path/to/RadarHD/dataset_5 \
  --out-ckpt checkpoints/polarskipnet_custom.pth \
  --steps 8000 --batch-size 16 --lr 3e-4 --seed 45
```

支持通过命令行参数复现全部结构与通道消融（`--input-mode 1ch|2ch|4ch|5ch`、`--no-polar-skips`、`--no-azimuth-dilation`）。自带权重在全部 25 条训练轨迹上训练；如需留出验证轨迹，可传入 `--exclude-trajs 116 127 138`。

注：`--no-polar-skips` 会同时移除解码器 `dec64`、`dec128` 与 `dec256` 的三处极坐标跳连拼接（参数减少 `10,264`，由 `2,318,713` 降至 `2,308,449`），同时保留 `s64` 作为解码器入口特征。

### 4. 全测试集评测与延迟基准

```bash
# RadarHD 全部 18,575 帧评测（FP16）
python scripts/eval_radarhd.py \
  --ckpt checkpoints/polarskipnet_radarhd_seed45.pth \
  --radar-dir /path/to/dataset_5/test/radar \
  --gt-pcd-dir /path/to/gt_label_pcds \
  --fp16

# 严格等点数 Same-K 对照（例如 K=945 对齐 RadarSFD）
python scripts/eval_radarhd.py \
  --ckpt checkpoints/polarskipnet_radarhd_seed45.pth \
  --radar-dir /path/to/dataset_5/test/radar \
  --gt-pcd-dir /path/to/gt_label_pcds \
  --same-k 945 --fp16

# 2D CA-CFAR 传统信号处理基线评测
python scripts/eval_cacfar2d.py \
  --radar-dir /path/to/dataset_5/test/radar \
  --gt-pcd-dir /path/to/gt_label_pcds

# 严格 Batch=1 延迟与 GFLOPs 实测
python scripts/benchmark_latency.py --fp16

# 等点数读出消融对照（表 4c：dual | topk | rand_far | rand_roi | single）
python scripts/eval_radarhd.py \
  --ckpt checkpoints/polarskipnet_radarhd_seed45.pth \
  --radar-dir /path/to/dataset_5/test/radar \
  --gt-pcd-dir /path/to/gt_label_pcds \
  --readout-mode topk --fp16 --out-json outputs/topk_s45.json

# 下游连续帧 ICP、自位姿 ATE 与二维占据建图（需安装 open3d）
python scripts/eval_downstream_icp_mapping.py \
  --data-root /path/to/RadarHD/dataset_5 \
  --ckpt checkpoints/polarskipnet_radarhd_seed45.pth \
  --gt-pcd-dir /path/to/gt_label_pcds \
  --out-json outputs/downstream_s45.json

# ColoRadar 直接跨数据集迁移或 5 折 LOBO 微调
python scripts/eval_coloradar.py \
  --config configs/coloradar.yaml \
  --projected-root /path/to/coloradar_projected \
  --ckpt checkpoints/polarskipnet_radarhd_seed45.pth \
  --mode zeroshot --out-json outputs/coloradar_zs_s45.json

# 训练表 4(b) 同参数量坐标路线对照模型（2,314,617 参数，37.83 GFLOPs）
python scripts/train.py \
  --data-root /path/to/RadarHD/dataset_5 \
  --out-ckpt checkpoints/input_interp_cart_s43.pth \
  --coord-route input_interp_cart --seed 43  # 或 polar_decode_postproj

# 12 档对数尺度 ROI 响应校准、Brier、ECE 与直方图
python scripts/eval_calibration_bins.py \
  --ckpt checkpoints/polarskipnet_radarhd_seed45.pth \
  --radar-dir /path/to/dataset_5/test/radar \
  --lidar-dir /path/to/dataset_5/test/lidar \
  --fp16 --out-json outputs/calib_s45.json

# 缓存基线连续响应图的跨读出移植（.png/.npy/.npz；dual | quantile | topk）
python scripts/eval_baseline_readout.py \
  --pred-dir /path/to/baseline_maps --pattern "pred_*.png" \
  --gt-pcd-dir /path/to/gt_label_pcds \
  --mode quantile --q-main-frac 0.037393 --q-weak-frac 0.080704 \
  --out-json outputs/baseline_quant.json

# 轨迹级配对精确 Wilcoxon、Holm-Bonferroni 校正、聚类自助 95% 置信区间与 ddof=0/1
python scripts/compute_stats.py \
  --method-json outputs/psnet_s43.json outputs/psnet_s44.json outputs/psnet_s45.json \
  --baseline topk=outputs/topk_s45.json
```

### 5. 评测口径与实现说明

- **标准差口径（`ddof=0` / `ddof=1`）**：上表汇报 3 种子总体标准差（`ddof=0`）。PolarSkipNet 在 RadarHD 默认配置（`d=0.35`）下的样本标准差（`ddof=1`）为：CD `±0.0064 m`、MHD `±0.0086 m`、F1@20cm `±0.76%`、F1@5cm `±0.83%`、`≥6m` 召回 `±0.58%`。`scripts/compute_stats.py` 同时输出两项。
- **两阶段训练与选参协议**：取点阈值仅在训练侧留出轨迹 `{116, 127, 138}` 上锁定（`scripts/train.py` 支持 `--exclude-trajs 116 127 138`），随后在全部 25 条官方训练轨迹（`22,781` 帧）上重训得到发布权重；19 条测试轨迹（`18,575` 帧）全程不参与调参。
- **权重衰减**：RadarHD 从头训练（`scripts/train.py`、`configs/radarhd.yaml`）使用 AdamW `weight_decay=1e-4`；ColoRadar 5 折 LOBO 微调（`configs/coloradar.yaml`）使用 `weight_decay=1e-2`，读出阈值 `0.30/0.10` 在源训练场景上验证锁定（正类像素先验高出 `4.43×`：`42,308` 像素内占 `3.34%`，RadarHD `102,946` 像素内占 `0.753%`）。
- **官方 RadarHD `±70°` 雷达掩码**：上游 `create_dataset` 将雷达热图裁剪至 `±70°`，导致 `17/64` 角度列恒零（`±70°` 外 14 列及 `arcsin` 分箱空隙 `k=7,10,54`）。在完整 `±90°` 评测半圆中，`16.30%` 的官方测试 `.pcd` 真值点（以及 `22.67%` 的极坐标 `L_*.png` 标签像素）位于 `|θ|>70°`。严格限定 `|θ| ≤ 70°` 评测时，PolarSkipNet 仍达 **`59.82 ± 0.62%`（`ddof=1: 0.75%`）F1@20cm** 与 **`0.2850 m`（`ddof=1: 0.0052 m`）CD**（领先 Radar-Diffusion `55.96%` 达 `+3.86 pp`，领先 RadarSFD `50.83%` 达 `+8.99 pp`）。
- **指标定义**：所有 P/R/F1 与建图 IoU 均为**逐帧/逐轨迹宏平均**（`mean(F1_i) ≠ harmonic(mean(P_i), mean(R_i))`）。MHD 采用均值型 Dubuisson-Jain 定义 `max(mean(p2g), mean(g2p))`，与 RadarHD 原文的中位数最近邻 MHD 不同；本文各表所有对比方法统一采用同一实现。在全部 18,575 帧 RadarHD 测试集（`±90°`）上，已测学习型模型空输出帧数均为 `0`，官方 GT 点云中仅 `238 / 13,198,866`（`0.0018%`）个点略超出 `r = 10.8 m`（最大 `10.848 m`）。`--same-k` 对输出点云做确定性事后随机下采样（至多 `K` 点）。
- **坐标约定与 ColoRadar 半格核验**：RadarHD 官方 `R_*.png` 与 `L_*.png` 按含端点 `np.linspace(0, 10.8, 256)` 及 `np.linspace(-90°, 90°, W)` 离散，与 `F.grid_sample(..., align_corners=True)` 一致（`W=64` 与 `W=512` 角度误差均为 `0.0000°`）。`build_polar_geo_channels()`（`polarskipnet/geometry.py`）与 `project_coloradar_heatmap()`（`polarskipnet/dataset.py`）使用 `+0.5` 栅格中心；在现有 `+0.5` ColoRadar 缓存上改用精确 `align_corners=False` 推理后，F1@20cm 达 **`39.41 ± 0.65%`（`+0.46 pp`，4/5 场景提升）**，重采样 `linspace` 为 `38.91%`，证实半格偏移未虚高迁移成绩。
- **Soft-Dice 阈值压缩因果验证**：去掉 Soft-Dice（`wbce_only`，`seed=43`）后，ROI 响应均值上升 `2.26×`（`0.01452` 对 `0.00644`），验证锁定阈值回到常规区间 **`(0.20, 0.05)`**（相对默认 `0.006` 高 `33×`，相对验证 `0.01` 高 `20×`）；此时双阈值取点仍比单阈值（`0.30`）高 `+3.77 pp` F1@20cm（`59.92%` 对 `56.15%`，CD 降 `50.0 mm`），比等点数 Top-K 高 `+6.74 pp`。
- **延迟与计算量**：表 1 六个学习型模型均在同一张 RTX 4090 D 上按严格 `Batch=1`（`PyTorch 2.14.0+cu130`）统一实测原生 FP16（`.half()`）与 FP32 延迟。PolarSkipNet 端到端耗时为 FP16 `12.05 ms`（`83.0 Hz`，GPU `11.19 ms` + CPU 取点 `0.86 ms`）、FP32 `13.82 ms`（`72.4 Hz`）。`29.79 GFLOPs` 由 PyTorch `FlopCounterMode` 统计（仅含卷积算子）。
- **安全加载**：仓库全部脚本统一使用 `torch.load(..., weights_only=True)`。

---

## 目录结构

```text
PolarSkipNet/
├── polarskipnet/           # 核心代码（坐标映射、模型、损失、双阈值取点、数据集与指标）
├── scripts/                # 训练（含 --coord-route）、RadarHD 评测、基线跨读出、12 档校准、2D CA-CFAR、ColoRadar、ICP/建图、统计检验、单帧推理与延迟基准
├── configs/                # RadarHD 与 ColoRadar 配置文件
├── checkpoints/            # 3 个随机种子预训练权重（每个 9.0 MB）
├── assets/                 # 论文最新高清图表
├── tests/                  # 自动化完整性与冒烟测试
├── README.md               # 英文说明文档
└── README_zh.md            # 中文说明文档
```

## 开源协议

本项目基于 [MIT License](LICENSE) 开源。
