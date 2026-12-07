# Pretrained Checkpoints

All three checkpoints correspond to the full 5-channel **PolarSkipNet** (`2,318,713` parameters, `29.79 GFLOPs`) trained from scratch on RadarHD `dataset_5` for 8,000 steps with independent random seeds (`43`, `44`, `45`).

| Checkpoint | Seed | Size | SHA256 (prefix) | RadarHD 18,575 Frames (Default `d=0.35`) |
| :--- | :---: | :---: | :---: | :--- |
| `polarskipnet_radarhd_seed43.pth` | 43 | 8.91 MB | `826859c967d5acb8` | Part of 3-seed mean: CD `0.2938 ± 0.0052 m`, F1@20cm `60.98 ± 0.62%`, F1@5cm `30.35 ± 0.68%` |
| `polarskipnet_radarhd_seed44.pth` | 44 | 8.91 MB | `ab17679dc28490e2` | Part of 3-seed mean: CD `0.2938 ± 0.0052 m`, F1@20cm `60.98 ± 0.62%`, F1@5cm `30.35 ± 0.68%` |
| `polarskipnet_radarhd_seed45.pth` | 45 | 8.91 MB | `174fee7fcef1cfcc` | Part of 3-seed mean: CD `0.2938 ± 0.0052 m`, F1@20cm `60.98 ± 0.62%`, F1@5cm `30.35 ± 0.68%` |
