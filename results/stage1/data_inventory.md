# Data Inventory — PAHM Real Dataset

**Generated:** 2026-06-19 10:37
**Source directory:** `data/data`
**Dataloader:** `pahm_model/dataloader.py` (PAHMDataset class)

## Summary

| Metric | Value |
|--------|-------|
| Total trajectory files | 38 |
| Total rows (raw) | 208331 |
| Total rows (with 1500-step prepadding) | 265331 |
| Number of categories | 6 |

## Schema

Each CSV file contains 4 columns:

| Column | Index | Role | Description |
|--------|-------|------|-------------|
| `Unnamed: 0` | 0 | — | Row index (integer) |
| `Latency` | 1 | — | **Not usable as time.** Contains hardware clock jitter (~50% negative diffs). True dt = 0.02 s (50 Hz), see Sampling Rate section. |
| `PWM Value` | 2 | input `u` | Motor PWM signal, normalized [0, 0.25] |
| `Angle` | 3 | observation `θ` | Pendulum angle in degrees, range approximately [-120°, 120°] |

### Input / Output mapping

- **Input `u`:** `PWM Value` (column 2) — with 1500-step zero-prepadding as per dataloader
- **Observation `θ`:** `Angle` (column 3) — optionally normalized to [-1, 1] via `min_angle=-120, max_angle=120`

## Sampling Rate

> **IMPORTANT:** The `Latency` column does **not** represent cumulative
> elapsed time. Its values are near-zero with ~50% negative diffs
> (hardware clock jitter). The true sampling period is **dt = 0.02 s**
> (50 Hz), determined by:
>
> 1. Angle values are exact multiples of 0.4° (encoder resolution).
>    At dt=0.02 s, 0.4°/step = 20°/s — physically reasonable.
> 2. At dt=0.001 s the same changes would imply 400°/s — unrealistic.
> 3. The model (`pahm_fast.py`) uses dt=0.02 by default.
> 4. PWM values are quantized to ~0.002 steps (DAC resolution).

Time is reconstructed as `t[i] = i * dt` where `dt = 0.02`.

## Prepadding

The `PAHMDataset` class prepends 1500 zeros to both the PWM input and the angle output.
This means each trajectory of `N` raw rows becomes `N + 1500` timesteps.

## Categories

### Altos — High PWM step response trajectories

Files: 6 | Total raw rows: 36685 | Total padded rows: 45685

| File | Raw rows | Padded rows | Duration (s) | PWM [min, max, mean] | Angle [min, max, mean] | dt mean ± std (s) |
|------|----------|-------------|--------------|----------------------|------------------------|--------------------|
| Altos_1.csv | 6111 | 7611 | 0.0005 | [0.0, 0.25, 0.199] | [0.0, 109.2, 47.9595] | 0.0 ± 0.000332 |
| Altos_2.csv | 6114 | 7614 | 0.0006 | [0.0, 0.25, 0.1989] | [-0.8, 100.0, 47.1763] | 0.0 ± 0.00125 |
| Altos_3.csv | 6114 | 7614 | 0.0006 | [0.0, 0.25, 0.1989] | [-1.2, 95.2, 47.9485] | 0.0 ± 0.001339 |
| Altos_4.csv | 6114 | 7614 | 0.0008 | [0.0, 0.25, 0.1989] | [-0.8, 99.2, 47.5517] | 0.0 ± 0.000988 |
| Altos_5.csv | 6119 | 7619 | 0.0013 | [0.0, 0.25, 0.1987] | [0.0, 96.4, 47.1166] | 0.0 ± 0.000716 |
| Altos_6.csv | 6113 | 7613 | 0.0006 | [0.0, 0.25, 0.1989] | [-1.2, 94.8, 47.2248] | 0.0 ± 0.001099 |

### BRandom — Broad random PWM trajectories

Files: 8 | Total raw rows: 82689 | Total padded rows: 94689

| File | Raw rows | Padded rows | Duration (s) | PWM [min, max, mean] | Angle [min, max, mean] | dt mean ± std (s) |
|------|----------|-------------|--------------|----------------------|------------------------|--------------------|
| BRandom1.csv | 13006 | 14506 | 0.0014 | [0.0, 0.2, 0.1041] | [-16.8, 48.8, 17.4383] | 0.0 ± 0.000802 |
| BRandom2.csv | 13002 | 14502 | 0.0007 | [0.0, 0.2, 0.1042] | [-14.8, 47.6, 17.4806] | 0.0 ± 0.000825 |
| BRandom4.csv | 22559 | 24059 | 0.0007 | [0.0, 0.2, 0.1201] | [-20.8, 47.2, 18.9107] | 0.0 ± 0.000735 |
| BRandom_me.csv | 5759 | 7259 | 0.0002 | [0.0, 0.222, 0.0581] | [-53.6, 58.0, 9.4478] | 0.0 ± 0.000877 |
| BRandom_me2.csv | 5760 | 7260 | 0.0007 | [0.0, 0.222, 0.0581] | [-54.8, 57.2, 9.3441] | 0.0 ± 0.001128 |
| BRandom_me3.csv | 7534 | 9034 | 0.0006 | [0.0, 0.25, 0.0959] | [-28.8, 70.8, 16.758] | 0.0 ± 0.000894 |
| BRandom_me4.csv | 7534 | 9034 | 0.0006 | [0.0, 0.25, 0.0959] | [-24.4, 73.2, 17.0107] | 0.0 ± 0.00135 |
| BRandom_me5.csv | 7535 | 9035 | 0.0008 | [0.0, 0.25, 0.0959] | [-27.2, 71.2, 17.0663] | 0.0 ± 0.001264 |

### Control — PID closed-loop control trajectories

Files: 8 | Total raw rows: 40422 | Total padded rows: 52422

| File | Raw rows | Padded rows | Duration (s) | PWM [min, max, mean] | Angle [min, max, mean] | dt mean ± std (s) |
|------|----------|-------------|--------------|----------------------|------------------------|--------------------|
| Control_1.csv | 6205 | 7705 | 0.0009 | [0.0, 0.25, 0.1007] | [-42.8, 73.6, 17.1731] | 0.0 ± 0.000853 |
| Control_2.csv | 6205 | 7705 | 0.0014 | [0.0, 0.25, 0.1007] | [-43.2, 79.6, 17.1267] | 0.0 ± 0.00106 |
| Control_3.csv | 6207 | 7707 | 0.0019 | [0.0, 0.25, 0.1007] | [-46.0, 83.2, 17.4491] | 0.0 ± 0.000984 |
| Control_4.csv | 4020 | 5520 | 0.0004 | [0.0, 0.25, 0.0843] | [-49.2, 81.6, 14.4452] | 0.0 ± 0.001012 |
| Control_5.csv | 4024 | 5524 | 0.0006 | [0.0, 0.25, 0.0842] | [-51.6, 85.6, 14.472] | 0.0 ± 0.001035 |
| Control_6.csv | 4022 | 5522 | 0.0006 | [0.0, 0.25, 0.0843] | [-48.4, 81.2, 14.4908] | 0.0 ± 0.001221 |
| Control_7.csv | 4867 | 6367 | 0.0024 | [0.0, 0.226, 0.0888] | [-39.2, 61.2, 15.0841] | 0.0 ± 0.001099 |
| Control_8.csv | 4872 | 6372 | 0.0007 | [0.0, 0.226, 0.0887] | [-38.8, 62.0, 15.0542] | 0.0 ± 0.001282 |

### Data — General dataset trajectories

Files: 10 | Total raw rows: 25850 | Total padded rows: 40850

| File | Raw rows | Padded rows | Duration (s) | PWM [min, max, mean] | Angle [min, max, mean] | dt mean ± std (s) |
|------|----------|-------------|--------------|----------------------|------------------------|--------------------|
| Data_1.csv | 2585 | 4085 | 0.0015 | [0.0, 0.226, 0.1163] | [-22.4, 58.4, 20.2918] | 1e-06 ± 0.001041 |
| Data_10.csv | 2585 | 4085 | 0.0004 | [0.0, 0.226, 0.1163] | [-22.0, 62.0, 20.4757] | 0.0 ± 0.000664 |
| Data_2.csv | 2585 | 4085 | 0.0003 | [0.0, 0.226, 0.1163] | [-22.8, 62.0, 20.4944] | 0.0 ± 0.000159 |
| Data_3.csv | 2585 | 4085 | 0.0003 | [0.0, 0.226, 0.1163] | [-21.6, 59.2, 20.3099] | 0.0 ± 0.000149 |
| Data_4.csv | 2585 | 4085 | 0.0003 | [0.0, 0.226, 0.1163] | [-22.8, 61.6, 20.5699] | 0.0 ± 0.000167 |
| Data_5.csv | 2585 | 4085 | 0.0014 | [0.0, 0.226, 0.1163] | [-22.8, 65.2, 20.632] | 1e-06 ± 0.000419 |
| Data_6.csv | 2585 | 4085 | 0.0014 | [0.0, 0.226, 0.1163] | [-22.8, 61.2, 20.5144] | 1e-06 ± 0.000746 |
| Data_7.csv | 2585 | 4085 | 0.0007 | [0.0, 0.226, 0.1163] | [-22.8, 61.2, 20.4738] | 0.0 ± 0.000787 |
| Data_8.csv | 2585 | 4085 | 0.0002 | [0.0, 0.226, 0.1163] | [-20.8, 59.2, 20.4863] | 0.0 ± 0.000656 |
| Data_9.csv | 2585 | 4085 | 0.0005 | [0.0, 0.226, 0.1163] | [-22.8, 61.2, 20.4494] | 0.0 ± 0.00069 |

### Manual — Manually driven trajectories

Files: 3 | Total raw rows: 7754 | Total padded rows: 12254

| File | Raw rows | Padded rows | Duration (s) | PWM [min, max, mean] | Angle [min, max, mean] | dt mean ± std (s) |
|------|----------|-------------|--------------|----------------------|------------------------|--------------------|
| Manual_1.csv | 2583 | 4083 | 0.0005 | [0.0, 0.226, 0.1164] | [-22.0, 60.4, 20.4822] | 0.0 ± 0.000955 |
| Manual_2.csv | 2584 | 4084 | 0.001 | [0.0, 0.226, 0.1163] | [-25.6, 63.6, 20.3805] | 0.0 ± 0.000916 |
| Manual_3.csv | 2587 | 4087 | 0.0006 | [0.0, 0.226, 0.1162] | [-21.6, 60.0, 20.4015] | 0.0 ± 0.000999 |

### Rampa — Ramp input trajectories

Files: 3 | Total raw rows: 14931 | Total padded rows: 19431

| File | Raw rows | Padded rows | Duration (s) | PWM [min, max, mean] | Angle [min, max, mean] | dt mean ± std (s) |
|------|----------|-------------|--------------|----------------------|------------------------|--------------------|
| Rampa_1.csv | 4756 | 6256 | 0.0005 | [0.0, 0.25, 0.0784] | [-19.2, 68.0, 14.1892] | 0.0 ± 0.001021 |
| Rampa_2.csv | 5087 | 6587 | 0.0008 | [0.0, 0.237, 0.0818] | [-17.6, 61.6, 14.5323] | 0.0 ± 0.001437 |
| Rampa_3.csv | 5088 | 6588 | 0.0006 | [0.0, 0.237, 0.0818] | [-15.6, 63.6, 14.7063] | 0.0 ± 0.001491 |

## Global Statistics

- **PWM range:** [0.0, 0.25]
- **Angle range:** [-54.8, 109.2]
- **Min trajectory length (raw):** 2583
- **Max trajectory length (raw):** 22559
- **Min trajectory length (padded):** 4083
- **Max trajectory length (padded):** 24059
