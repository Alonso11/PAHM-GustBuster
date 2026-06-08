# ODE Residuals — Diagnostic Report

**Definition:** $r(t) = \theta_{\text{obs}}(t) - \hat\theta_{\text{ODE}}(t)$

> **Disclaimer:** The residual r(t) is computed for diagnostic
> purposes only. It must **NOT** be used as an input feature for the
> wind estimator (GRU/LSTM), as doing so would leak future
> information and violate the causality constraint (CON-2).

**Model:** PAHMFastModel (pure ODE, no residual)
**Trajectories:** 38
**Mean RMSE:** 23.5162

## Per-Trajectory Residual Statistics

| File | Split | RMSE | MSE | Mean | Std | Min | Max |
|------|-------|------|-----|------|-----|-----|-----|
| Altos_1.csv | train | 42.8008 | 1831.9109 | 34.31 | 25.59 | -0.22 | 103.71 |
| Altos_2.csv | train | 41.7084 | 1739.5868 | 33.68 | 24.60 | -0.83 | 91.46 |
| Altos_4.csv | train | 42.0286 | 1766.3993 | 33.98 | 24.73 | -0.89 | 90.66 |
| BRandom1.csv | train | 18.6141 | 346.4857 | 13.97 | 12.31 | -17.04 | 45.60 |
| BRandom2.csv | train | 18.6142 | 346.4888 | 14.00 | 12.26 | -14.64 | 43.61 |
| BRandom_me2.csv | train | 18.0538 | 325.9381 | 6.68 | 16.77 | -53.91 | 53.59 |
| BRandom_me3.csv | train | 20.9265 | 437.9185 | 12.53 | 16.76 | -30.88 | 63.49 |
| BRandom_me4.csv | train | 20.3749 | 415.1363 | 12.74 | 15.90 | -24.27 | 65.89 |
| BRandom_me5.csv | train | 20.6753 | 427.4688 | 12.79 | 16.24 | -26.67 | 64.19 |
| Control_2.csv | train | 22.6811 | 514.4302 | 12.52 | 18.91 | -44.14 | 76.95 |
| Control_3.csv | train | 23.1080 | 533.9807 | 12.78 | 19.25 | -46.75 | 80.38 |
| Control_4.csv | train | 20.7213 | 429.3715 | 9.56 | 18.39 | -52.32 | 75.20 |
| Control_5.csv | train | 20.9032 | 436.9442 | 9.58 | 18.58 | -50.21 | 74.14 |
| Control_6.csv | train | 20.7317 | 429.8038 | 9.59 | 18.38 | -52.07 | 73.84 |
| Control_7.csv | train | 19.8265 | 393.0916 | 10.48 | 16.83 | -38.35 | 57.20 |
| Control_8.csv | train | 19.8582 | 394.3461 | 10.46 | 16.88 | -37.29 | 57.93 |
| Data_1.csv | train | 20.0003 | 400.0117 | 11.61 | 16.29 | -22.38 | 56.27 |
| Data_10.csv | train | 19.9028 | 396.1217 | 11.72 | 16.08 | -21.93 | 59.87 |
| Data_2.csv | train | 20.1874 | 407.5319 | 11.73 | 16.43 | -22.73 | 59.78 |
| Data_3.csv | train | 19.5536 | 382.3441 | 11.62 | 15.73 | -21.58 | 56.27 |
| Data_4.csv | train | 19.9722 | 398.8901 | 11.78 | 16.13 | -22.78 | 59.38 |
| Data_8.csv | train | 19.5692 | 382.9521 | 11.73 | 15.66 | -20.82 | 55.09 |
| Data_9.csv | train | 19.9185 | 396.7473 | 11.71 | 16.12 | -22.73 | 59.15 |
| Manual_1.csv | train | 20.1610 | 406.4666 | 11.72 | 16.40 | -21.98 | 58.27 |
| Manual_2.csv | train | 20.3188 | 412.8529 | 11.66 | 16.64 | -25.53 | 61.47 |
| Manual_3.csv | train | 20.2252 | 409.0574 | 11.68 | 16.51 | -21.58 | 57.87 |
| Altos_5.csv | val | 41.6156 | 1731.8619 | 33.64 | 24.49 | -0.27 | 87.75 |
| BRandom_me.csv | val | 17.7338 | 314.4879 | 6.76 | 16.39 | -52.71 | 54.67 |
| Control_1.csv | val | 22.9192 | 525.2889 | 12.55 | 19.17 | -42.35 | 70.95 |
| Data_5.csv | val | 20.9928 | 440.6961 | 11.82 | 17.35 | -22.73 | 61.69 |
| Rampa_1.csv | val | 18.6819 | 349.0142 | 9.70 | 15.96 | -19.49 | 60.53 |
| Altos_3.csv | test | 42.3224 | 1791.1891 | 34.30 | 24.79 | -1.12 | 86.35 |
| Altos_6.csv | test | 41.7611 | 1743.9867 | 33.72 | 24.64 | -1.10 | 85.70 |
| BRandom4.csv | test | 19.8458 | 393.8549 | 15.72 | 12.12 | -20.54 | 42.81 |
| Data_6.csv | test | 20.0226 | 400.9036 | 11.75 | 16.21 | -22.73 | 59.07 |
| Data_7.csv | test | 19.9087 | 396.3553 | 11.72 | 16.09 | -22.73 | 59.15 |
| Rampa_2.csv | test | 18.0745 | 326.6881 | 10.09 | 14.99 | -18.02 | 54.78 |
| Rampa_3.csv | test | 18.3031 | 335.0033 | 10.23 | 15.18 | -16.20 | 57.70 |

## Files

- Arrays: `results/stage1/residuals/arrays/resid_*.npy`
  - Columns: `[t, theta_gt, theta_pred, residual]`
- Plots: `results/stage1/residuals/plots/*.png`
- JSON: `results/stage1/residuals/residuals.json`
