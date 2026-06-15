# ODE Residuals — Diagnostic Report

**Definition:** $r(t) = \theta_{\text{obs}}(t) - \hat\theta_{\text{ODE}}(t)$

> **Disclaimer:** The residual r(t) is computed for diagnostic
> purposes only. It must **NOT** be used as an input feature for the
> wind estimator (GRU/LSTM), as doing so would leak future
> information and violate the causality constraint (CON-2).

**Model:** PAHMFastModel (pure ODE, no residual)
**Trajectories:** 38
**Mean RMSE:** 15.7624

## Per-Trajectory Residual Statistics

| File | Split | RMSE | MSE | Mean | Std | Min | Max |
|------|-------|------|-----|------|-----|-----|-----|
| Altos_1.csv | train | 25.5674 | 653.6943 | 19.28 | 16.79 | -14.51 | 83.92 |
| Altos_2.csv | train | 24.2385 | 587.5037 | 18.66 | 15.47 | -15.79 | 75.99 |
| Altos_4.csv | train | 24.6004 | 605.1818 | 18.96 | 15.67 | -13.31 | 75.19 |
| BRandom1.csv | train | 11.7053 | 137.0134 | 8.26 | 8.29 | -13.45 | 42.28 |
| BRandom2.csv | train | 11.7003 | 136.8963 | 8.30 | 8.25 | -16.96 | 42.16 |
| BRandom_me2.csv | train | 14.6279 | 213.9768 | 4.17 | 14.02 | -44.70 | 47.60 |
| BRandom_me3.csv | train | 15.3740 | 236.3597 | 7.56 | 13.39 | -43.25 | 56.35 |
| BRandom_me4.csv | train | 14.1228 | 199.4536 | 7.77 | 11.79 | -24.79 | 54.84 |
| BRandom_me5.csv | train | 14.4520 | 208.8608 | 7.82 | 12.15 | -25.19 | 55.82 |
| Control_2.csv | train | 16.6170 | 276.1246 | 8.06 | 14.53 | -37.93 | 58.67 |
| Control_3.csv | train | 16.9147 | 286.1062 | 8.33 | 14.72 | -41.77 | 60.59 |
| Control_4.csv | train | 17.0873 | 291.9774 | 6.13 | 15.95 | -53.70 | 72.07 |
| Control_5.csv | train | 17.4569 | 304.7426 | 6.16 | 16.33 | -49.30 | 81.67 |
| Control_6.csv | train | 17.1247 | 293.2542 | 6.17 | 15.97 | -52.50 | 74.87 |
| Control_7.csv | train | 13.6072 | 185.1554 | 6.87 | 11.74 | -26.65 | 40.40 |
| Control_8.csv | train | 13.5977 | 184.8987 | 6.86 | 11.74 | -25.05 | 40.50 |
| Data_1.csv | train | 13.7548 | 189.1937 | 7.35 | 11.63 | -20.78 | 41.96 |
| Data_10.csv | train | 13.5812 | 184.4500 | 7.47 | 11.35 | -20.14 | 45.04 |
| Data_2.csv | train | 13.9442 | 194.4402 | 7.48 | 11.77 | -21.04 | 45.29 |
| Data_3.csv | train | 13.0139 | 169.3619 | 7.36 | 10.73 | -19.98 | 41.56 |
| Data_4.csv | train | 13.6450 | 186.1867 | 7.53 | 11.38 | -21.18 | 45.29 |
| Data_8.csv | train | 13.0543 | 170.4150 | 7.47 | 10.70 | -19.44 | 40.99 |
| Data_9.csv | train | 13.6606 | 186.6126 | 7.45 | 11.45 | -20.94 | 44.76 |
| Manual_1.csv | train | 13.9229 | 193.8465 | 7.46 | 11.75 | -20.38 | 43.69 |
| Manual_2.csv | train | 14.2819 | 203.9740 | 7.40 | 12.21 | -23.84 | 47.29 |
| Manual_3.csv | train | 13.9905 | 195.7333 | 7.43 | 11.86 | -19.98 | 43.16 |
| Altos_5.csv | val | 24.1729 | 584.3306 | 18.63 | 15.40 | -12.29 | 72.21 |
| BRandom_me.csv | val | 14.1279 | 199.5974 | 4.25 | 13.47 | -44.12 | 44.77 |
| Control_1.csv | val | 16.7797 | 281.5575 | 8.10 | 14.69 | -33.38 | 52.51 |
| Data_5.csv | val | 14.9457 | 223.3732 | 7.56 | 12.89 | -20.94 | 48.09 |
| Rampa_1.csv | val | 11.7486 | 138.0301 | 5.95 | 10.13 | -16.41 | 39.04 |
| Altos_3.csv | test | 24.7626 | 613.1853 | 19.28 | 15.54 | -10.25 | 70.79 |
| Altos_6.csv | test | 24.3503 | 592.9378 | 18.70 | 15.60 | -16.59 | 69.56 |
| BRandom4.csv | test | 12.7894 | 163.5685 | 8.84 | 9.24 | -26.18 | 39.94 |
| Data_6.csv | test | 13.6998 | 187.6838 | 7.49 | 11.47 | -20.94 | 44.24 |
| Data_7.csv | test | 13.5671 | 184.0671 | 7.46 | 11.33 | -20.94 | 44.76 |
| Rampa_2.csv | test | 11.0494 | 122.0888 | 6.18 | 9.16 | -11.85 | 33.08 |
| Rampa_3.csv | test | 11.3331 | 128.4403 | 6.32 | 9.41 | -11.60 | 37.44 |

## Files

- Arrays: `results/stage1/residuals/arrays/resid_*.npy`
  - Columns: `[t, theta_gt, theta_pred, residual]`
- Plots: `results/stage1/residuals/plots/*.png`
- JSON: `results/stage1/residuals/residuals.json`
