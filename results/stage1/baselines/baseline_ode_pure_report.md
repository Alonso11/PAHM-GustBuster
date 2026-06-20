# Open-Loop Baseline — Pure ODE (No Residual, No Wind)

**Model:** PAHMFastModel (pure ODE, no residual)
**Trajectories:** 38
**Mean MSE (over trajectories):** 618.7265

## Per-Trajectory MSE

| File | Split | MSE |
|------|-------|-----|
| Altos_1.csv | train | 1831.9109 |
| Altos_2.csv | train | 1739.5868 |
| Altos_4.csv | train | 1766.3993 |
| BRandom1.csv | train | 346.4857 |
| BRandom2.csv | train | 346.4888 |
| BRandom_me2.csv | train | 325.9381 |
| BRandom_me3.csv | train | 437.9185 |
| BRandom_me4.csv | train | 415.1363 |
| BRandom_me5.csv | train | 427.4688 |
| Control_2.csv | train | 514.4302 |
| Control_3.csv | train | 533.9807 |
| Control_4.csv | train | 429.3715 |
| Control_5.csv | train | 436.9442 |
| Control_6.csv | train | 429.8038 |
| Control_7.csv | train | 393.0916 |
| Control_8.csv | train | 394.3461 |
| Data_1.csv | train | 400.0117 |
| Data_10.csv | train | 396.1217 |
| Data_2.csv | train | 407.5319 |
| Data_3.csv | train | 382.3441 |
| Data_4.csv | train | 398.8901 |
| Data_8.csv | train | 382.9521 |
| Data_9.csv | train | 396.7473 |
| Manual_1.csv | train | 406.4666 |
| Manual_2.csv | train | 412.8529 |
| Manual_3.csv | train | 409.0574 |
| Altos_5.csv | val | 1731.8619 |
| BRandom_me.csv | val | 314.4879 |
| Control_1.csv | val | 525.2889 |
| Data_5.csv | val | 440.6961 |
| Rampa_1.csv | val | 349.0142 |
| Altos_3.csv | test | 1791.1891 |
| Altos_6.csv | test | 1743.9867 |
| BRandom4.csv | test | 393.8549 |
| Data_6.csv | test | 400.9036 |
| Data_7.csv | test | 396.3553 |
| Rampa_2.csv | test | 326.6881 |
| Rampa_3.csv | test | 335.0033 |

## Files

- Predictions: `results/stage1/baselines/predictions/pred_*.npy`
- Plots: `results/stage1/baselines/plots/*.png`
- JSON: `results/stage1/baselines/baseline_ode_pure.json`
