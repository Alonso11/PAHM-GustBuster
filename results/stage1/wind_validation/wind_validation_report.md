# Stage 1 Wind Validation

## Context

- Issue: E1-19 / #21.
- Checkpoint epoch: `53`.
- Checkpoint validation loss: `0.02261662743985653`.
- Synthetic control source: `Altos_3.csv` from the held-out test split.
- Wind estimator evaluated with `use_residual=false`.

> Historical diagnostic artifact: this report was generated before the
> calibrated-physics closure in `results/stage1/stage1_closure_report.md`.
> Keep it as #21 evidence, but use `results/stage1/run_tbptt/synthetic_eval.json`
> and the closure report as the official Stage 1 limitation/evidence source.

## Synthetic Recovery Metrics

| Pattern | tau RMSE | tau NRMSE | corr | theta MSE | tau true abs max | tau est abs max |
|---|---:|---:|---:|---:|---:|---:|
| calm | 0.02064 | nan | nan | 4.792e-06 | 0 | 0.03129 |
| step | 0.02015 | 0.806 | 0.7307 | 4.982e-06 | 0.05 | 0.03129 |
| gust | 0.01627 | 1.009 | 0.4731 | 3.169e-06 | 0.05 | 0.03129 |
| sine | 0.04127 | 1.167 | -0.02694 | 1.769e-05 | 0.05 | 0.03129 |
| turbulent | 0.02192 | 2.438 | 0.0742 | 9.244e-06 | 0.03434 | 0.03129 |

## Real-Trajectory Plausibility

| File | tau mean | tau std | tau abs max | smoothness |
|---|---:|---:|---:|---:|
| Altos_3.csv | 0.01518 | 0.01398 | 0.03129 | 1.634e-08 |
| Altos_6.csv | 0.01519 | 0.01398 | 0.03129 | 1.634e-08 |
| BRandom4.csv | 0.009778 | 0.009441 | 0.02244 | 2.208e-06 |
| Data_6.csv | 0.004343 | 0.01049 | 0.02681 | 5.338e-08 |
| Data_7.csv | 0.004343 | 0.01049 | 0.02681 | 5.338e-08 |
| Rampa_2.csv | 0.002788 | 0.01057 | 0.02597 | 1.827e-08 |
| Rampa_3.csv | 0.002786 | 0.01057 | 0.02597 | 1.827e-08 |

## Discussion

- Mean synthetic correlation, ignoring constant patterns, is `0.3128`.
- Mean synthetic NRMSE, ignoring constant patterns, is `1.355`.
- Real test trajectories have mean tau standard deviation `0.01136` and mean smoothness `3.406e-07`.
- The synthetic metrics are the quantitative check. Real-data plots are only a plausibility review, because real trajectories do not provide ground-truth wind torque.
- If recovery metrics are weak while real tau magnitudes remain small and smooth, the current checkpoint should be treated as conservative rather than as strong evidence of physical wind recovery.

## Output Files

- `synthetic_recovery_metrics.csv`
- `real_tau_summary.csv`
- `synthetic_*.png`
- `real_tau_*.png`
