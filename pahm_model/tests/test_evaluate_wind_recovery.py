"""Tests for the Stage 1 wind recovery evaluator (E1-19 / issue #21)."""

import csv
import math
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from evaluate_wind_recovery import (
    RealTauSummary,
    SyntheticMetric,
    _pearson,
    _synthetic_patterns,
    _write_real_csv,
    _write_synthetic_csv,
)


def test_synthetic_patterns_are_deterministic_and_named():
    patterns = _synthetic_patterns(seq_len=64, amplitude=0.05, seed=425)
    repeated = _synthetic_patterns(seq_len=64, amplitude=0.05, seed=425)

    assert [pattern.name for pattern in patterns] == [
        "calm",
        "step",
        "gust",
        "sine",
        "turbulent",
    ]
    assert [len(pattern.tau) for pattern in patterns] == [64, 64, 64, 64, 64]
    assert patterns[-1].tau.tolist() == repeated[-1].tau.tolist()


def test_pearson_returns_nan_for_constant_series():
    assert math.isnan(_pearson([0.0, 0.0, 0.0], [1.0, 2.0, 3.0]))


def test_write_synthetic_csv_uses_expected_schema(tmp_path):
    output = tmp_path / "synthetic_recovery_metrics.csv"
    metric = SyntheticMetric(
        pattern="step",
        description="known step",
        tau_mse=1.0,
        tau_rmse=1.0,
        tau_nrmse=2.0,
        tau_corr=0.5,
        theta_mse=0.25,
        tau_true_abs_max=0.05,
        tau_est_abs_max=0.04,
        tau_est_std=0.01,
        plot_path="results/stage1/wind_validation/synthetic_step.png",
    )

    _write_synthetic_csv([metric], output)

    with output.open(encoding="utf-8") as handle:
        records = list(csv.DictReader(handle))

    assert records == [
        {
            "pattern": "step",
            "description": "known step",
            "tau_mse": "1.0",
            "tau_rmse": "1.0",
            "tau_nrmse": "2.0",
            "tau_corr": "0.5",
            "theta_mse": "0.25",
            "tau_true_abs_max": "0.05",
            "tau_est_abs_max": "0.04",
            "tau_est_std": "0.01",
            "plot_path": "results/stage1/wind_validation/synthetic_step.png",
        }
    ]


def test_write_real_csv_uses_expected_schema(tmp_path):
    output = tmp_path / "real_tau_summary.csv"
    summary = RealTauSummary(
        file="Altos_3.csv",
        tau_mean=0.1,
        tau_std=0.2,
        tau_abs_max=0.3,
        tau_smoothness=0.4,
        plot_path="results/stage1/wind_validation/real_tau_Altos_3.png",
    )

    _write_real_csv([summary], output)

    with output.open(encoding="utf-8") as handle:
        records = list(csv.DictReader(handle))

    assert records == [
        {
            "file": "Altos_3.csv",
            "tau_mean": "0.1",
            "tau_std": "0.2",
            "tau_abs_max": "0.3",
            "tau_smoothness": "0.4",
            "plot_path": "results/stage1/wind_validation/real_tau_Altos_3.png",
        }
    ]
