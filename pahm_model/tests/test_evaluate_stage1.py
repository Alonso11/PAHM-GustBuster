"""Tests for the Stage 1 comparison evaluator (E1-18 / issue #22)."""

import csv
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

import torch

from evaluate_stage1 import MetricRow, _write_csv, evaluate
from pahm_estimator import PAHMEstimatorModel


def _write_minimal_csv(path):
    """Write a tiny PAHM-like CSV with the expected positional columns."""
    path.write_text(
        "Unnamed: 0,Latency,PWM Value,Angle\n"
        "0,0.00,0.00,0.0\n"
        "1,0.02,0.10,0.4\n"
        "2,0.04,0.12,0.8\n",
        encoding="utf-8",
    )


def _write_stage1_config(path, data_dir, splits_path, checkpoint_dir, results_dir):
    payload = {
        "seed": 425,
        "data_dir": str(data_dir),
        "splits_path": str(splits_path),
        "checkpoint_dir": str(checkpoint_dir),
        "results_dir": str(results_dir),
        "normalize_angles": True,
        "min_angle": -120,
        "max_angle": 120,
        "prepadding": 1500,
        "extension": None,
        "batch_size": 1,
        "cell_type": "gru",
        "hidden_size": 4,
        "num_layers": 1,
        "window_size": 8,
        "use_residual": False,
        "freeze_physics": True,
        "device": "cpu",
        "learning_rate": 1e-3,
        "weight_decay": 1e-5,
        "num_epochs": 1,
        "warmup_epochs": 1,
        "patience": 1,
        "lambda_1": 0.01,
        "lambda_2": 0.01,
        "dt": 0.02,
    }
    path.write_text(json.dumps(payload), encoding="utf-8")


def _write_checkpoint(path):
    model = PAHMEstimatorModel(
        dt=0.02,
        hidden_size=4,
        num_layers=1,
        cell_type="gru",
        freeze_physics=True,
        use_residual=False,
        device="cpu",
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "epoch": 0,
            "val_loss": 0.0,
            "model_state_dict": model.state_dict(),
        },
        path,
    )


def test_write_csv_uses_expected_schema(tmp_path):
    output = tmp_path / "comparison_table.csv"
    rows = [
        MetricRow(
            file="Altos_3.csv",
            split="test",
            model="ode_pure",
            mse=1.0,
            rmse_normalized=1.0,
            rmse_deg=120.0,
            improvement_vs_ode_pct=0.0,
        )
    ]

    _write_csv(rows, output)

    with output.open(encoding="utf-8") as handle:
        records = list(csv.DictReader(handle))

    assert records == [
        {
            "file": "Altos_3.csv",
            "split": "test",
            "model": "ode_pure",
            "mse": "1.00000000",
            "rmse_normalized": "1.00000000",
            "rmse_deg": "120.0000",
            "improvement_vs_ode_pct": "0.0000",
        }
    ]


def test_evaluate_writes_three_models_and_average_rows(tmp_path):
    data_dir = tmp_path / "data" / "data"
    data_dir.mkdir(parents=True)
    _write_minimal_csv(data_dir / "Altos_3.csv")
    _write_minimal_csv(data_dir / "Data_6.csv")

    splits_path = tmp_path / "results" / "stage1" / "splits.json"
    splits_path.parent.mkdir(parents=True)
    splits_path.write_text(
        json.dumps(
            {
                "splits": {
                    "train": [],
                    "val": [],
                    "test": ["Altos_3.csv", "Data_6.csv"],
                }
            }
        ),
        encoding="utf-8",
    )

    checkpoint_dir = tmp_path / "results" / "stage1" / "checkpoints"
    checkpoint_path = checkpoint_dir / "best_model.pt"
    _write_checkpoint(checkpoint_path)

    config_path = tmp_path / "configs" / "stage1_config.json"
    config_path.parent.mkdir(parents=True)
    _write_stage1_config(
        config_path,
        data_dir=data_dir,
        splits_path=splits_path,
        checkpoint_dir=checkpoint_dir,
        results_dir=tmp_path / "results" / "stage1",
    )

    output = tmp_path / "results" / "stage1" / "comparison_table.csv"
    rows = evaluate(config_path, checkpoint_path, output, device="cpu")

    assert output.exists()
    assert len(rows) == 9
    assert {row.model for row in rows} == {
        "ode_pure",
        "residual_baseline",
        "wind_estimator",
    }
    assert [row.file for row in rows if row.file != "AVERAGE"] == [
        "Altos_3.csv",
        "Altos_3.csv",
        "Altos_3.csv",
        "Data_6.csv",
        "Data_6.csv",
        "Data_6.csv",
    ]
    assert len([row for row in rows if row.file == "AVERAGE"]) == 3
