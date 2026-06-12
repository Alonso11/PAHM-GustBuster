"""Evaluate Stage 1 models on the held-out test trajectories.

This is the final evaluator for E1-18 / issue #22. It compares:

* ``ode_pure``: frozen ODE with the generic residual disabled.
* ``residual_baseline``: ODE with the checkpoint's residual network enabled.
  Solo se incluye si el residual realmente se entreno (use_residual=true).
  Con un checkpoint use_residual=false el residual sigue en su init y la fila
  se OMITE para no reportar un ~0% engañoso.
* ``wind_estimator``: ODE plus WindEstimator, with residual disabled so
  ``tau_w`` is the only learned correction.

The script writes ``results/stage1/comparison_table.csv`` with per-trajectory
and average metrics.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))

from config import load_config  # noqa: E402
from dataloader import PAHMDataset  # noqa: E402
from pahm_estimator import PAHMEstimatorModel  # noqa: E402


DEFAULT_CONFIG = ROOT / "configs" / "stage1_config.json"
DEFAULT_CHECKPOINT = ROOT / "results" / "stage1" / "checkpoints" / "best_model.pt"
DEFAULT_OUTPUT = ROOT / "results" / "stage1" / "comparison_table.csv"


@dataclass(frozen=True)
class Trajectory:
    """Single test trajectory ready for model evaluation."""

    file_name: str
    pwm: torch.Tensor
    angle: torch.Tensor


@dataclass(frozen=True)
class MetricRow:
    """One CSV row for a model evaluated on one trajectory or an aggregate."""

    file: str
    split: str
    model: str
    mse: float
    rmse_normalized: float
    rmse_deg: float
    improvement_vs_ode_pct: float


def _resolve_path(path: str | Path) -> Path:
    """Resolve a possibly relative path from the repository root."""
    path = Path(path)
    if path.is_absolute():
        return path
    return ROOT / path


def _load_splits(path: Path) -> dict[str, list[str]]:
    with path.open(encoding="utf-8") as handle:
        payload = json.load(handle)
    return payload["splits"]


def _load_test_trajectories(cfg, splits_path: Path) -> tuple[list[Trajectory], float]:
    """Load only the held-out test trajectories, preserving split order."""
    if not Path(cfg.data.data_dir).is_absolute():
        data_dir = ROOT / cfg.data.data_dir
    else:
        data_dir = Path(cfg.data.data_dir)

    if not data_dir.exists():
        raise FileNotFoundError(
            f"Dataset directory not found: {data_dir}. "
            "Stage 1 evaluation expects the verified CSV dataset at data/data."
        )

    dataset = PAHMDataset(
        root_dir=str(data_dir),
        normalize_angles=cfg.data.normalize_angles,
        min_angle=cfg.data.min_angle,
        max_angle=cfg.data.max_angle,
        extension=cfg.data.extension,
    )
    file_to_idx = {name: idx for idx, name in enumerate(dataset.file_names)}
    test_files = _load_splits(splits_path)["test"]

    missing = [name for name in test_files if name not in file_to_idx]
    if missing:
        raise FileNotFoundError(
            "Test split files are missing from the dataset: "
            + ", ".join(sorted(missing))
        )

    trajectories = []
    for file_name in test_files:
        pwm, angle = dataset[file_to_idx[file_name]]
        trajectories.append(Trajectory(file_name=file_name, pwm=pwm, angle=angle))
    return trajectories, dataset.angle_norm_slope


def _load_checkpoint(path: Path, device: str) -> dict:
    if not path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {path}")
    return torch.load(path, map_location=device, weights_only=False)


# La capa final del residual_net se inicializa en uniform(-1e-4, 1e-4) y solo
# se entrena cuando use_residual=true.  La fila `residual_baseline` únicamente
# tiene sentido si ese residual de verdad aprendió: con un checkpoint
# entrenado con use_residual=false el residual sigue en su init y comparar
# contra él es ruido (~0% de mejora) que confunde la tabla.
_RESIDUAL_INIT_ABS_MAX = 1e-4


def _residual_is_trained(checkpoint: dict) -> bool:
    """True si el residual_net del checkpoint se entrenó (salió de su init)."""
    state_dict = checkpoint["model_state_dict"]
    weights = [
        v for k, v in state_dict.items()
        if "residual_net" in k and k.endswith("weight")
    ]
    if not weights:
        return False
    # Margen 10x sobre el init para distinguir "entrenado" de "en init".
    return float(weights[-1].abs().max()) > 10 * _RESIDUAL_INIT_ABS_MAX


def _build_estimator(cfg, checkpoint: dict, device: str, use_residual: bool) -> PAHMEstimatorModel:
    """Build and load the Stage 1 estimator with the requested residual mode."""
    physics_checkpoint = cfg.model.physics_checkpoint
    if physics_checkpoint:
        physics_checkpoint = str(_resolve_path(physics_checkpoint))

    model = PAHMEstimatorModel(
        dt=cfg.ode.dt,
        hidden_size=cfg.model.hidden_size,
        num_layers=cfg.model.num_layers,
        cell_type=cfg.model.cell_type,
        freeze_physics=cfg.model.freeze_physics,
        use_residual=use_residual,
        tbptt_window=cfg.model.tbptt_window,
        physics_checkpoint=physics_checkpoint,
        device=device,
    )
    model.load_state_dict(checkpoint["model_state_dict"])
    if physics_checkpoint:
        model._load_calibrated_physics(physics_checkpoint, device)
    model.ode_model.use_residual = use_residual
    model.eval()
    return model


def _mse(pred: torch.Tensor, target: torch.Tensor) -> float:
    return float(torch.mean((pred - target) ** 2).item())


def _rmse_deg(mse: float, angle_norm_slope: float) -> float:
    return float(np.sqrt(mse) / angle_norm_slope)


def _evaluate_trajectory(
    trajectory: Trajectory,
    cfg,
    pure_model: PAHMEstimatorModel,
    residual_model: PAHMEstimatorModel | None,
    wind_model: PAHMEstimatorModel,
    device: str,
) -> dict[str, float]:
    """Evaluate the model variants on one trajectory.

    ``residual_model`` es *None* cuando el checkpoint no entrenó el residual;
    en ese caso la fila ``residual_baseline`` se omite.
    """
    u = trajectory.pwm.unsqueeze(0).to(device)
    target = trajectory.angle.unsqueeze(0).to(device)[:, 1:, :1]
    seq_len = u.shape[1]
    time = torch.linspace(0, (seq_len - 1) * cfg.ode.dt, seq_len, device=device)

    with torch.no_grad():
        pure_model.ode_model.use_residual = False
        pred_ode = pure_model.ode_model(time, u)[:, 1:, :1]

        wind_model.ode_model.use_residual = False
        pred_wind = wind_model(time, u)[:, 1:, :1]

        metrics = {
            "ode_pure": _mse(pred_ode, target),
            "wind_estimator": _mse(pred_wind, target),
        }

        if residual_model is not None:
            residual_model.ode_model.use_residual = True
            pred_residual = residual_model.ode_model(time, u)[:, 1:, :1]
            metrics["residual_baseline"] = _mse(pred_residual, target)

    return metrics


def _make_row(
    file_name: str,
    model_name: str,
    mse: float,
    ode_mse: float,
    angle_norm_slope: float,
) -> MetricRow:
    improvement = 100.0 * (ode_mse - mse) / ode_mse if ode_mse else 0.0
    rmse_normalized = float(np.sqrt(mse))
    return MetricRow(
        file=file_name,
        split="test",
        model=model_name,
        mse=mse,
        rmse_normalized=rmse_normalized,
        rmse_deg=_rmse_deg(mse, angle_norm_slope),
        improvement_vs_ode_pct=improvement,
    )


def _average_rows(
    rows: list[MetricRow],
    angle_norm_slope: float,
    models: list[str],
) -> list[MetricRow]:
    averages: list[MetricRow] = []
    ode_mean = float(np.mean([row.mse for row in rows if row.model == "ode_pure"]))

    for model_name in models:
        mse = float(np.mean([row.mse for row in rows if row.model == model_name]))
        averages.append(_make_row("AVERAGE", model_name, mse, ode_mean, angle_norm_slope))
    return averages


def _write_csv(rows: list[MetricRow], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "file",
                "split",
                "model",
                "mse",
                "rmse_normalized",
                "rmse_deg",
                "improvement_vs_ode_pct",
            ],
        )
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    "file": row.file,
                    "split": row.split,
                    "model": row.model,
                    "mse": f"{row.mse:.8f}",
                    "rmse_normalized": f"{row.rmse_normalized:.8f}",
                    "rmse_deg": f"{row.rmse_deg:.4f}",
                    "improvement_vs_ode_pct": f"{row.improvement_vs_ode_pct:.4f}",
                }
            )


def evaluate(config_path: Path, checkpoint_path: Path, output_path: Path, device: str) -> list[MetricRow]:
    """Run the complete Stage 1 comparison evaluation."""
    cfg = load_config(str(config_path))
    cfg.data.splits_path = str(_resolve_path(cfg.data.splits_path))
    trajectories, angle_norm_slope = _load_test_trajectories(
        cfg,
        Path(cfg.data.splits_path),
    )
    checkpoint = _load_checkpoint(checkpoint_path, device)

    # El residual solo aporta una comparación válida si de verdad se entrenó.
    # Con un checkpoint use_residual=false sigue en su init, así que omitimos
    # `residual_baseline` para no contaminar la tabla con un ~0% engañoso.
    residual_trained = _residual_is_trained(checkpoint)
    if residual_trained:
        model_names = ["ode_pure", "residual_baseline", "wind_estimator"]
    else:
        model_names = ["ode_pure", "wind_estimator"]
        print(
            "AVISO: el residual_net de este checkpoint esta en su inicializacion "
            "(no se entreno con use_residual=true).\n"
            "       Se OMITE la fila 'residual_baseline': compararla seria ruido "
            "(~0%). El numero relevante es 'wind_estimator' vs 'ode_pure'.",
            file=sys.stderr,
        )

    pure_model = _build_estimator(cfg, checkpoint, device, use_residual=False)
    wind_model = _build_estimator(cfg, checkpoint, device, use_residual=False)
    residual_model = (
        _build_estimator(cfg, checkpoint, device, use_residual=True)
        if residual_trained else None
    )

    rows: list[MetricRow] = []
    for trajectory in trajectories:
        metrics = _evaluate_trajectory(
            trajectory,
            cfg,
            pure_model,
            residual_model,
            wind_model,
            device,
        )
        ode_mse = metrics["ode_pure"]
        for model_name in model_names:
            rows.append(
                _make_row(
                    trajectory.file_name,
                    model_name,
                    metrics[model_name],
                    ode_mse,
                    angle_norm_slope,
                )
            )

    rows.extend(_average_rows(rows, angle_norm_slope, model_names))
    _write_csv(rows, output_path)
    return rows


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compare Stage 1 ODE, residual baseline, and wind estimator on test split.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--config", default=str(DEFAULT_CONFIG), help="Stage 1 config JSON.")
    parser.add_argument("--checkpoint", default=str(DEFAULT_CHECKPOINT), help="Stage 1 checkpoint.")
    parser.add_argument("--output", default=str(DEFAULT_OUTPUT), help="Output CSV path.")
    parser.add_argument(
        "--device",
        default="cpu",
        help="Evaluation device. CPU is the default to avoid competing with training runs.",
    )
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    try:
        rows = evaluate(
            config_path=_resolve_path(args.config),
            checkpoint_path=_resolve_path(args.checkpoint),
            output_path=_resolve_path(args.output),
            device=args.device,
        )
    except FileNotFoundError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise SystemExit(2) from exc

    output = _resolve_path(args.output)
    averages = [row for row in rows if row.file == "AVERAGE"]
    print(f"Comparison table written to: {os.path.relpath(output, ROOT)}")
    print(f"{'model':<20} {'mse':>12} {'rmse_deg':>10} {'impr_vs_ode':>12}")
    for row in averages:
        print(
            f"{row.model:<20} {row.mse:>12.8f} "
            f"{row.rmse_deg:>10.4f} {row.improvement_vs_ode_pct:>11.2f}%"
        )


if __name__ == "__main__":
    main()
