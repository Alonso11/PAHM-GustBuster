"""Evaluate wind-torque recovery and real-data plausibility for Stage 1.

This script closes E1-19 / issue #21. It produces:

* synthetic recovery metrics comparing known ``tau_w`` against estimated
  ``tau_w``;
* real trajectory plausibility summaries for estimated ``tau_w(t)``;
* plots and a Markdown report under ``results/stage1/wind_validation/``.

The evaluation is intentionally diagnostic. It does not use qualitative
plausibility as a substitute for synthetic recovery metrics.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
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
DEFAULT_OUTPUT_DIR = ROOT / "results" / "stage1" / "wind_validation"


@dataclass(frozen=True)
class SyntheticPattern:
    """Definition for a known synthetic wind torque."""

    name: str
    description: str
    tau: np.ndarray


@dataclass(frozen=True)
class SyntheticMetric:
    """Recovery metrics for one synthetic pattern."""

    pattern: str
    description: str
    tau_mse: float
    tau_rmse: float
    tau_nrmse: float
    tau_corr: float
    theta_mse: float
    tau_true_abs_max: float
    tau_est_abs_max: float
    tau_est_std: float
    plot_path: str


@dataclass(frozen=True)
class RealTauSummary:
    """Plausibility summary for one real trajectory."""

    file: str
    tau_mean: float
    tau_std: float
    tau_abs_max: float
    tau_smoothness: float
    plot_path: str


def _resolve_path(path: str | Path) -> Path:
    path = Path(path)
    if path.is_absolute():
        return path
    return ROOT / path


def _load_splits(path: Path) -> dict[str, list[str]]:
    with path.open(encoding="utf-8") as handle:
        return json.load(handle)["splits"]


def _load_dataset(cfg) -> PAHMDataset:
    data_dir = _resolve_path(cfg.data.data_dir)
    if not data_dir.exists():
        raise FileNotFoundError(
            f"Dataset directory not found: {data_dir}. "
            "Run scripts/setup_data.sh or place the verified CSVs in data/data."
        )
    return PAHMDataset(
        root_dir=str(data_dir),
        normalize_angles=cfg.data.normalize_angles,
        min_angle=cfg.data.min_angle,
        max_angle=cfg.data.max_angle,
        extension=cfg.data.extension,
    )


def _load_model(cfg, checkpoint_path: Path, device: str) -> tuple[PAHMEstimatorModel, dict]:
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    physics_checkpoint = cfg.model.physics_checkpoint
    if physics_checkpoint:
        physics_checkpoint = str(_resolve_path(physics_checkpoint))

    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model = PAHMEstimatorModel(
        dt=cfg.ode.dt,
        hidden_size=cfg.model.hidden_size,
        num_layers=cfg.model.num_layers,
        cell_type=cfg.model.cell_type,
        freeze_physics=cfg.model.freeze_physics,
        use_residual=False,
        tbptt_window=cfg.model.tbptt_window,
        physics_checkpoint=physics_checkpoint,
        device=device,
    )
    model.load_state_dict(checkpoint["model_state_dict"])
    if physics_checkpoint:
        model._load_calibrated_physics(physics_checkpoint, device)
    model.ode_model.use_residual = False
    model.eval()
    return model, checkpoint


def _test_trajectories(dataset: PAHMDataset, splits_path: Path) -> list[tuple[str, torch.Tensor]]:
    file_to_idx = {name: idx for idx, name in enumerate(dataset.file_names)}
    test_files = _load_splits(splits_path)["test"]
    missing = [name for name in test_files if name not in file_to_idx]
    if missing:
        raise FileNotFoundError(
            "Test split files are missing from data/data: " + ", ".join(sorted(missing))
        )
    return [(name, dataset[file_to_idx[name]][0]) for name in test_files]


def _synthetic_patterns(seq_len: int, amplitude: float, seed: int) -> list[SyntheticPattern]:
    rng = np.random.default_rng(seed)
    steps = np.arange(seq_len, dtype=np.float32)
    center = seq_len / 2.0

    calm = np.zeros(seq_len, dtype=np.float32)

    step = np.zeros(seq_len, dtype=np.float32)
    step[seq_len // 4 : 3 * seq_len // 4] = amplitude

    width = seq_len / 12.0
    gust = amplitude * np.exp(-0.5 * ((steps - center) / width) ** 2)

    sine = amplitude * np.sin(2.0 * np.pi * steps / max(seq_len, 1) * 3.0)

    noise = rng.standard_normal(seq_len).astype(np.float32)
    kernel = np.ones(31, dtype=np.float32) / 31.0
    turbulent = amplitude * np.convolve(noise, kernel, mode="same")

    return [
        SyntheticPattern("calm", "zero injected torque", calm),
        SyntheticPattern("step", "sustained positive torque in the middle half", step),
        SyntheticPattern("gust", "single smooth Gaussian gust", gust.astype(np.float32)),
        SyntheticPattern("sine", "three-cycle sinusoidal torque", sine.astype(np.float32)),
        SyntheticPattern("turbulent", "smoothed random low-frequency torque", turbulent.astype(np.float32)),
    ]


def _pearson(true_tau: np.ndarray, est_tau: np.ndarray) -> float:
    if np.std(true_tau) < 1e-9 or np.std(est_tau) < 1e-9:
        return float("nan")
    return float(np.corrcoef(true_tau, est_tau)[0, 1])


def _plot_synthetic(
    pattern: SyntheticPattern,
    tau_est: np.ndarray,
    theta_synth: np.ndarray,
    theta_pred: np.ndarray,
    dt: float,
    output_dir: Path,
) -> str:
    limit = min(len(pattern.tau), len(tau_est))
    time = np.arange(limit) * dt
    fig, (ax_tau, ax_theta) = plt.subplots(2, 1, figsize=(10, 6), sharex=True)
    ax_tau.plot(time, pattern.tau[:limit], label="tau_w true", linewidth=1.8)
    ax_tau.plot(time, tau_est[:limit], label="tau_w estimated", linewidth=1.0)
    ax_tau.set_ylabel("tau_w")
    ax_tau.set_title(f"Synthetic recovery: {pattern.name}")
    ax_tau.grid(True, alpha=0.3)
    ax_tau.legend(fontsize=8)

    ax_theta.plot(time, theta_synth[:limit], label="theta synthetic", linewidth=1.2)
    ax_theta.plot(time, theta_pred[:limit], label="theta model", linewidth=1.0)
    ax_theta.set_xlabel("time [s]")
    ax_theta.set_ylabel("theta")
    ax_theta.grid(True, alpha=0.3)
    ax_theta.legend(fontsize=8)

    fig.tight_layout()
    path = output_dir / f"synthetic_{pattern.name}.png"
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return os.path.relpath(path, ROOT)


def _plot_real_tau(file_name: str, tau: np.ndarray, dt: float, output_dir: Path) -> str:
    time = np.arange(len(tau)) * dt
    fig, ax = plt.subplots(figsize=(10, 3.5))
    ax.plot(time, tau, linewidth=0.9)
    ax.set_title(
        f"Estimated tau_w on real test trajectory: {file_name} "
        f"(std={np.std(tau):.3e}, abs max={np.max(np.abs(tau)):.3e})"
    )
    ax.set_xlabel("time [s]")
    ax.set_ylabel("tau_w estimated")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    path = output_dir / f"real_tau_{Path(file_name).stem}.png"
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return os.path.relpath(path, ROOT)


def _evaluate_synthetic(
    model: PAHMEstimatorModel,
    control: torch.Tensor,
    cfg,
    output_dir: Path,
    amplitude: float,
) -> list[SyntheticMetric]:
    seq_len = control.shape[1]
    time = torch.linspace(0, (seq_len - 1) * cfg.ode.dt, seq_len, device=control.device)
    metrics: list[SyntheticMetric] = []

    for pattern in _synthetic_patterns(seq_len, amplitude=amplitude, seed=cfg.seed):
        tau_true = torch.tensor(pattern.tau, dtype=torch.float32, device=control.device).view(1, -1, 1)

        with torch.no_grad():
            theta_synth = model.ode_model(time, control, tau_ext=tau_true)[:, :, :1]
            theta_pred = model(time, control)[:, :, :1]
            tau_est = model._last_tau_w

        limit = tau_est.shape[1]
        tau_true_np = pattern.tau[:limit]
        tau_est_np = tau_est.flatten().cpu().numpy()
        theta_synth_np = theta_synth.flatten().cpu().numpy()
        theta_pred_np = theta_pred.flatten().cpu().numpy()

        tau_mse = float(np.mean((tau_est_np - tau_true_np) ** 2))
        tau_rmse = float(np.sqrt(tau_mse))
        tau_std = float(np.std(tau_true_np))
        tau_nrmse = tau_rmse / tau_std if tau_std > 1e-9 else float("nan")
        theta_mse = float(np.mean((theta_pred_np[:limit] - theta_synth_np[:limit]) ** 2))
        plot_path = _plot_synthetic(
            pattern,
            tau_est=tau_est_np,
            theta_synth=theta_synth_np,
            theta_pred=theta_pred_np,
            dt=cfg.ode.dt,
            output_dir=output_dir,
        )

        metrics.append(
            SyntheticMetric(
                pattern=pattern.name,
                description=pattern.description,
                tau_mse=tau_mse,
                tau_rmse=tau_rmse,
                tau_nrmse=float(tau_nrmse),
                tau_corr=_pearson(tau_true_np, tau_est_np),
                theta_mse=theta_mse,
                tau_true_abs_max=float(np.max(np.abs(tau_true_np))),
                tau_est_abs_max=float(np.max(np.abs(tau_est_np))),
                tau_est_std=float(np.std(tau_est_np)),
                plot_path=plot_path,
            )
        )

    return metrics


def _evaluate_real(
    model: PAHMEstimatorModel,
    trajectories: list[tuple[str, torch.Tensor]],
    cfg,
    output_dir: Path,
    device: str,
) -> list[RealTauSummary]:
    summaries: list[RealTauSummary] = []
    for file_name, pwm in trajectories:
        control = pwm.unsqueeze(0).to(device)
        seq_len = control.shape[1]
        time = torch.linspace(0, (seq_len - 1) * cfg.ode.dt, seq_len, device=device)
        with torch.no_grad():
            model(time, control)
            tau = model._last_tau_w.flatten().cpu().numpy()

        smoothness = float(np.mean(np.diff(tau) ** 2)) if len(tau) > 1 else 0.0
        plot_path = _plot_real_tau(file_name, tau, cfg.ode.dt, output_dir)
        summaries.append(
            RealTauSummary(
                file=file_name,
                tau_mean=float(np.mean(tau)),
                tau_std=float(np.std(tau)),
                tau_abs_max=float(np.max(np.abs(tau))),
                tau_smoothness=smoothness,
                plot_path=plot_path,
            )
        )
    return summaries


def _write_synthetic_csv(metrics: list[SyntheticMetric], path: Path) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(SyntheticMetric.__dataclass_fields__))
        writer.writeheader()
        for metric in metrics:
            writer.writerow(metric.__dict__)


def _write_real_csv(summaries: list[RealTauSummary], path: Path) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(RealTauSummary.__dataclass_fields__))
        writer.writeheader()
        for summary in summaries:
            writer.writerow(summary.__dict__)


def _fmt(value: float, digits: int = 4) -> str:
    if np.isnan(value):
        return "nan"
    return f"{value:.{digits}g}"


def _write_report(
    synthetic: list[SyntheticMetric],
    real: list[RealTauSummary],
    checkpoint: dict,
    source_file: str,
    cfg,
    output_dir: Path,
) -> Path:
    report = output_dir / "wind_validation_report.md"
    synthetic_mean_corr = np.nanmean([metric.tau_corr for metric in synthetic])
    synthetic_mean_nrmse = np.nanmean([metric.tau_nrmse for metric in synthetic])
    real_mean_std = np.mean([summary.tau_std for summary in real])
    real_mean_smoothness = np.mean([summary.tau_smoothness for summary in real])

    lines = [
        "# Stage 1 Wind Validation",
        "",
        "## Context",
        "",
        "- Issue: E1-19 / #21.",
        f"- Checkpoint epoch: `{checkpoint.get('epoch', 'unknown')}`.",
        f"- Checkpoint validation loss: `{checkpoint.get('val_loss', 'unknown')}`.",
        f"- Physics checkpoint: `{cfg.model.physics_checkpoint or 'none'}`.",
        f"- Synthetic control source: `{source_file}` from the held-out test split.",
        "- Wind estimator evaluated with `use_residual=false`.",
        "",
        "## Synthetic Recovery Metrics",
        "",
        "| Pattern | tau RMSE | tau NRMSE | corr | theta MSE | tau true abs max | tau est abs max |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for metric in synthetic:
        lines.append(
            f"| {metric.pattern} | {_fmt(metric.tau_rmse)} | {_fmt(metric.tau_nrmse)} "
            f"| {_fmt(metric.tau_corr)} | {_fmt(metric.theta_mse)} "
            f"| {_fmt(metric.tau_true_abs_max)} | {_fmt(metric.tau_est_abs_max)} |"
        )

    lines.extend(
        [
            "",
            "## Real-Trajectory Plausibility",
            "",
            "| File | tau mean | tau std | tau abs max | smoothness |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    for summary in real:
        lines.append(
            f"| {summary.file} | {_fmt(summary.tau_mean)} | {_fmt(summary.tau_std)} "
            f"| {_fmt(summary.tau_abs_max)} | {_fmt(summary.tau_smoothness)} |"
        )

    lines.extend(
        [
            "",
            "## Discussion",
            "",
            f"- Mean synthetic correlation, ignoring constant patterns, is `{_fmt(float(synthetic_mean_corr))}`.",
            f"- Mean synthetic NRMSE, ignoring constant patterns, is `{_fmt(float(synthetic_mean_nrmse))}`.",
            f"- Real test trajectories have mean tau standard deviation `{_fmt(float(real_mean_std))}` "
            f"and mean smoothness `{_fmt(float(real_mean_smoothness))}`.",
            "- The synthetic metrics are the quantitative check. Real-data plots are only a plausibility review, because real trajectories do not provide ground-truth wind torque.",
            "- If recovery metrics are weak while real tau magnitudes remain small and smooth, the current checkpoint should be treated as conservative rather than as strong evidence of physical wind recovery.",
            "",
            "## Output Files",
            "",
            "- `synthetic_recovery_metrics.csv`",
            "- `real_tau_summary.csv`",
            "- `synthetic_*.png`",
            "- `real_tau_*.png`",
            "",
        ]
    )
    report.write_text("\n".join(lines), encoding="utf-8")
    return report


def evaluate(config_path: Path, checkpoint_path: Path, output_dir: Path, device: str, amplitude: float):
    cfg = load_config(str(config_path))
    cfg.data.data_dir = str(_resolve_path(cfg.data.data_dir))
    cfg.data.splits_path = str(_resolve_path(cfg.data.splits_path))

    output_dir.mkdir(parents=True, exist_ok=True)
    dataset = _load_dataset(cfg)
    trajectories = _test_trajectories(dataset, Path(cfg.data.splits_path))
    model, checkpoint = _load_model(cfg, checkpoint_path, device=device)

    source_file, source_pwm = trajectories[0]
    synthetic = _evaluate_synthetic(
        model,
        control=source_pwm.unsqueeze(0).to(device),
        cfg=cfg,
        output_dir=output_dir,
        amplitude=amplitude,
    )
    real = _evaluate_real(model, trajectories, cfg, output_dir, device=device)

    _write_synthetic_csv(synthetic, output_dir / "synthetic_recovery_metrics.csv")
    _write_real_csv(real, output_dir / "real_tau_summary.csv")
    report = _write_report(synthetic, real, checkpoint, source_file, cfg, output_dir)
    return synthetic, real, report


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate synthetic wind recovery and real tau_w plausibility.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--config", default=str(DEFAULT_CONFIG), help="Stage 1 config JSON.")
    parser.add_argument("--checkpoint", default=str(DEFAULT_CHECKPOINT), help="Stage 1 checkpoint.")
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT_DIR), help="Output directory.")
    parser.add_argument("--device", default="cpu", help="Evaluation device.")
    parser.add_argument("--amplitude", type=float, default=0.05, help="Synthetic tau_w amplitude.")
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    try:
        synthetic, real, report = evaluate(
            config_path=_resolve_path(args.config),
            checkpoint_path=_resolve_path(args.checkpoint),
            output_dir=_resolve_path(args.output_dir),
            device=args.device,
            amplitude=args.amplitude,
        )
    except FileNotFoundError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise SystemExit(2) from exc

    print(f"Wind validation report written to: {os.path.relpath(report, ROOT)}")
    print(f"{'pattern':<12} {'tau_rmse':>10} {'tau_nrmse':>10} {'corr':>10}")
    for metric in synthetic:
        print(
            f"{metric.pattern:<12} {metric.tau_rmse:>10.4g} "
            f"{metric.tau_nrmse:>10.4g} {_fmt(metric.tau_corr):>10}"
        )
    print(f"Real trajectories summarized: {len(real)}")


if __name__ == "__main__":
    main()
