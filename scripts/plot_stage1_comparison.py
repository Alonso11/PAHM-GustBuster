# Version: 1.0.0
# Co-authored-by: Fabián Alonso Gómez Quesada <Alonso11> and GLM (opencode-go/glm-5.1)

"""Honest 3-panel comparison of Stage 1 model variants (L2.5 rubric fix).

Reproduce Fig. 10 with the SAME test trajectory on all three panels and the
SAME vertical scale (degrees), removing the cherry-picking signal flagged by
the rubric:

    (a) ODE pura        : calibrated physics (a~=174, b~=0.48, g~=20)
                         with `residual_net` switched OFF, no wind estimator.
    (b) ODE + residual  : same calibrated physics, `residual_net` enabled
                         (the residual baseline `pahm_fast_v2_best.pth`,
                          which absorbs model bias during base ODE training).
    (c) ODE + estimador : same calibrated physics, `residual_net` OFF and
                         the Stage-1 WindEstimator producing tau_w(t).

All three are rolled out from the same initial condition over the same
held-out TEST trajectory (default ``Altos_3.csv``, never used for training).
MSE (normalized) and RMSE (degrees) are computed on the full open-loop
sequence and shown in each panel's title.

Run::

    uv run python scripts/plot_stage1_comparison.py \
        --trajectory Altos_3.csv \
        --physics-checkpoint pahm_model/pahm_fast_v2_best.pth \
        --stage1-checkpoint results/stage1/run_calibrated/best_model.pt \
        --output results/stage1/fig10_comparison.png
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "pahm_model"))

from pahm_fast import PAHMFastModel  # noqa: E402
from pahm_estimator import PAHMEstimatorModel  # noqa: E402

DATA_DIR = ROOT / "data" / "data"
SPLITS_PATH = ROOT / "results" / "stage1" / "splits.json"
DEFAULT_PHYSICS_CKPT = "pahm_model/pahm_fast_v2_best.pth"
DEFAULT_STAGE1_CKPT = "results/stage1/run_calibrated/best_model.pt"
DEFAULT_TRAJECTORY = "Altos_3.csv"
DEFAULT_OUTPUT = "results/stage1/fig10_comparison.png"

PREPADDING = np.zeros(1500)
DT = 0.02
MIN_ANGLE_DEG, MAX_ANGLE_DEG = -120.0, 120.0
ANGLE_NORM_SLOPE = 2.0 / (MAX_ANGLE_DEG - MIN_ANGLE_DEG)
ANGLE_NORM_INTERCEPT = 1.0 - ANGLE_NORM_SLOPE * MAX_ANGLE_DEG
DEG_PER_NORM = 1.0 / ANGLE_NORM_SLOPE


def _resolve(path: str | Path) -> Path:
    p = Path(path)
    return p if p.is_absolute() else ROOT / p


def _load_split_test(splits_path: Path) -> list[str]:
    with splits_path.open(encoding="utf-8") as f:
        return json.load(f)["splits"]["test"]


def _load_trajectory(file_name: str) -> tuple[np.ndarray, np.ndarray]:
    csv_path = DATA_DIR / file_name
    if not csv_path.exists():
        raise FileNotFoundError(
            f"Trajectory CSV not found: {csv_path}. "
            "Place the verified dataset at data/data (run scripts/setup_data.sh)."
        )
    raw = np.loadtxt(csv_path, delimiter=",", skiprows=1)
    pwm_raw = raw[:, 2]
    angle_deg = raw[:, 3]

    pwm = np.concatenate((PREPADDING, pwm_raw)).reshape(-1, 1).astype(np.float32)
    angle_norm = (
        (
            np.concatenate((PREPADDING, angle_deg)) * ANGLE_NORM_SLOPE
            + ANGLE_NORM_INTERCEPT
        )
        .reshape(-1, 1)
        .astype(np.float32)
    )
    return pwm, angle_norm


def _build_pahm_fast(physics_ckpt: Path, device: str) -> PAHMFastModel:
    model = PAHMFastModel(device=device, dt=DT)
    model.load_model(str(physics_ckpt))
    model.freeze_physics()
    model.eval()
    return model


def _build_estimator(
    stage1_ckpt: Path, physics_ckpt: Path, device: str
) -> PAHMEstimatorModel:
    model = PAHMEstimatorModel(
        dt=DT,
        hidden_size=64,
        num_layers=1,
        cell_type="gru",
        freeze_physics=True,
        use_residual=False,
        tbptt_window=200,
        physics_checkpoint=str(physics_ckpt),
        device=device,
    )
    ck = torch.load(stage1_ckpt, map_location=device, weights_only=False)
    model.load_state_dict(ck["model_state_dict"])
    model.ode_model.use_residual = False
    model.eval()
    return model


def _rollout_pahm_fast(
    model: PAHMFastModel, pwm: np.ndarray, angle_norm: np.ndarray, device: str
) -> np.ndarray:
    seq_len = pwm.shape[0]
    u = torch.tensor(pwm, dtype=torch.float32).unsqueeze(0).to(device)
    init_state = torch.tensor([[float(angle_norm[0, 0]), 0.0]], dtype=torch.float32).to(
        device
    )
    t = torch.linspace(0.0, (seq_len - 1) * DT, seq_len, device=device)
    with torch.no_grad():
        pred = model(t, u, initial_state=init_state)
    return pred[0, :, 0].cpu().numpy()


def _rollout_estimator(
    model: PAHMEstimatorModel, pwm: np.ndarray, angle_norm: np.ndarray, device: str
) -> np.ndarray:
    seq_len = pwm.shape[0]
    u = torch.tensor(pwm, dtype=torch.float32).unsqueeze(0).to(device)
    init_state = torch.tensor([[float(angle_norm[0, 0]), 0.0]], dtype=torch.float32).to(
        device
    )
    t = torch.linspace(0.0, (seq_len - 1) * DT, seq_len, device=device)
    with torch.no_grad():
        pred = model(t, u, initial_state=init_state)
    return pred[0, :, 0].cpu().numpy()


def _mse_norm(pred: np.ndarray, target: np.ndarray) -> float:
    return float(np.mean((pred - target) ** 2))


def _deg_from_norm(arr_norm: np.ndarray) -> np.ndarray:
    return arr_norm * DEG_PER_NORM


def _plot(panels: list[dict], trajectory_name: str, output: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2), sharey=True)
    angle_deg_gt = _deg_from_norm(panels[0]["target"])
    time_s = np.arange(len(angle_deg_gt)) * DT

    ymax = float(np.max(np.abs(angle_deg_gt))) * 1.25 + 5.0
    ymin = -ymax

    for ax, p in zip(axes, panels):
        ax.plot(time_s, angle_deg_gt, color="black", lw=1.0, label="θ real")
        ax.plot(
            time_s,
            p["pred_deg"],
            color=p["color"],
            lw=1.0,
            alpha=0.85,
            label=p["label"],
        )
        ax.set_ylim(ymin, ymax)
        ax.set_xlabel("tiempo (s)")
        ax.set_title(
            f"({p['letter']}) {p['name']}\n"
            f"MSE = {p['mse_norm']:.4f}  RMSE = {p['rmse_deg']:.2f}°",
            fontsize=10,
        )
        ax.grid(alpha=0.3)
        ax.legend(loc="upper right", fontsize=8)

    axes[0].set_ylabel("θ (deg)")
    fig.suptitle(
        f"Comparación de modelos — trayectoria TEST {trajectory_name} "
        "(misma escala, mismo rollout, física calibrada)",
        fontsize=11,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=150)
    plt.close(fig)


def _parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="Plot honest 3-panel Stage 1 comparison (same test trajectory, same scale).",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    ap.add_argument(
        "--trajectory",
        default=DEFAULT_TRAJECTORY,
        help="Test-split CSV trajectory to plot.",
    )
    ap.add_argument(
        "--physics-checkpoint",
        default=DEFAULT_PHYSICS_CKPT,
        help="Calibrated physics + residual baseline checkpoint.",
    )
    ap.add_argument(
        "--stage1-checkpoint",
        default=DEFAULT_STAGE1_CKPT,
        help="Stage 1 wind-estimator checkpoint.",
    )
    ap.add_argument("--output", default=DEFAULT_OUTPUT, help="Output PNG path.")
    ap.add_argument("--device", default="cpu", help="torch device.")
    return ap.parse_args()


def main() -> None:
    args = _parse_args()
    physics_ckpt = _resolve(args.physics_checkpoint)
    stage1_ckpt = _resolve(args.stage1_checkpoint)
    output = _resolve(args.output)

    test_split = _load_split_test(_resolve(SPLITS_PATH))
    if args.trajectory not in test_split:
        raise SystemExit(
            f"AVISO: '{args.trajectory}' no está en el split TEST ({test_split}). "
            "Usar Altos_1.csv viola la partición train/test (fuga conceptual)."
        )

    pwm, angle_norm = _load_trajectory(args.trajectory)
    target = angle_norm[:, 0]

    device = args.device
    pure = _build_pahm_fast(physics_ckpt, device)
    pure.use_residual = False
    residual = _build_pahm_fast(physics_ckpt, device)
    residual.use_residual = True

    estimator = _build_estimator(stage1_ckpt, physics_ckpt, device)

    pure_pred = _rollout_pahm_fast(pure, pwm, angle_norm, device)
    residual_pred = _rollout_pahm_fast(residual, pwm, angle_norm, device)
    estimator_pred = _rollout_estimator(estimator, pwm, angle_norm, device)

    def _row(letter, name, pred, color):
        mse = _mse_norm(pred[1:], target[1:])
        rmse = float(np.sqrt(mse) * DEG_PER_NORM)
        return dict(
            letter=letter,
            name=name,
            label=f"θ̂ ({name})",
            color=color,
            pred_deg=_deg_from_norm(pred),
            target=target,
            mse_norm=mse,
            rmse_deg=rmse,
        )

    panels = [
        _row("a", "ODE pura", pure_pred, "#1f77b4"),
        _row("b", "ODE + residual", residual_pred, "#ff7f0e"),
        _row("c", "ODE + estimador", estimator_pred, "#2ca02c"),
    ]

    _plot(panels, args.trajectory, output)

    rel = os.path.relpath(output, ROOT)
    print(f"Figura escrita en: {rel}")
    print(f"{'panel':<7} {'config':<22} {'MSE_norm':>10} {'RMSE_deg':>10}")
    for p in panels:
        print(
            f"({p['letter']})    {p['name']:<22} {p['mse_norm']:>10.4f} {p['rmse_deg']:>10.2f}"
        )
    print(f"Trayectoria: {args.trajectory}  (split TEST → sin fuga train/test)")


if __name__ == "__main__":
    main()
