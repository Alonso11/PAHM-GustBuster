"""Synthetic wind recovery in FILTER mode (vs the open-loop runner).

The open-loop evaluator (`eval_synthetic.py`) re-simulates the trajectory from
the initial angle using only the control, so the estimator never sees the
wind-perturbed observations -- it is structurally blind to the injected wind.

The project asks the estimator to infer tau_w from the *observed* state history
(PDF 5.2). This script feeds the estimator the OBSERVED windy trajectory
features [sin theta, cos theta, theta_dot, u] (teacher-forced / filtering) and
reads its tau_hat via WindEstimator.forward, then compares to the known tau_true.

Usage:
    uv run python pahm_model/eval_synthetic_filter.py \
        --checkpoint results/stage1/run_calibrated/best_model.pt --device cpu
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from eval_synthetic import (  # noqa: E402
    TrajectoryConfig,
    TrajectoryGenerator,
    default_patterns,
    load_model_from_checkpoint,
)

PEARSON_MIN = 0.70
NRMSE_MAX = 0.60


def _metrics(true: np.ndarray, hat: np.ndarray) -> tuple[float, float]:
    n = min(len(true), len(hat))
    true, hat = true[:n], hat[:n]
    std = float(np.std(true))
    rmse = float(np.sqrt(np.mean((true - hat) ** 2)))
    nrmse = rmse / std if std > 1e-9 else float("inf")
    if np.std(hat) < 1e-12 or std < 1e-12:
        r = 0.0
    else:
        r = float(np.corrcoef(true, hat)[0, 1])
    return r, nrmse


def main() -> None:
    ap = argparse.ArgumentParser(description="Synthetic wind recovery (filter mode)")
    ap.add_argument("--checkpoint", default="results/stage1/checkpoints/best_model.pt")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--dt", type=float, default=0.02)
    ap.add_argument("--seq-len", type=int, default=3000)
    args = ap.parse_args()

    print(f"Loading checkpoint: {args.checkpoint}")
    model = load_model_from_checkpoint(args.checkpoint, args.device, args.dt)
    model.eval()

    raw = model.get_physical_parameters()
    phys = {name: next(v for k, v in raw.items() if k.startswith(name))
            for name in ("alpha", "beta", "gamma")}
    print(f"Physical params — alpha={phys['alpha']:.2f} beta={phys['beta']:.3f} "
          f"gamma={phys['gamma']:.2f}")

    cfg = TrajectoryConfig(seq_len=args.seq_len, dt=args.dt)
    gen = TrajectoryGenerator(alpha=phys["alpha"], beta=phys["beta"],
                              gamma=phys["gamma"], cfg=cfg)

    print("=" * 75)
    print("Synthetic wind recovery — FILTER mode (observed state fed to estimator)")
    print("=" * 75)
    print(f"{'Pattern':28} {'Pearson r':>10} {'NRMSE':>8}  Pass")
    print("-" * 75)

    passed = 0
    for pattern in default_patterns():
        tau_true = pattern.generate(cfg.seq_len, cfg.dt)
        theta, u_seq = gen.generate(tau_true)            # observed windy trajectory
        theta_dot = np.gradient(theta, cfg.dt)           # derive velocity from observed theta
        u = u_seq[:, 0]

        feats = np.stack([np.sin(theta), np.cos(theta), theta_dot, u], axis=-1)
        x = torch.tensor(feats, dtype=torch.float32, device=args.device).unsqueeze(0)
        with torch.no_grad():
            tau_hat = model.wind_estimator(x).squeeze().cpu().numpy()

        r, nrmse = _metrics(tau_true, tau_hat)
        ok = (r >= PEARSON_MIN) and (nrmse <= NRMSE_MAX)
        passed += ok
        print(f"{pattern.name:28} {r:>10.4f} {nrmse:>8.4f}  {'PASS' if ok else 'FAIL'}")

    print("-" * 75)
    print(f"Passed: {passed}/{len(default_patterns())}   "
          f"(Pearson >= {PEARSON_MIN} | NRMSE <= {NRMSE_MAX})")


if __name__ == "__main__":
    main()
