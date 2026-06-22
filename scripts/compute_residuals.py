# Version: 1.0.0
# Co-authored-by: Fabián Alonso Gómez Quesada <Alonso11> and GLM (opencode-go/glm-5.1)

"""Compute and save ODE residuals r(t) = theta_obs - theta_hat_ODE.

Uses the pure-ODE baseline to generate predictions, then calculates the
residual per trajectory and stores results in
``results/stage1/residuals/``.

> **Important:** The residual r(t) is computed for diagnostic purposes
> only.  It must NOT be used as an input feature for the wind estimator.
> Using r(t) as input would leak future information and defeat the
> purpose of learning tau_w from observable quantities.
"""

import json
import os
import sys

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "pahm_model"))

from pahm_fast import PAHMFastModel

DATA_DIR = "data/data"
SPLITS_PATH = "results/stage1/splits.json"
BASELINE_PATH = "results/stage1/baselines/baseline_ode_pure.json"
OUTPUT_DIR = "results/stage1/residuals"
CALIBRATED_PHYSICS = "pahm_model/pahm_fast_v2_best.pth"

PREPADDING = 1500


class SplitLoader:
    """SRP: load split assignment from JSON."""

    def __init__(self, splits_path):
        with open(splits_path, "r") as f:
            data = json.load(f)
        self.train = data["splits"]["train"]
        self.val = data["splits"]["val"]
        self.test = data["splits"]["test"]

    def all_files(self):
        return self.train + self.val + self.test


class TrajectoryRunner:
    """SRP: run one trajectory through the pure-ODE model."""

    def __init__(self, model, dt=0.02):
        self.model = model
        self.dt = dt

    def run(self, pwm_array, angle_array_deg):
        """Return (theta_pred_deg, theta_gt_deg)."""
        seq_len = len(pwm_array)
        u_tensor = torch.tensor(pwm_array, dtype=torch.float32).view(1, -1, 1)
        initial_state = torch.tensor(
            [[angle_array_deg[0], 0.0]], dtype=torch.float32
        )
        t = torch.linspace(0, (seq_len - 1) * self.dt, seq_len)

        with torch.no_grad():
            self.model.use_residual = False
            prediction = self.model(t, u_tensor, initial_state=initial_state)

        theta_pred_deg = np.rad2deg(prediction[0, :, 0].numpy())
        return theta_pred_deg, angle_array_deg


class ResidualComputer:
    """SRP: compute r(t) = theta_obs - theta_hat_ODE and statistics."""

    @staticmethod
    def compute(theta_gt, theta_pred):
        """Return residual array and summary statistics."""
        residual = theta_gt - theta_pred
        stats = {
            "mean": float(np.mean(residual)),
            "std": float(np.std(residual)),
            "min": float(np.min(residual)),
            "max": float(np.max(residual)),
            "rmse": float(np.sqrt(np.mean(residual ** 2))),
            "mse": float(np.mean(residual ** 2)),
        }
        return residual, stats


class ResidualPlotter:
    """SRP: generate residual diagnostic plots."""

    def __init__(self, output_dir):
        self.output_dir = output_dir

    def plot_residual(self, rec):
        """Plot theta_gt, theta_pred, and residual for one trajectory."""
        fig, axes = plt.subplots(3, 1, figsize=(10, 8), sharex=True)

        t = rec["t_array"]
        axes[0].plot(t, rec["theta_gt_deg"], label="Ground truth", linewidth=0.5)
        axes[0].plot(t, rec["theta_pred_deg"], label="ODE prediction", linewidth=0.5, alpha=0.8)
        axes[0].set_ylabel(r"$\theta$ (deg)")
        axes[0].set_title(
            f"{rec['file']} [{rec['split']}] — RMSE={rec['stats']['rmse']:.2f}"
        )
        axes[0].legend(fontsize=8)
        axes[0].grid(True, alpha=0.3)

        axes[1].plot(t, rec["residual"], linewidth=0.4, color="tab:red")
        axes[1].set_ylabel(r"$r(t) = \theta_{obs} - \hat\theta_{ODE}$ (deg)")
        axes[1].grid(True, alpha=0.3)

        axes[2].hist(rec["residual"], bins=80, color="tab:red", alpha=0.7)
        axes[2].set_xlabel("Residual (deg)")
        axes[2].set_ylabel("Count")
        axes[2].axvline(0, color="black", linewidth=0.5)
        axes[2].grid(True, alpha=0.3)

        fig.tight_layout()
        out_path = os.path.join(
            self.output_dir, "plots", f"{rec['file'].replace('.csv', '.png')}"
        )
        os.makedirs(os.path.dirname(out_path), exist_ok=True)
        fig.savefig(out_path, dpi=150)
        plt.close(fig)


class ResidualReporter:
    """SRP: collect results and render markdown + JSON report."""

    def __init__(self, output_dir):
        self.output_dir = output_dir
        self.records = []

    def add(self, fname, split, stats, t_array, theta_pred_deg, theta_gt_deg, residual):
        self.records.append({
            "file": fname,
            "split": split,
            "stats": stats,
            "t_array": t_array,
            "theta_pred_deg": theta_pred_deg,
            "theta_gt_deg": theta_gt_deg,
            "residual": residual,
        })

    def save_residuals(self):
        """Save per-trajectory residual arrays as .npy."""
        res_dir = os.path.join(self.output_dir, "arrays")
        os.makedirs(res_dir, exist_ok=True)
        for rec in self.records:
            arr = np.column_stack([
                rec["t_array"],
                rec["theta_gt_deg"],
                rec["theta_pred_deg"],
                rec["residual"],
            ])
            np.save(
                os.path.join(res_dir, f"resid_{rec['file'].replace('.csv', '.npy')}"),
                arr,
            )

    def save_json(self):
        """Save summary JSON."""
        summary = {
            "model": "PAHMFastModel (pure ODE, no residual)",
            "note": "r(t) is for diagnostic purposes only. "
                    "It must NOT be used as input to the wind estimator.",
            "results": [
                {
                    "file": rec["file"],
                    "split": rec["split"],
                    "rmse": round(rec["stats"]["rmse"], 4),
                    "mse": round(rec["stats"]["mse"], 4),
                    "residual_mean": round(rec["stats"]["mean"], 4),
                    "residual_std": round(rec["stats"]["std"], 4),
                    "residual_min": round(rec["stats"]["min"], 4),
                    "residual_max": round(rec["stats"]["max"], 4),
                }
                for rec in self.records
            ],
            "mean_rmse": round(
                sum(r["stats"]["rmse"] for r in self.records) / len(self.records), 4
            ),
        }
        path = os.path.join(self.output_dir, "residuals.json")
        with open(path, "w") as f:
            json.dump(summary, f, indent=2)
        return summary

    def render_markdown(self, summary):
        """Return markdown report string."""
        lines = [
            "# ODE Residuals — Diagnostic Report",
            "",
            r"**Definition:** $r(t) = \theta_{\text{obs}}(t) - \hat\theta_{\text{ODE}}(t)$",
            "",
            "> **Disclaimer:** The residual r(t) is computed for diagnostic",
            "> purposes only. It must **NOT** be used as an input feature for the",
            "> wind estimator (GRU/LSTM), as doing so would leak future",
            "> information and violate the causality constraint (CON-2).",
            "",
            f"**Model:** {summary['model']}",
            f"**Trajectories:** {len(summary['results'])}",
            f"**Mean RMSE:** {summary['mean_rmse']:.4f}",
            "",
            "## Per-Trajectory Residual Statistics",
            "",
            "| File | Split | RMSE | MSE | Mean | Std | Min | Max |",
            "|------|-------|------|-----|------|-----|-----|-----|",
        ]
        for r in summary["results"]:
            lines.append(
                f"| {r['file']} | {r['split']} | {r['rmse']:.4f} "
                f"| {r['mse']:.4f} | {r['residual_mean']:.2f} "
                f"| {r['residual_std']:.2f} | {r['residual_min']:.2f} "
                f"| {r['residual_max']:.2f} |"
            )
        lines.append("")
        lines.append("## Files")
        lines.append("")
        lines.append("- Arrays: `results/stage1/residuals/arrays/resid_*.npy`")
        lines.append("  - Columns: `[t, theta_gt, theta_pred, residual]`")
        lines.append("- Plots: `results/stage1/residuals/plots/*.png`")
        lines.append("- JSON: `results/stage1/residuals/residuals.json`")
        lines.append("")
        return "\n".join(lines)


def main():
    """CLI entry point."""
    data_dir = sys.argv[1] if len(sys.argv) > 1 else DATA_DIR
    splits_path = sys.argv[2] if len(sys.argv) > 2 else SPLITS_PATH
    output_dir = sys.argv[3] if len(sys.argv) > 3 else OUTPUT_DIR

    dt = 0.02

    model = PAHMFastModel(device="cpu", dt=dt)
    # FR-3: el residuo debe calcularse contra la ODE base CALIBRADA (α,β,γ
    # ajustados a los datos), no contra el init α=20.  Cargamos solo la física
    # del baseline provisto; el residual_net no se usa (use_residual=False).
    _ckpt = torch.load(CALIBRATED_PHYSICS, map_location="cpu", weights_only=False)
    _state = _ckpt.get("state_dict", _ckpt)
    with torch.no_grad():
        for _name in ("log_alpha", "log_beta", "log_gamma"):
            _key = next(k for k in _state if k.endswith(_name))
            getattr(model.cell, _name).copy_(_state[_key])
    _phys = model.get_physical_parameters()
    print(f"Física calibrada: alpha={_phys['alpha (gain)']:.1f} "
          f"beta={_phys['beta (friction)']:.3f} gamma={_phys['gamma (gravity)']:.1f}")
    model.eval()

    splits = SplitLoader(splits_path)
    split_map = {}
    for f in splits.train:
        split_map[f] = "train"
    for f in splits.val:
        split_map[f] = "val"
    for f in splits.test:
        split_map[f] = "test"

    runner = TrajectoryRunner(model, dt=dt)
    residual_computer = ResidualComputer()
    reporter = ResidualReporter(output_dir)
    plotter = ResidualPlotter(output_dir)
    os.makedirs(output_dir, exist_ok=True)

    for fname in splits.all_files():
        split_name = split_map.get(fname, "unknown")
        path = os.path.join(data_dir, fname)
        df = pd.read_csv(path)

        pwm = df.iloc[:, 2].values.astype(np.float32)
        angle = df.iloc[:, 3].values.astype(np.float32)

        pwm_padded = np.concatenate([np.zeros(PREPADDING, dtype=np.float32), pwm])
        angle_padded = np.concatenate([np.zeros(PREPADDING, dtype=np.float32), angle])

        theta_pred, theta_gt = runner.run(pwm_padded, angle_padded)
        residual, stats = residual_computer.compute(theta_gt, theta_pred)
        t_array = np.arange(len(pwm_padded)) * dt

        reporter.add(
            fname, split_name, stats, t_array,
            theta_pred, theta_gt, residual,
        )
        print(f"  {fname} [{split_name}]: RMSE={stats['rmse']:.4f}")

    reporter.save_residuals()
    for rec in reporter.records:
        plotter.plot_residual(rec)

    summary = reporter.save_json()
    report = reporter.render_markdown(summary)
    report_path = os.path.join(output_dir, "residuals_report.md")
    with open(report_path, "w") as f:
        f.write(report)

    print(f"\nResiduals report: {report_path}")
    print(f"Mean RMSE: {summary['mean_rmse']:.4f}")


if __name__ == "__main__":
    main()