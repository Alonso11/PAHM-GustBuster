# Version: 1.0.0
# Co-authored-by: Fabián Alonso Gómez Quesada <Alonso11> and GLM (opencode-go/glm-5.1)

"""Open-loop runner for pure ODE baseline (no residual, no wind estimator).

Loads each trajectory, runs the physical PAHM model forward from the
initial condition using the recorded PWM input, and computes MSE
between predicted theta and observed theta.  Results are saved to
``results/stage1/baselines/``.
"""

import argparse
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
CONFIG_PATH = "configs/stage1_config.json"
OUTPUT_DIR = "results/stage1/baselines"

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
        """Run open-loop prediction and return (theta_pred_deg, theta_gt_deg, mse)."""
        seq_len = len(pwm_array)

        u_tensor = torch.tensor(pwm_array, dtype=torch.float32).view(1, -1, 1)

        initial_state = torch.tensor([[angle_array_deg[0], 0.0]], dtype=torch.float32)

        t = torch.linspace(0, (seq_len - 1) * self.dt, seq_len)

        with torch.no_grad():
            self.model.use_residual = False
            prediction = self.model(t, u_tensor, initial_state=initial_state)

        theta_pred_deg = np.rad2deg(prediction[0, :, 0].numpy())

        theta_gt_deg = angle_array_deg

        mse = float(np.mean((theta_pred_deg - theta_gt_deg) ** 2))
        return theta_pred_deg, theta_gt_deg, mse


class BaselineReporter:
    """SRP: collect results and render markdown + JSON report."""

    def __init__(self, output_dir):
        self.output_dir = output_dir
        self.results = []

    def add(self, fname, split, mse, theta_pred_deg, theta_gt_deg, t_array):
        self.results.append(
            {
                "file": fname,
                "split": split,
                "mse": mse,
                "pred_path": f"pred_{fname.replace('.csv', '.npy')}",
                "t_array": t_array,
                "theta_pred_deg": theta_pred_deg,
                "theta_gt_deg": theta_gt_deg,
            }
        )

    def save_predictions(self):
        """Save per-trajectory prediction arrays."""
        preds_dir = os.path.join(self.output_dir, "predictions")
        os.makedirs(preds_dir, exist_ok=True)
        for r in self.results:
            np.save(
                os.path.join(preds_dir, r["pred_path"]),
                np.column_stack([r["t_array"], r["theta_pred_deg"], r["theta_gt_deg"]]),
            )

    def plot_trajectory(self, rec):
        """Plot ground truth vs ODE prediction for one trajectory."""
        fig, axes = plt.subplots(2, 1, figsize=(10, 6), sharex=True)

        t = rec["t_array"]
        axes[0].plot(t, rec["theta_gt_deg"], label="Ground truth", linewidth=0.6)
        axes[0].plot(
            t, rec["theta_pred_deg"], label="ODE prediction", linewidth=0.6, alpha=0.8
        )
        axes[0].set_ylabel(r"$\theta$ (deg)")
        axes[0].set_title(f"{rec['file']} [{rec['split']}] — MSE={rec['mse']:.2f}")
        axes[0].legend(fontsize=8)
        axes[0].grid(True, alpha=0.3)

        error = rec["theta_pred_deg"] - rec["theta_gt_deg"]
        axes[1].plot(t, error, linewidth=0.4, color="tab:red")
        axes[1].set_ylabel(r"Error $\hat\theta - \theta$ (deg)")
        axes[1].set_xlabel("Step")
        axes[1].grid(True, alpha=0.3)

        fig.tight_layout()
        out_path = os.path.join(
            self.output_dir, "plots", f"{rec['file'].replace('.csv', '.png')}"
        )
        os.makedirs(os.path.dirname(out_path), exist_ok=True)
        fig.savefig(out_path, dpi=150)
        plt.close(fig)

    def save_json(self):
        """Save summary JSON."""
        summary = {
            "model": "PAHMFastModel (pure ODE, no residual)",
            "dt": self.results[0]["t_array"][1] - self.results[0]["t_array"][0]
            if len(self.results[0]["t_array"]) > 1
            else 0.02,
            "results": [
                {"file": r["file"], "split": r["split"], "mse": round(r["mse"], 4)}
                for r in self.results
            ],
            "total_mse": round(
                sum(r["mse"] for r in self.results) / len(self.results), 4
            ),
        }
        path = os.path.join(self.output_dir, "baseline_ode_pure.json")
        with open(path, "w") as f:
            json.dump(summary, f, indent=2)
        return summary

    def render_markdown(self, summary):
        """Return markdown report string."""
        lines = [
            "# Open-Loop Baseline — Pure ODE (No Residual, No Wind)",
            "",
            f"**Model:** {summary['model']}",
            f"**Trajectories:** {len(summary['results'])}",
            f"**Mean MSE (over trajectories):** {summary['total_mse']:.4f}",
            "",
            "## Per-Trajectory MSE",
            "",
            "| File | Split | MSE |",
            "|------|-------|-----|",
        ]
        for r in summary["results"]:
            lines.append(f"| {r['file']} | {r['split']} | {r['mse']:.4f} |")
        lines.append("")
        lines.append("## Files")
        lines.append("")
        lines.append("- Predictions: `results/stage1/baselines/predictions/pred_*.npy`")
        lines.append("- Plots: `results/stage1/baselines/plots/*.png`")
        lines.append("- JSON: `results/stage1/baselines/baseline_ode_pure.json`")
        lines.append("")
        return "\n".join(lines)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Open-loop pure-ODE baseline runner (no residual, no wind).",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--data-dir",
        default=DATA_DIR,
        help="Dataset directory containing the CSV files.",
    )
    parser.add_argument(
        "--splits", default=SPLITS_PATH, help="Path to the splits.json file."
    )
    parser.add_argument(
        "--output-dir",
        default=OUTPUT_DIR,
        help="Directory for baseline report, plots and JSON.",
    )
    return parser.parse_args()


def main():
    """CLI entry point."""
    args = _parse_args()
    data_dir = args.data_dir
    splits_path = args.splits
    output_dir = args.output_dir

    dt = 0.02

    model = PAHMFastModel(device="cpu", dt=dt)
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
    reporter = BaselineReporter(output_dir)
    os.makedirs(output_dir, exist_ok=True)

    for fname in splits.all_files():
        split_name = split_map.get(fname, "unknown")
        path = os.path.join(data_dir, fname)
        df = pd.read_csv(path)

        pwm = df.iloc[:, 2].values.astype(np.float32)
        angle = df.iloc[:, 3].values.astype(np.float32)

        pwm_padded = np.concatenate([np.zeros(PREPADDING, dtype=np.float32), pwm])
        angle_padded = np.concatenate([np.zeros(PREPADDING, dtype=np.float32), angle])

        theta_pred, theta_gt, mse = runner.run(pwm_padded, angle_padded)

        t_array = np.arange(len(pwm_padded)) * dt
        reporter.add(fname, split_name, mse, theta_pred, theta_gt, t_array)
        print(f"  {fname} [{split_name}]: MSE={mse:.4f}")

    reporter.save_predictions()
    for rec in reporter.results:
        reporter.plot_trajectory(rec)

    summary = reporter.save_json()

    report = reporter.render_markdown(summary)
    report_path = os.path.join(output_dir, "baseline_ode_pure_report.md")
    with open(report_path, "w") as f:
        f.write(report)

    print(f"\nBaseline report: {report_path}")
    print(f"Mean MSE: {summary['total_mse']:.4f}")


if __name__ == "__main__":
    main()
