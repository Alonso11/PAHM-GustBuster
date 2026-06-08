# Version: 1.0.0
# Co-authored-by: Fabián Alonso Gómez Quesada <Alonso11> and GLM (opencode-go/glm-5.1)

"""Exploratory Data Analysis of PAHM real trajectories.

Generates plots and statistics for theta(t), u(t) and theta_dot(t),
detects anomalous trajectories, and saves results to
``results/stage1/eda/``.
"""

import os
import sys
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

DATA_DIR = "data/data"
OUTPUT_DIR = "results/stage1/eda"

CATEGORIES = {
    "Altos": "High PWM step response",
    "BRandom": "Broad random PWM",
    "Control": "PID closed-loop control",
    "Data": "General dataset",
    "Manual": "Manually driven",
    "Rampa": "Ramp input",
}

ANGLE_RANGE = (-120, 120)
HIGH_ANG_VEL_STD = 1e6


def categorize(filename):
    """Return the trajectory category for *filename*."""
    prefix = filename.replace(".csv", "").split("_")[0].split(".")[0]
    if prefix in CATEGORIES:
        return prefix
    for key in CATEGORIES:
        if filename.startswith(key):
            return key
    return "Other"


class TrajectoryLoader:
    """SRP: load and preprocess a single CSV trajectory."""

    def __init__(self, filepath):
        df = pd.read_csv(filepath)
        df.columns = ["index", "latency", "pwm", "angle"]
        df["dt"] = df["latency"].diff()
        df["angle_dot"] = self._safe_angle_dot(df)
        self.df = df

    @staticmethod
    def _safe_angle_dot(df):
        """Compute angular velocity handling near-zero dt."""
        latency = df["latency"].values.astype(np.float64)
        angle = df["angle"].values.astype(np.float64)
        gradient = np.empty_like(angle)
        gradient[0] = gradient[-1] = np.nan
        for i in range(1, len(gradient) - 1):
            dt = latency[i + 1] - latency[i - 1]
            if abs(dt) < 1e-12:
                gradient[i] = np.nan
            else:
                gradient[i] = (angle[i + 1] - angle[i - 1]) / dt
        return pd.Series(gradient, index=df.index)


class StatsComputer:
    """SRP: compute summary statistics from a trajectory DataFrame."""

    def __init__(self, df):
        self.n_rows = len(df)
        self.duration = float(df["latency"].iloc[-1])
        self._compute_pwm(df)
        self._compute_angle(df)
        self._compute_angle_dot(df)

    def _compute_pwm(self, df):
        s = df["pwm"]
        self.pwm_mean = float(s.mean())
        self.pwm_std = float(s.std())
        self.pwm_min = float(s.min())
        self.pwm_max = float(s.max())

    def _compute_angle(self, df):
        s = df["angle"]
        self.angle_mean = float(s.mean())
        self.angle_std = float(s.std())
        self.angle_min = float(s.min())
        self.angle_max = float(s.max())

    def _compute_angle_dot(self, df):
        s = df["angle_dot"].replace([np.inf, -np.inf], np.nan).dropna()
        q01 = s.quantile(0.01)
        q99 = s.quantile(0.99)
        filtered = s[(s >= q01) & (s <= q99)]
        self.angle_dot_mean = float(filtered.mean()) if len(filtered) > 0 else 0.0
        self.angle_dot_std = float(filtered.std()) if len(filtered) > 0 else 0.0
        self.angle_dot_min = float(filtered.min()) if len(filtered) > 0 else 0.0
        self.angle_dot_max = float(filtered.max()) if len(filtered) > 0 else 0.0

    def as_dict(self):
        return {k: v for k, v in self.__dict__.items()}


class AnomalyDetector:
    """SRP: flag anomalous trajectories."""

    @staticmethod
    def detect(df):
        """Return a list of anomaly reason strings for *df*."""
        reasons = []
        angle_min = float(df["angle"].min())
        angle_max = float(df["angle"].max())
        if angle_min < ANGLE_RANGE[0] or angle_max > ANGLE_RANGE[1]:
            reasons.append("angle_out_of_range")
        angle_dot_valid = df["angle_dot"].replace(
            [np.inf, -np.inf], np.nan
        ).dropna()
        if len(angle_dot_valid) > 0 and angle_dot_valid.std() > HIGH_ANG_VEL_STD:
            reasons.append("high_angular_velocity_noise")
        missing = int(df[["pwm", "angle"]].isna().any(axis=1).sum())
        if missing > 0:
            reasons.append(f"missing_values_count={missing}")
        return reasons


class Plotter:
    """SRP: generate and save trajectory plots."""

    def __init__(self, output_dir):
        self.output_dir = output_dir

    def plot_trajectory(self, rec):
        """Plot theta(t), u(t), theta_dot(t) for one trajectory."""
        df = rec["df"]
        fig, axes = plt.subplots(3, 1, figsize=(10, 8), sharex=True)

        axes[0].plot(df["latency"], df["angle"], linewidth=0.5)
        axes[0].set_ylabel(r"$\theta$ (deg)")
        axes[0].set_title(
            f"{rec['file']} — {CATEGORIES.get(rec['category'], '')}"
        )

        axes[1].plot(
            df["latency"], df["pwm"], linewidth=0.5, color="tab:orange"
        )
        axes[1].set_ylabel(r"$u$ (PWM)")

        axes[2].plot(
            df["latency"], df["angle_dot"], linewidth=0.3, color="tab:green"
        )
        axes[2].set_ylabel(r"$\dot{\theta}$ (deg/s)")
        axes[2].set_xlabel("Time (s)")

        for ax in axes:
            ax.grid(True, alpha=0.3)

        fig.tight_layout()
        out_path = os.path.join(
            self.output_dir,
            rec["category"],
            rec["file"].replace(".csv", ".png"),
        )
        os.makedirs(os.path.dirname(out_path), exist_ok=True)
        fig.savefig(out_path, dpi=150)
        plt.close(fig)

    def plot_category_overview(self, records):
        """Plot all trajectories of each category overlaid."""
        groups = defaultdict(list)
        for rec in records:
            groups[rec["category"]].append(rec)

        for cat, recs in groups.items():
            fig, axes = plt.subplots(2, 1, figsize=(12, 6), sharex=True)
            for rec in recs:
                df = rec["df"]
                axes[0].plot(
                    df["latency"], df["angle"],
                    linewidth=0.4, alpha=0.7, label=rec["file"],
                )
                axes[1].plot(
                    df["latency"], df["pwm"],
                    linewidth=0.4, alpha=0.7, label=rec["file"],
                )

            axes[0].set_ylabel(r"$\theta$ (deg)")
            axes[0].set_title(f"{cat} — {CATEGORIES.get(cat, '')}")
            axes[0].legend(fontsize=6, ncol=2)
            axes[0].grid(True, alpha=0.3)

            axes[1].set_ylabel(r"$u$ (PWM)")
            axes[1].set_xlabel("Time (s)")
            axes[1].legend(fontsize=6, ncol=2)
            axes[1].grid(True, alpha=0.3)

            fig.tight_layout()
            out_path = os.path.join(self.output_dir, cat, "overview.png")
            os.makedirs(os.path.dirname(out_path), exist_ok=True)
            fig.savefig(out_path, dpi=150)
            plt.close(fig)


class ReportRenderer:
    """SRP: render the markdown EDA report."""

    def __init__(self, records, anomalies, data_dir):
        self.records = records
        self.anomalies = anomalies
        self.data_dir = data_dir

    def render(self):
        """Return the full markdown report as a string."""
        lines = []
        lines.extend(self._header())
        lines.extend(self._stats_table())
        lines.extend(self._anomalies_section())
        lines.extend(self._figures_section())
        return "\n".join(lines)

    def _header(self):
        return [
            "# Exploratory Data Analysis — PAHM Real Trajectories",
            "",
            f"**Source:** `{self.data_dir}`",
            f"**Total trajectories:** {len(self.records)}",
            "",
            "> **Note:** The latency (timestamp) column shows near-zero values",
            "> (cumulative time ranges from 0.0002s to 0.0019s), indicating that",
            "> raw dt is unreliable for computing θ̇. Angular velocity statistics",
            "> below are computed on the 1st–99th percentile to filter outliers",
            "> caused by near-zero dt intervals. A proper resampling or smoothing",
            "> step is recommended before using θ̇ in models.",
            "",
        ]

    def _stats_table(self):
        lines = [
            "## Per-Variable Statistics",
            "",
            "| File | Category | Rows | Duration (s) "
            "| θ mean±std [min,max] "
            "| u mean±std [min,max] "
            "| θ̇ mean±std [min,max] |",
            "|------|----------|------|--------------"
            "|----------------------"
            "|--------------------"
            "|--------------------------|",
        ]
        for rec in self.records:
            s = rec["stats"]
            lines.append(
                f"| {rec['file']} | {rec['category']} | {s['n_rows']} "
                f"| {s['duration']:.4f} "
                f"| {s['angle_mean']:.2f}±{s['angle_std']:.2f} "
                f"[{s['angle_min']:.1f},{s['angle_max']:.1f}] "
                f"| {s['pwm_mean']:.4f}±{s['pwm_std']:.4f} "
                f"[{s['pwm_min']:.4f},{s['pwm_max']:.4f}] "
                f"| {s['angle_dot_mean']:.2f}±{s['angle_dot_std']:.2f} "
                f"[{s['angle_dot_min']:.1f},{s['angle_dot_max']:.1f}] |"
            )
        lines.append("")
        return lines

    def _anomalies_section(self):
        lines = ["## Anomalous Trajectories", ""]
        if self.anomalies:
            lines.append("| File | Anomalies |")
            lines.append("|------|-----------|")
            for fname, reasons in self.anomalies:
                lines.append(f"| {fname} | {', '.join(reasons)} |")
        else:
            lines.append("No anomalies detected.")
        lines.append("")
        return lines

    def _figures_section(self):
        return [
            "## Figures",
            "",
            "- Individual: `results/stage1/eda/<category>/<file>.png`",
            "- Overview: `results/stage1/eda/<category>/overview.png`",
            "",
        ]


class EDARunner:
    """Orchestrates the full EDA pipeline (composition root)."""

    def __init__(self, data_dir, output_dir):
        self.data_dir = data_dir
        self.output_dir = output_dir
        self.plotter = Plotter(output_dir)
        self.records = []
        self.anomalies = []

    def load_all(self):
        """Load all CSV trajectories and compute stats/anomalies."""
        csv_files = sorted(
            f for f in os.listdir(self.data_dir) if f.endswith(".csv")
        )
        for fname in csv_files:
            path = os.path.join(self.data_dir, fname)
            loader = TrajectoryLoader(path)
            df = loader.df
            stats = StatsComputer(df).as_dict()
            anomaly = AnomalyDetector.detect(df)
            self.records.append({
                "file": fname,
                "category": categorize(fname),
                "df": df,
                "stats": stats,
                "anomaly": anomaly,
            })
            if anomaly:
                self.anomalies.append((fname, anomaly))

    def run(self):
        """Execute plotting and report generation."""
        for rec in self.records:
            self.plotter.plot_trajectory(rec)
            print(f"  Saved plot for {rec['file']}")

        print("Generating category overviews...")
        self.plotter.plot_category_overview(self.records)

        renderer = ReportRenderer(self.records, self.anomalies, self.data_dir)
        report = renderer.render()

        os.makedirs(self.output_dir, exist_ok=True)
        report_path = os.path.join(self.output_dir, "eda_report.md")
        with open(report_path, "w") as f:
            f.write(report)

        print(f"Report written to {report_path}")
        print(f"Anomalous trajectories: {len(self.anomalies)}")


def main():
    """CLI entry point."""
    data_dir = sys.argv[1] if len(sys.argv) > 1 else DATA_DIR
    output_dir = sys.argv[2] if len(sys.argv) > 2 else OUTPUT_DIR

    runner = EDARunner(data_dir, output_dir)
    runner.load_all()
    print(f"Loaded {len(runner.records)} trajectories")
    runner.run()


if __name__ == "__main__":
    main()