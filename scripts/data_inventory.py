# Version: 1.0.0
# Co-authored-by: Fabián Alonso Gómez Quesada <Alonso11> and GLM (opencode-go/glm-5.1)

"""Generate a reproducible data inventory from the PAHM real dataset.

Uses the PAHMDataset dataloader schema and produces a markdown report at
``results/stage1/data_inventory.md``.
"""

import os
import sys
from collections import defaultdict
from datetime import datetime

import pandas as pd

DATA_DIR = "data/data"
OUTPUT_PATH = "results/stage1/data_inventory.md"
PREPADDING = 1500

CATEGORIES = {
    "Altos": "High PWM step response trajectories",
    "BRandom": "Broad random PWM trajectories",
    "Control": "PID closed-loop control trajectories",
    "Data": "General dataset trajectories",
    "Manual": "Manually driven trajectories",
    "Rampa": "Ramp input trajectories",
}

COL_INDEX = 0
COL_LATENCY = 1
COL_PWM = 2
COL_ANGLE = 3


def categorize(filename):
    """Return the trajectory category for *filename*."""
    prefix = filename.replace(".csv", "").split("_")[0].split(".")[0]
    if prefix in CATEGORIES:
        return prefix
    for key in CATEGORIES:
        if filename.startswith(key):
            return key
    return "Other"


class TrajectoryStats:
    """Single-responsibility: compute statistics from one CSV trajectory."""

    def __init__(self, filepath, prepadding=PREPADDING):
        df = pd.read_csv(filepath)
        pwm = df.iloc[:, COL_PWM]
        angle = df.iloc[:, COL_ANGLE]
        latency = df.iloc[:, COL_LATENCY]
        dt = latency.diff().dropna()

        self.raw_rows = len(df)
        self.padded_rows = self.raw_rows + prepadding
        self.duration = round(float(latency.iloc[-1]), 4) if len(latency) > 1 else 0.0
        self.pwm_min = round(float(pwm.min()), 4)
        self.pwm_max = round(float(pwm.max()), 4)
        self.pwm_mean = round(float(pwm.mean()), 4)
        self.angle_min = round(float(angle.min()), 4)
        self.angle_max = round(float(angle.max()), 4)
        self.angle_mean = round(float(angle.mean()), 4)
        self.dt_mean = round(float(dt.mean()), 6) if len(dt) > 0 else 0.0
        self.dt_std = round(float(dt.std()), 6) if len(dt) > 0 else 0.0


class DataInventory:
    """Open/closed: enumerate trajectories and group by category."""

    def __init__(self, data_dir, prepadding=PREPADDING):
        self.data_dir = data_dir
        self.prepadding = prepadding
        self.records = []
        self._scan()

    def _scan(self):
        csv_files = sorted(
            f for f in os.listdir(self.data_dir) if f.endswith(".csv")
        )
        for fname in csv_files:
            path = os.path.join(self.data_dir, fname)
            stats = TrajectoryStats(path, prepadding=self.prepadding)
            self.records.append({
                "file": fname,
                "category": categorize(fname),
                **stats.__dict__,
            })

    def by_category(self):
        """Return records grouped by category, preserving CATEGORIES order."""
        groups = defaultdict(list)
        for rec in self.records:
            groups[rec["category"]].append(rec)
        return groups


class MarkdownRenderer:
    """Single-responsibility: turn inventory data into a markdown string."""

    def __init__(self, inventory, data_dir, prepadding=PREPADDING):
        self.inventory = inventory
        self.data_dir = data_dir
        self.prepadding = prepadding

    def render(self):
        """Return the full markdown report as a string."""
        records = self.inventory.records
        groups = self.inventory.by_category()
        num_categories = len(groups)

        lines = []
        lines.extend(self._header(records, num_categories))
        lines.extend(self._schema())
        lines.extend(self._sampling_rate())
        lines.extend(self._prepadding())
        lines.extend(self._categories(groups))
        lines.extend(self._global_stats(records))
        return "\n".join(lines)

    def _header(self, records, num_categories):
        total_padded = sum(r["padded_rows"] for r in records)
        total_raw = sum(r["raw_rows"] for r in records)
        return [
            "# Data Inventory — PAHM Real Dataset",
            "",
            f"**Generated:** {datetime.now().strftime('%Y-%m-%d %H:%M')}",
            f"**Source directory:** `{self.data_dir}`",
            "**Dataloader:** `pahm_model/dataloader.py` (PAHMDataset class)",
            "",
            "## Summary",
            "",
            "| Metric | Value |",
            "|--------|-------|",
            f"| Total trajectory files | {len(records)} |",
            f"| Total rows (raw) | {total_raw} |",
            f"| Total rows (with {self.prepadding}-step prepadding) | {total_padded} |",
            f"| Number of categories | {num_categories} |",
            "",
        ]

    def _schema(self):
        return [
            "## Schema",
            "",
            "Each CSV file contains 4 columns:",
            "",
            "| Column | Index | Role | Description |",
            "|--------|-------|------|-------------|",
            "| `Unnamed: 0` | 0 | — | Row index (integer) |",
            "| `Latency` | 1 | — | **Not usable as time.** Contains hardware clock jitter (~50% negative diffs). True dt = 0.02 s (50 Hz), see Sampling Rate section. |",
            "| `PWM Value` | 2 | input `u` | Motor PWM signal, normalized [0, 0.25] |",
            "| `Angle` | 3 | observation `θ` | Pendulum angle in degrees, "
            "range approximately [-120°, 120°] |",
            "",
            "### Input / Output mapping",
            "",
            f"- **Input `u`:** `PWM Value` (column 2) — "
            f"with {self.prepadding}-step zero-prepadding as per dataloader",
            "- **Observation `θ`:** `Angle` (column 3) — "
            "optionally normalized to [-1, 1] via `min_angle=-120, max_angle=120`",
            "",
        ]

    def _sampling_rate(self):
        return [
            "## Sampling Rate",
            "",
            "> **IMPORTANT:** The `Latency` column does **not** represent cumulative",
            "> elapsed time. Its values are near-zero with ~50% negative diffs",
            "> (hardware clock jitter). The true sampling period is **dt = 0.02 s**",
            "> (50 Hz), determined by:",
            ">",
            "> 1. Angle values are exact multiples of 0.4° (encoder resolution).",
            ">    At dt=0.02 s, 0.4°/step = 20°/s — physically reasonable.",
            "> 2. At dt=0.001 s the same changes would imply 400°/s — unrealistic.",
            "> 3. The model (`pahm_fast.py`) uses dt=0.02 by default.",
            "> 4. PWM values are quantized to ~0.002 steps (DAC resolution).",
            "",
            "Time is reconstructed as `t[i] = i * dt` where `dt = 0.02`.",
            "",
        ]

    def _prepadding(self):
        return [
            "## Prepadding",
            "",
            f"The `PAHMDataset` class prepends {self.prepadding} zeros "
            "to both the PWM input and the angle output.",
            f"This means each trajectory of `N` raw rows becomes "
            f"`N + {self.prepadding}` timesteps.",
            "",
        ]

    def _categories(self, groups):
        lines = ["## Categories", ""]
        for cat, desc in CATEGORIES.items():
            cat_rows = groups.get(cat, [])
            lines.append(f"### {cat} — {desc}")
            lines.append("")
            total_raw = sum(r["raw_rows"] for r in cat_rows)
            total_padded = sum(r["padded_rows"] for r in cat_rows)
            lines.append(
                f"Files: {len(cat_rows)} | "
                f"Total raw rows: {total_raw} | "
                f"Total padded rows: {total_padded}"
            )
            lines.append("")
            lines.append(
                "| File | Raw rows | Padded rows | Duration (s) "
                "| PWM [min, max, mean] "
                "| Angle [min, max, mean] "
                "| dt mean ± std (s) |"
            )
            lines.append(
                "|------|----------|-------------|--------------"
                "|----------------------"
                "|------------------------"
                "|--------------------|"
            )
            for r in cat_rows:
                lines.append(
                    f"| {r['file']} | {r['raw_rows']} | {r['padded_rows']} "
                    f"| {r['duration']} "
                    f"| [{r['pwm_min']}, {r['pwm_max']}, {r['pwm_mean']}] "
                    f"| [{r['angle_min']}, {r['angle_max']}, {r['angle_mean']}] "
                    f"| {r['dt_mean']} ± {r['dt_std']} |"
                )
            lines.append("")
        return lines

    def _global_stats(self, records):
        return [
            "## Global Statistics",
            "",
            f"- **PWM range:** "
            f"[{min(r['pwm_min'] for r in records)}, "
            f"{max(r['pwm_max'] for r in records)}]",
            f"- **Angle range:** "
            f"[{min(r['angle_min'] for r in records)}, "
            f"{max(r['angle_max'] for r in records)}]",
            f"- **Min trajectory length (raw):** "
            f"{min(r['raw_rows'] for r in records)}",
            f"- **Max trajectory length (raw):** "
            f"{max(r['raw_rows'] for r in records)}",
            f"- **Min trajectory length (padded):** "
            f"{min(r['padded_rows'] for r in records)}",
            f"- **Max trajectory length (padded):** "
            f"{max(r['padded_rows'] for r in records)}",
            "",
        ]


def main():
    """CLI entry point: build inventory and write markdown report."""
    data_dir = sys.argv[1] if len(sys.argv) > 1 else DATA_DIR
    output_path = sys.argv[2] if len(sys.argv) > 2 else OUTPUT_PATH

    inventory = DataInventory(data_dir)
    renderer = MarkdownRenderer(inventory, data_dir)
    md = renderer.render()

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, "w") as f:
        f.write(md)

    print(f"Inventory written to {output_path}")
    print(f"Total files: {len(inventory.records)}")


if __name__ == "__main__":
    main()