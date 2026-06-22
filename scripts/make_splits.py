# Version: 1.0.0
# Co-authored-by: Fabián Alonso Gómez Quesada <Alonso11> and GLM (opencode-go/glm-5.1)

"""Reproducible train/val/test split by complete trajectory.

Reads the dataset directory and config, shuffles trajectory filenames
with a fixed seed, and assigns each complete trajectory to exactly one
split. Outputs ``results/stage1/splits.json``.
"""

import argparse
import json
import os
import sys

import numpy as np

CATEGORIES = {
    "Altos": "Altos",
    "BRandom": "BRandom",
    "Control": "Control",
    "Data": "Data",
    "Manual": "Manual",
    "Rampa": "Rampa",
}

DEFAULT_CONFIG_PATH = "configs/stage1_config.json"
DEFAULT_OUTPUT_PATH = "results/stage1/splits.json"


def categorize(filename):
    """Return the trajectory category for *filename*."""
    prefix = filename.replace(".csv", "").split("_")[0].split(".")[0]
    for key in CATEGORIES:
        if prefix == key or filename.startswith(key):
            return key
    return "Other"


class SplitConfig:
    """SRP: load and hold split configuration."""

    def __init__(self, config_path):
        with open(config_path, "r") as f:
            cfg = json.load(f)
        self.seed = cfg.get("seed", 425)
        self.data_dir = cfg.get("data_dir", "data/data")
        self.train_ratio = cfg.get("train_ratio", 0.70)
        self.val_ratio = cfg.get("val_ratio", 0.15)
        self.test_ratio = cfg.get("test_ratio", 0.15)

    @property
    def ratios_sum(self):
        return self.train_ratio + self.val_ratio + self.test_ratio


class TrajectorySplitter:
    """SRP: assign complete trajectories to train/val/test splits."""

    def __init__(self, config):
        self.config = config
        self.train_files = []
        self.val_files = []
        self.test_files = []

    def split(self):
        """Shuffle and assign trajectories to splits."""
        csv_files = sorted(
            f for f in os.listdir(self.config.data_dir) if f.endswith(".csv")
        )
        rng = np.random.default_rng(self.config.seed)
        shuffled = list(csv_files)
        rng.shuffle(shuffled)

        n = len(shuffled)
        n_train = int(self.config.train_ratio * n)
        n_val = int(self.config.val_ratio * n)

        self.train_files = shuffled[:n_train]
        self.val_files = shuffled[n_train:n_train + n_val]
        self.test_files = shuffled[n_train + n_val:]

    def verify_no_overlap(self):
        """Ensure no file appears in more than one split."""
        all_files = self.train_files + self.val_files + self.test_files
        assert len(all_files) == len(set(all_files)), "Duplicate file across splits"
        assert len(all_files) == len(self.train_files) + len(self.val_files) + len(self.test_files)
        return True

    def as_dict(self):
        """Return split assignment as a serializable dict."""
        return {
            "config": {
                "seed": self.config.seed,
                "data_dir": self.config.data_dir,
                "train_ratio": self.config.train_ratio,
                "val_ratio": self.config.val_ratio,
                "test_ratio": self.config.test_ratio,
            },
            "counts": {
                "total": len(self.train_files) + len(self.val_files) + len(self.test_files),
                "train": len(self.train_files),
                "val": len(self.val_files),
                "test": len(self.test_files),
            },
            "splits": {
                "train": sorted(self.train_files),
                "val": sorted(self.val_files),
                "test": sorted(self.test_files),
            },
            "categories": {
                fname: categorize(fname)
                for fname in sorted(
                    self.train_files + self.val_files + self.test_files
                )
            },
        }


class SplitReportRenderer:
    """SRP: render a markdown summary of the split."""

    def __init__(self, data):
        self.data = data

    def render(self):
        """Return the markdown report as a string."""
        splits = self.data["splits"]
        counts = self.data["counts"]
        categories = self.data["categories"]

        lines = [
            "# Train / Val / Test Split — PAHM Real Trajectories",
            "",
            f"**Seed:** {self.data['config']['seed']}",
            f"**Data dir:** `{self.data['config']['data_dir']}`",
            f"**Ratios:** {self.data['config']['train_ratio']:.0%} / "
            f"{self.data['config']['val_ratio']:.0%} / "
            f"{self.data['config']['test_ratio']:.0%}",
            "",
            "## Counts",
            "",
            "| Split | Files |",
            "|-------|-------|",
            f"| Train | {counts['train']} |",
            f"| Val   | {counts['val']} |",
            f"| Test  | {counts['test']} |",
            f"| Total | {counts['total']} |",
            "",
            "## Train",
            "",
        ]
        for f in splits["train"]:
            lines.append(f"- `{f}` ({categories[f]})")
        lines.append("")
        lines.append("## Val")
        lines.append("")
        for f in splits["val"]:
            lines.append(f"- `{f}` ({categories[f]})")
        lines.append("")
        lines.append("## Test")
        lines.append("")
        for f in splits["test"]:
            lines.append(f"- `{f}` ({categories[f]})")
        lines.append("")
        lines.append(
            "Generated by `scripts/make_splits.py` — "
            "reproducible with the same seed."
        )
        lines.append("")
        return "\n".join(lines)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Reproducible train/val/test split by complete trajectory.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--config", default=DEFAULT_CONFIG_PATH,
                        help="Stage 1 config JSON with data_dir and ratios.")
    parser.add_argument("--output", default=DEFAULT_OUTPUT_PATH,
                        help="Output splits JSON path.")
    return parser.parse_args()


def main():
    """CLI entry point."""
    args = _parse_args()
    config_path = args.config
    output_path = args.output

    config = SplitConfig(config_path)
    splitter = TrajectorySplitter(config)
    splitter.split()
    splitter.verify_no_overlap()

    data = splitter.as_dict()

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(data, f, indent=2)
    print(f"Splits written to {output_path}")
    print(f"  Train: {data['counts']['train']} files")
    print(f"  Val:   {data['counts']['val']} files")
    print(f"  Test:  {data['counts']['test']} files")

    report_path = output_path.replace(".json", "_report.md")
    renderer = SplitReportRenderer(data)
    report = renderer.render()
    with open(report_path, "w") as f:
        f.write(report)
    print(f"Report written to {report_path}")


if __name__ == "__main__":
    main()