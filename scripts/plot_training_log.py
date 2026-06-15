"""Plot Stage 1 training curves from a training log (offline, no W&B needed).

Parses the epoch table printed by train_wind_estimator.py and saves a PNG with
train/val loss (and the loss components). Useful to review progress locally when
W&B is unreachable.

Usage:
    uv run python scripts/plot_training_log.py log_run2
    uv run python scripts/plot_training_log.py log_run2 --out curva.png
"""

import re
import sys
import argparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Línea de época: " 0  0.030879  0.037251  0.037248  0.000004  0.000000  5.00e-05  165.5s"
ROW = re.compile(
    r"^\s*(\d+)\s+([\d.eE+-]+)\s+([\d.eE+-]+)\s+([\d.eE+-]+)\s+"
    r"([\d.eE+-]+)\s+([\d.eE+-]+)\s+([\d.eE+-]+)\s+([\d.]+)s"
)


def parse(path):
    epochs, train, val, recon = [], [], [], []
    with open(path) as f:
        for line in f:
            m = ROW.match(line)
            if m:
                epochs.append(int(m.group(1)))
                train.append(float(m.group(2)))
                val.append(float(m.group(3)))
                recon.append(float(m.group(4)))
    return epochs, train, val, recon


def main():
    ap = argparse.ArgumentParser(description="Plot training curves from a log")
    ap.add_argument("log", help="Path to the training log (e.g. log_run2)")
    ap.add_argument("--out", default=None, help="Output PNG (default: <log>.png)")
    args = ap.parse_args()

    ep, tr, va, re_ = parse(args.log)
    if not ep:
        print(f"No epoch rows found in {args.log}")
        sys.exit(1)

    best = min(va)
    best_ep = ep[va.index(best)]
    print(f"{len(ep)} epochs parsed | last val={va[-1]:.6f} (ep {ep[-1]}) "
          f"| best val={best:.6f} (ep {best_ep})")

    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(ep, tr, label="train loss", lw=1.5)
    ax.plot(ep, va, label="val loss", lw=1.5)
    ax.plot(ep, re_, label="val L_recon", lw=1, ls="--", alpha=0.7)
    ax.axhline(best, color="gray", ls=":", lw=0.8)
    ax.scatter([best_ep], [best], color="red", zorder=5,
               label=f"best val {best:.5f} @ep{best_ep}")
    ax.set_xlabel("época"); ax.set_ylabel("loss")
    ax.set_title(f"Stage 1 — {args.log}")
    ax.legend(); ax.grid(alpha=0.3)
    fig.tight_layout()
    out = args.out or (args.log + ".png")
    fig.savefig(out, dpi=120)
    print(f"Figura guardada: {out}")


if __name__ == "__main__":
    main()
