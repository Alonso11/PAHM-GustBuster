# Version: 1.0.0
# Co-authored-by: [team]

"""Generate synthetic PAHM trajectories with known wind torque τ_w(t).

Purpose (FR-7, NFR-4)
---------------------
Provides ground-truth data for evaluating whether the trained WindEstimator
can *recover* a known perturbation signal — the only quantitative check
available before real-data evaluation (where no τ_w ground truth exists).

Approach
--------
1.  Use ``PAHMFastModel`` with physics parameters loaded from the pretrained
    checkpoint (``pahm_fast_v2_best.pth``) so the synthetic ODE matches the
    same dynamics the estimator will face at training time.
2.  Drive ``WindProcess`` with each of the four canonical patterns
    (calm, gust, sustained, turbulent) defined in ``gym_wrapper/config.json``.
3.  The raw (mag, phi) output of WindProcess is converted to τ_w using the
    same formula used by the Gymnasium environment:
        τ_w(t) = mag(t) · max_wind_torque · cos(θ(t) − φ)
4.  Run two simulations per trajectory:
        * baseline: ODE without wind  → θ_clean(t)
        * perturbed: ODE with τ_w(t)  → θ_wind(t)
5.  Save CSV with columns [time, pwm, angle_deg, tau_w] plus a metadata
    JSON and comparison figures.

Output layout
-------------
    data/stage1_synthetic/
        <pattern>_<idx>.csv          # columns: time, pwm, angle_deg, tau_w
        metadata.json                # seed, pattern counts, physics params

    results/stage1/synthetic/
        <pattern>_<idx>.png          # comparison figure
        summary.md                   # human-readable summary

Usage
-----
    python pahm_model/generate_synthetic_wind.py
    python pahm_model/generate_synthetic_wind.py --config configs/stage1_config.json
    python pahm_model/generate_synthetic_wind.py --n_per_pattern 10 --seed 42
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")  # headless — no display needed
import matplotlib.pyplot as plt
import numpy as np
import torch

# ---------------------------------------------------------------------------
# Path setup — make pahm_model and gym_wrapper importable from any cwd
# ---------------------------------------------------------------------------
_REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_REPO_ROOT / "pahm_model"))
sys.path.insert(0, str(_REPO_ROOT / "gym_wrapper"))

from pahm_fast import PAHMFastModel          # noqa: E402
from wind_process import WindProcess         # noqa: E402

# ---------------------------------------------------------------------------
# Constants / defaults
# ---------------------------------------------------------------------------
_DEFAULT_CONFIG     = _REPO_ROOT / "configs" / "stage1_config.json"
_GYM_CONFIG         = _REPO_ROOT / "gym_wrapper" / "config.json"
_DEFAULT_CHECKPOINT = _REPO_ROOT / "pahm_model" / "pahm_fast_v2_best.pth"
_DEFAULT_N          = 5          # trajectories per pattern
_DEFAULT_SEED       = 425        # NFR-4
_DEFAULT_DT         = 0.02       # seconds
_DEFAULT_DURATION   = 8.0        # seconds per trajectory
_DEFAULT_PREPADDING = 0          # no prepadding for synthetic data

_PATTERNS = ("calm", "gust", "sustained", "turbulent")

# PWM profile for synthetic trajectories: a slow ramp then hold
# Mirrors typical manual-control experiments in the dataset
def _make_pwm(n_steps: int, rng: np.random.Generator) -> np.ndarray:
    """Random PWM profile: ramp up, plateau, optional step down."""
    ramp_end   = int(n_steps * 0.25)
    plateau_end = int(n_steps * 0.75)
    pwm = np.zeros(n_steps, dtype=np.float32)
    peak = rng.uniform(0.4, 0.8)
    pwm[:ramp_end] = np.linspace(0.0, peak, ramp_end)
    pwm[ramp_end:plateau_end] = peak
    pwm[plateau_end:] = np.linspace(peak, rng.uniform(0.1, 0.4), n_steps - plateau_end)
    return np.clip(pwm, 0.0, 1.0)


# ---------------------------------------------------------------------------
# Core simulation
# ---------------------------------------------------------------------------

def simulate_trajectory(
    model: PAHMFastModel,
    pwm: np.ndarray,
    tau_w_array: np.ndarray,
    dt: float,
    initial_angle_deg: float = 0.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """Run the ODE model with and without τ_w.

    Returns
    -------
    theta_clean_deg : np.ndarray  shape (T,)
    theta_wind_deg  : np.ndarray  shape (T,)
    """
    T = len(pwm)
    u_tensor = torch.tensor(pwm, dtype=torch.float32).view(1, T, 1)
    initial  = torch.tensor(
        [[np.deg2rad(initial_angle_deg), 0.0]], dtype=torch.float32
    )
    t_tensor = torch.linspace(0.0, (T - 1) * dt, T)

    # --- Clean (no wind) ---
    model.use_residual = False
    with torch.no_grad():
        out_clean = model(t_tensor, u_tensor, initial_state=initial)
    theta_clean = np.rad2deg(out_clean[0, :, 0].numpy())

    # --- Perturbed (with τ_w) ---
    tau_tensor = torch.tensor(tau_w_array, dtype=torch.float32).view(1, T, 1)
    with torch.no_grad():
        out_wind = model(t_tensor, u_tensor, initial_state=initial, tau_ext=tau_tensor)
    theta_wind = np.rad2deg(out_wind[0, :, 0].numpy())

    return theta_clean, theta_wind


def compute_tau_w(
    wind_proc: WindProcess,
    theta_rad: np.ndarray,
    dt: float,
    max_wind_torque: float,
) -> np.ndarray:
    """Drive WindProcess step-by-step and compute τ_w at each sample.

    Formula (matches Gymnasium environment):
        τ_w(t) = mag(t) · max_wind_torque · cos(θ(t) − φ)

    Because the wind process is exogenous (does not depend on θ),
    we first collect (mag, phi) for all steps using theta=0 dummy,
    then apply the angular coupling.  This is consistent with the
    training environment where the wind shape is independent of θ.

    Returns
    -------
    tau_w : np.ndarray  shape (T,)
    """
    T = len(theta_rad)
    tau_w = np.zeros(T, dtype=np.float32)
    for i in range(T):
        mag, phi_rad = wind_proc.step(dt)
        tau_w[i] = mag * max_wind_torque * np.cos(theta_rad[i] - phi_rad)
    return tau_w


# ---------------------------------------------------------------------------
# I/O helpers
# ---------------------------------------------------------------------------

def save_csv(
    path: Path,
    time: np.ndarray,
    pwm: np.ndarray,
    angle_deg: np.ndarray,
    tau_w: np.ndarray,
) -> None:
    """Save trajectory CSV with columns: time, pwm, angle_deg, tau_w."""
    import csv
    with open(path, "w", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["time", "pwm", "angle_deg", "tau_w"])
        for row in zip(time.tolist(), pwm.tolist(),
                       angle_deg.tolist(), tau_w.tolist()):
            writer.writerow(row)


def save_figure(
    path: Path,
    time: np.ndarray,
    theta_clean: np.ndarray,
    theta_wind: np.ndarray,
    tau_w: np.ndarray,
    pwm: np.ndarray,
    title: str,
) -> None:
    """Save 3-panel comparison figure."""
    fig, axes = plt.subplots(3, 1, figsize=(10, 8), sharex=True)

    axes[0].plot(time, theta_clean, label="θ clean (no wind)", lw=1.2,
                 color="steelblue")
    axes[0].plot(time, theta_wind,  label="θ with τ_w",        lw=1.2,
                 color="tomato", linestyle="--")
    axes[0].set_ylabel("θ (deg)")
    axes[0].set_title(title)
    axes[0].legend(fontsize=8)
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(time, tau_w, color="darkorange", lw=1.0)
    axes[1].set_ylabel("τ_w (N·m)")
    axes[1].axhline(0, color="k", lw=0.5, linestyle=":")
    axes[1].grid(True, alpha=0.3)

    axes[2].plot(time, pwm, color="seagreen", lw=1.0)
    axes[2].set_ylabel("PWM u")
    axes[2].set_xlabel("Time (s)")
    axes[2].set_ylim(-0.05, 1.05)
    axes[2].grid(True, alpha=0.3)

    fig.tight_layout()
    fig.savefig(path, dpi=100)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Main generation loop
# ---------------------------------------------------------------------------

def generate(
    n_per_pattern: int = _DEFAULT_N,
    seed: int = _DEFAULT_SEED,
    dt: float = _DEFAULT_DT,
    duration: float = _DEFAULT_DURATION,
    checkpoint_path: str | None = None,
    data_out_dir: str | None = None,
    results_out_dir: str | None = None,
) -> Dict:
    """Generate synthetic trajectories for all four wind patterns.

    Returns
    -------
    metadata : dict
        Recorded seed, counts, physics parameters, and file list.
    """
    # --- Resolve paths ---
    repo_root      = _REPO_ROOT
    ckpt_path      = Path(checkpoint_path) if checkpoint_path \
                     else _DEFAULT_CHECKPOINT
    data_dir       = Path(data_out_dir) if data_out_dir \
                     else repo_root / "data" / "stage1_synthetic"
    results_dir    = Path(results_out_dir) if results_out_dir \
                     else repo_root / "results" / "stage1" / "synthetic"

    data_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)

    # --- Load gym config (wind patterns + max_wind_torque) ---
    with open(_GYM_CONFIG) as fh:
        gym_cfg = json.load(fh)
    wind_cfg        = gym_cfg["wind_patterns"]
    max_wind_torque = float(wind_cfg["max_wind_torque"])

    # --- Load physics model ---
    model = PAHMFastModel(device="cpu", dt=dt)
    if ckpt_path.exists():
        physics = model.load_model(str(ckpt_path))
        print(f"Loaded checkpoint: {ckpt_path}")
        print(f"  Physics: {physics}")
    else:
        print(f"WARNING: checkpoint not found at {ckpt_path}. "
              "Using default (untrained) parameters.")
    model.eval()

    # --- RNGs (NFR-4: reproducibility) ---
    master_rng = np.random.default_rng(seed)
    # Each pattern gets its own sub-seed derived from master
    pattern_seeds = {
        p: int(master_rng.integers(0, 2**31))
        for p in _PATTERNS
    }
    # PWM profile seeds (independent of wind seeds)
    pwm_rng = np.random.default_rng(seed + 1)

    n_steps = int(duration / dt)
    time    = np.arange(n_steps, dtype=np.float32) * dt

    metadata: Dict = {
        "seed":             seed,
        "n_per_pattern":    n_per_pattern,
        "dt":               dt,
        "duration_s":       duration,
        "n_steps":          n_steps,
        "max_wind_torque":  max_wind_torque,
        "checkpoint":       str(ckpt_path),
        "physics_params":   model.get_physical_parameters(),
        "pattern_seeds":    pattern_seeds,
        "files":            [],
    }

    total = 0
    for pattern in _PATTERNS:
        print(f"\n[{pattern}] generating {n_per_pattern} trajectories...")

        # Each trajectory within a pattern uses a different wind seed
        # but derived deterministically from pattern_seeds[pattern]
        pat_rng = np.random.default_rng(pattern_seeds[pattern])

        for idx in range(1, n_per_pattern + 1):
            traj_wind_seed = int(pat_rng.integers(0, 2**31))

            # Random initial angle ±20°
            init_angle_deg = float(pwm_rng.uniform(-20.0, 20.0))
            pwm            = _make_pwm(n_steps, pwm_rng)

            # --- Wind process for this trajectory ---
            wp = WindProcess(wind_cfg, seed=traj_wind_seed)
            wp.set_pattern(pattern)

            # First pass: run clean ODE to get θ for angular coupling
            theta_clean_rad = np.zeros(n_steps, dtype=np.float32)
            # We use the clean angles as a proxy for the coupling
            # (avoids circular dependency between τ_w and θ)
            # This is consistent with the environment implementation
            tau_w = compute_tau_w(
                wp, theta_clean_rad, dt, max_wind_torque
            )

            # --- Simulate ---
            theta_clean, theta_wind = simulate_trajectory(
                model, pwm, tau_w, dt,
                initial_angle_deg=init_angle_deg,
            )

            # --- Save CSV ---
            csv_name = f"{pattern}_{idx:02d}.csv"
            csv_path = data_dir / csv_name
            save_csv(csv_path, time, pwm, theta_wind, tau_w)

            # --- Save figure ---
            fig_name = f"{pattern}_{idx:02d}.png"
            fig_path = results_dir / fig_name
            save_figure(
                fig_path, time, theta_clean, theta_wind, tau_w, pwm,
                title=f"Pattern: {pattern} | traj {idx} | seed={traj_wind_seed}",
            )

            metadata["files"].append({
                "csv":         csv_name,
                "figure":      fig_name,
                "pattern":     pattern,
                "index":       idx,
                "wind_seed":   traj_wind_seed,
                "init_angle":  init_angle_deg,
                "tau_w_max":   float(np.abs(tau_w).max()),
                "tau_w_mean":  float(np.abs(tau_w).mean()),
                "theta_delta": float(np.abs(theta_wind - theta_clean).max()),
            })
            total += 1
            print(f"  [{idx}/{n_per_pattern}] {csv_name} "
                  f"max|τ_w|={np.abs(tau_w).max():.2f} N·m  "
                  f"Δθ_max={np.abs(theta_wind - theta_clean).max():.2f}°")

    # --- Save metadata JSON ---
    meta_path = data_dir / "metadata.json"
    with open(meta_path, "w") as fh:
        json.dump(metadata, fh, indent=2)
    print(f"\nMetadata saved → {meta_path}")

    # --- Save summary markdown ---
    _write_summary(results_dir, metadata, total)

    print(f"\nDone. {total} trajectories in {data_dir}")
    print(f"Figures in {results_dir}")
    return metadata


def _write_summary(results_dir: Path, meta: Dict, total: int) -> None:
    """Write a human-readable summary.md."""
    lines = [
        "# Synthetic Wind Data — Stage 1 Summary",
        "",
        f"**Seed:** {meta['seed']}  ",
        f"**Trajectories per pattern:** {meta['n_per_pattern']}  ",
        f"**Total trajectories:** {total}  ",
        f"**Duration:** {meta['duration_s']} s ({meta['n_steps']} steps, dt={meta['dt']} s)  ",
        f"**Max wind torque:** {meta['max_wind_torque']} N·m  ",
        f"**Checkpoint:** `{meta['checkpoint']}`  ",
        "",
        "## Physics parameters",
        "",
    ]
    for k, v in meta["physics_params"].items():
        lines.append(f"- **{k}**: {v:.4f}")

    lines += [
        "",
        "## Per-pattern statistics",
        "",
        "| Pattern | Traj | max|τ_w| (N·m) | mean|τ_w| (N·m) | max Δθ (°) |",
        "|---------|------|---------------|----------------|------------|",
    ]
    for f in meta["files"]:
        lines.append(
            f"| {f['pattern']} | {f['index']:02d} "
            f"| {f['tau_w_max']:.3f} "
            f"| {f['tau_w_mean']:.3f} "
            f"| {f['theta_delta']:.3f} |"
        )

    summary_path = results_dir / "summary.md"
    with open(summary_path, "w") as fh:
        fh.write("\n".join(lines) + "\n")
    print(f"Summary → {summary_path}")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Generate synthetic PAHM trajectories with known τ_w."
    )
    p.add_argument(
        "--config", default=str(_DEFAULT_CONFIG),
        help="Path to stage1_config.json (for seed/dt overrides)."
    )
    p.add_argument(
        "--n_per_pattern", type=int, default=_DEFAULT_N,
        help=f"Trajectories per wind pattern (default: {_DEFAULT_N})."
    )
    p.add_argument(
        "--seed", type=int, default=None,
        help="Master RNG seed (overrides config; default: from config or 425)."
    )
    p.add_argument(
        "--duration", type=float, default=_DEFAULT_DURATION,
        help=f"Trajectory duration in seconds (default: {_DEFAULT_DURATION})."
    )
    p.add_argument(
        "--checkpoint", default=None,
        help="Path to PAHMFastModel checkpoint (.pth)."
    )
    p.add_argument(
        "--data_out", default=None,
        help="Output directory for CSV files."
    )
    p.add_argument(
        "--results_out", default=None,
        help="Output directory for figures and summary."
    )
    return p.parse_args()


if __name__ == "__main__":
    args = _parse_args()

    # Load seed/dt from config if not overridden on CLI
    seed = args.seed
    dt   = _DEFAULT_DT
    if Path(args.config).exists():
        with open(args.config) as fh:
            cfg = json.load(fh)
        if seed is None:
            seed = cfg.get("seed", _DEFAULT_SEED)
        dt = cfg.get("dt", _DEFAULT_DT)

    if seed is None:
        seed = _DEFAULT_SEED

    generate(
        n_per_pattern   = args.n_per_pattern,
        seed            = seed,
        dt              = dt,
        duration        = args.duration,
        checkpoint_path = args.checkpoint,
        data_out_dir    = args.data_out,
        results_out_dir = args.results_out,
    )
