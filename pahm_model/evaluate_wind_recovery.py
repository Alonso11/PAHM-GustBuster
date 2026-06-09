"""STARTER — Wind recovery evaluation on synthetic trajectories (#21 / E1-19).

Goal: check whether the trained wind estimator recovers a KNOWN wind torque.
We build a synthetic trajectory by integrating the (frozen) physics with a
known ``tau_w_true``, then feed the same control ``u`` to the full model and
compare its estimated ``tau_w`` (``model._last_tau_w``) against the truth.

This is a runnable scaffold with built-in demo wind patterns so it works
out of the box. The synthetic generation here is a PLACEHOLDER: replace
``make_synthetic_tau`` / ``get_control_input`` with the real loader from #19
(``data/stage1_synthetic/`` + ``gym_wrapper/wind_process.py``) once available.

Runs on CPU so it does not compete with an in-progress training run:
    CUDA_VISIBLE_DEVICES="" uv run python -u pahm_model/evaluate_wind_recovery.py
"""

import os
import sys
import json

import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)

from config import load_config              # noqa: E402
from dataloader import PAHMDataset          # noqa: E402
from pahm_estimator import PAHMEstimatorModel  # noqa: E402

CONFIG = os.path.join(ROOT, "configs", "stage1_config.json")
CKPT = os.path.join(ROOT, "results", "stage1", "checkpoints", "best_model.pt")
OUT_DIR = os.path.join(ROOT, "results", "stage1", "wind_validation")

# Amplitud del viento sintético. AJUSTAR: el modelo viene estimando tau_w muy
# pequeño en datos reales, así que para un test discriminante conviene un
# viento claramente grande respecto a esa escala.
WIND_AMP = 0.05


# ----------------------------------------------------------------------
# Modelo
# ----------------------------------------------------------------------
def load_model(cfg, device="cpu"):
    model = PAHMEstimatorModel(
        dt=cfg.ode.dt,
        hidden_size=cfg.model.hidden_size,
        num_layers=cfg.model.num_layers,
        cell_type=cfg.model.cell_type,
        freeze_physics=cfg.model.freeze_physics,
        device=device,
    )
    ckpt = torch.load(CKPT, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    print(f"Checkpoint: best_model.pt | epoch {ckpt['epoch']} "
          f"| val_loss {ckpt['val_loss']:.6f}")
    return model


# ----------------------------------------------------------------------
# Control input (PLACEHOLDER): toma un PWM real de una trayectoria de test
# para que la dinámica sea realista. Reemplazar por el u sintético del #19.
# ----------------------------------------------------------------------
def get_control_input(cfg, device="cpu"):
    full = PAHMDataset(
        root_dir=cfg.data.data_dir,
        normalize_angles=cfg.data.normalize_angles,
        min_angle=cfg.data.min_angle,
        max_angle=cfg.data.max_angle,
        extension=cfg.data.extension,
    )
    test_files = set(json.load(open(cfg.data.splits_path))["splits"]["test"])
    idx = next(i for i, f in enumerate(full.file_names) if f in test_files)
    pwm, _ = full[idx]
    u = pwm.unsqueeze(0).to(device)            # (1, seq_len, 1)
    return u, full.file_names[idx]


# ----------------------------------------------------------------------
# Patrones de viento sintético (PLACEHOLDER): calma, ráfaga, sostenido,
# turbulento. Reemplazar por los tau_w verdaderos guardados por el #19.
# ----------------------------------------------------------------------
def make_synthetic_tau(pattern, seq_len, amp=WIND_AMP, seed=0):
    rng = np.random.default_rng(seed)
    t = np.arange(seq_len)
    if pattern == "calma":
        tau = np.zeros(seq_len)
    elif pattern == "rafaga":
        # pulso gaussiano centrado en la mitad
        c, w = seq_len // 2, seq_len / 12.0
        tau = amp * np.exp(-0.5 * ((t - c) / w) ** 2)
    elif pattern == "sostenido":
        # escalón sostenido en el tramo central
        tau = np.zeros(seq_len)
        tau[seq_len // 4: 3 * seq_len // 4] = amp
    elif pattern == "turbulento":
        # ruido suavizado (paseo aleatorio acotado)
        noise = rng.standard_normal(seq_len)
        kernel = np.ones(25) / 25.0
        tau = amp * np.convolve(noise, kernel, mode="same")
    else:
        raise ValueError(f"patrón desconocido: {pattern}")
    return torch.tensor(tau, dtype=torch.float32).reshape(1, seq_len, 1)


# ----------------------------------------------------------------------
# Evaluación de un patrón
# ----------------------------------------------------------------------
def evaluate_pattern(model, t, u, tau_true):
    with torch.no_grad():
        # 1) Ground truth: integrar la física con el viento conocido
        theta_synth = model.ode_model(t, u, tau_ext=tau_true)[:, :, :1]
        # 2) Estimación del modelo (rollout autoregresivo)
        theta_pred = model(t, u)[:, :, :1]
        tau_est = model._last_tau_w                      # (1, seq_len-1, 1)

    # Alinear: el forward hace seq_len-1 pasos (índice 0 = estado inicial)
    L = tau_est.shape[1]
    te = tau_est.flatten().numpy()
    tt = tau_true[:, :L, :].flatten().numpy()

    mse_tau = float(np.mean((te - tt) ** 2))
    # correlación temporal (forma); NaN si el verdadero es constante (calma)
    corr = float(np.corrcoef(te, tt)[0, 1]) if np.std(tt) > 1e-9 else float("nan")
    mse_theta = float(torch.mean((theta_pred - theta_synth) ** 2).item())
    return dict(mse_tau=mse_tau, corr=corr, mse_theta=mse_theta,
                tau_est=te, tau_true=tt,
                theta_pred=theta_pred.flatten().numpy(),
                theta_synth=theta_synth.flatten().numpy())


def plot_pattern(pattern, res, dt, out_dir):
    n = len(res["tau_est"])
    time = np.arange(n) * dt
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 6), sharex=True)
    ax1.plot(time, res["tau_true"], label="τ_w verdadero", lw=2)
    ax1.plot(time, res["tau_est"], label="τ_w estimado", lw=1, alpha=0.8)
    ax1.set_ylabel("τ_w"); ax1.legend(); ax1.set_title(
        f"{pattern} — MSE_τ={res['mse_tau']:.2e}  corr={res['corr']:.3f}")
    ax2.plot(time, res["theta_synth"][:n], label="θ con viento (GT)", lw=2)
    ax2.plot(time, res["theta_pred"][:n], label="θ modelo", lw=1, alpha=0.8)
    ax2.set_ylabel("θ (norm)"); ax2.set_xlabel("t [s]"); ax2.legend()
    fig.tight_layout()
    path = os.path.join(out_dir, f"recovery_{pattern}.png")
    fig.savefig(path, dpi=110); plt.close(fig)
    return path


# ----------------------------------------------------------------------
# Plausibilidad en datos reales (sin ground truth): solo graficar tau_w(t)
# ----------------------------------------------------------------------
def plausibility_real(model, t, u, name, dt, out_dir):
    with torch.no_grad():
        _ = model(t, u)
        tau = model._last_tau_w.flatten().numpy()
    time = np.arange(len(tau)) * dt
    fig, ax = plt.subplots(figsize=(10, 3))
    ax.plot(time, tau, lw=1)
    ax.set_title(f"τ_w estimado en dato real: {name} "
                 f"(|τ|max={np.abs(tau).max():.2e}, std={tau.std():.2e})")
    ax.set_xlabel("t [s]"); ax.set_ylabel("τ_w")
    fig.tight_layout()
    path = os.path.join(out_dir, f"real_tau_{os.path.splitext(name)[0]}.png")
    fig.savefig(path, dpi=110); plt.close(fig)
    return path


def main():
    device = "cpu"
    os.makedirs(OUT_DIR, exist_ok=True)
    cfg = load_config(CONFIG)
    model = load_model(cfg, device)

    u, src_name = get_control_input(cfg, device)
    seq_len = u.shape[1]
    t = torch.linspace(0, (seq_len - 1) * cfg.ode.dt, seq_len)
    print(f"Control input: {src_name} (seq_len={seq_len}, amp={WIND_AMP})\n")

    patterns = ["calma", "rafaga", "sostenido", "turbulento"]
    print(f"{'Patrón':<12} {'MSE_τ':>12} {'corr':>8} {'MSE_θ':>12}")
    print("-" * 48)
    for p in patterns:
        tau_true = make_synthetic_tau(p, seq_len, seed=hash(p) % 1000)
        res = evaluate_pattern(model, t, u, tau_true)
        plot_pattern(p, res, cfg.ode.dt, OUT_DIR)
        print(f"{p:<12} {res['mse_tau']:>12.3e} {res['corr']:>8.3f} "
              f"{res['mse_theta']:>12.3e}")

    # Plausibilidad en el dato real usado como input
    plausibility_real(model, t, u, src_name, cfg.ode.dt, OUT_DIR)
    print(f"\nFiguras guardadas en: {OUT_DIR}")


if __name__ == "__main__":
    main()
