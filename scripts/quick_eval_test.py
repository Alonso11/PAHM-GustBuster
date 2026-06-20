"""Evaluación rápida (sanity check) del estimador de viento en el set de TEST.

NO es el entregable final de #22 (E1-18); es una prueba preliminar con el
checkpoint actual (best_model.pt) para ver si el modelo ya tiene sentido:
compara MSE de ODE pura vs ODE + estimador de viento en las 7 trayectorias de
test (intactas durante el entrenamiento).  Corre en CPU para no competir con el
entrenamiento en curso.
"""

import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "pahm_model"))

from config import load_config            # noqa: E402
from dataloader import PAHMDataset  # noqa: E402
from pahm_estimator import PAHMEstimatorModel   # noqa: E402

CONFIG = os.path.join(ROOT, "configs", "stage1_config.json")
CKPT = os.path.join(ROOT, "results", "stage1", "checkpoints", "best_model.pt")


def mse(pred, true):
    return torch.mean((pred - true) ** 2).item()


def main():
    device = "cpu"
    cfg = load_config(CONFIG)

    # --- Datos: dataset completo, filtrado a las trayectorias de test ---
    full = PAHMDataset(
        root_dir=cfg.data.data_dir,
        normalize_angles=cfg.data.normalize_angles,
        min_angle=cfg.data.min_angle,
        max_angle=cfg.data.max_angle,
        extension=cfg.data.extension,
    )
    import json
    splits = json.load(open(cfg.data.splits_path))["splits"]
    test_files = splits["test"]
    test_idx = [i for i, f in enumerate(full.file_names) if f in set(test_files)]

    # --- Modelo + checkpoint ---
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
    print(f"Checkpoint: best_model.pt  | epoch {ckpt['epoch']}  "
          f"| val_loss {ckpt['val_loss']:.6f}\n")

    slope = full.angle_norm_slope  # normalizado = slope*deg ; deg = norm/slope
    deg = lambda mse_norm: (mse_norm ** 0.5) / slope  # RMSE en grados

    print(f"{'Trayectoria':<14} {'MSE ODE pura':>14} {'MSE +viento':>14} "
          f"{'mejora %':>9} {'RMSE° ODE':>10} {'RMSE° vto':>10}")
    print("-" * 76)

    ode_mses, wind_mses = [], []
    with torch.no_grad():
        for i in test_idx:
            pwm, angle = full[i]
            u = pwm.unsqueeze(0).to(device)         # (1, seq, 1)
            theta_true = angle.unsqueeze(0).to(device)  # (1, seq, 1)
            seq_len = u.shape[1]
            t = torch.linspace(0, (seq_len - 1) * cfg.ode.dt, seq_len)

            pred_wind = model(t, u)[:, 1:, :1]
            pred_ode = model.ode_model(t, u)[:, 1:, :1]
            tgt = theta_true[:, 1:, :1]

            m_ode = mse(pred_ode, tgt)
            m_wind = mse(pred_wind, tgt)
            ode_mses.append(m_ode)
            wind_mses.append(m_wind)
            impr = 100 * (m_ode - m_wind) / m_ode
            print(f"{full.file_names[i]:<14} {m_ode:>14.6f} {m_wind:>14.6f} "
                  f"{impr:>8.1f}% {deg(m_ode):>9.2f}° {deg(m_wind):>9.2f}°")

    print("-" * 76)
    a_ode, a_wind = np.mean(ode_mses), np.mean(wind_mses)
    print(f"{'PROMEDIO':<14} {a_ode:>14.6f} {a_wind:>14.6f} "
          f"{100*(a_ode-a_wind)/a_ode:>8.1f}% {deg(a_ode):>9.2f}° "
          f"{deg(a_wind):>9.2f}°")


if __name__ == "__main__":
    main()
