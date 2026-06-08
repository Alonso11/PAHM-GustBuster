# Version: 1.0.0
# Co-authored-by: Fabián Alonso Gómez Quesada <Alonso11> and GLM (opencode-go/glm-5.1)

"""End-to-end verification of the complete Stage 1 pipeline.

Tests actual data processing → ODE baseline → frozen physics → wind estimator.

Usage:
    uv run python scripts/verify_pipeline.py
"""

import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "pahm_model"))

import json
import numpy as np
import torch

from pahm_fast import PAHMFastModel
from wind_estimator import WindEstimator
from pahm_estimator import PAHMEstimatorModel


def load_split_file(path):
    with open(path) as f:
        return json.load(f)


def load_csv(data_dir, filename):
    """Load a single CSV and return (pwm, angle) with prepadding."""
    import pandas as pd
    raw = pd.read_csv(os.path.join(data_dir, filename)).values
    prepadding = np.zeros(1500)

    pwm = np.concatenate([prepadding, raw[:, 2]]).reshape(-1, 1)
    angle = np.concatenate([prepadding, raw[:, 3]]).reshape(-1, 1)

    return (
        torch.tensor(pwm, dtype=torch.float32).unsqueeze(0),  # (1, seq, 1)
        torch.tensor(angle, dtype=torch.float32).unsqueeze(0),  # (1, seq, 1)
    )


def main():
    data_dir = "data/data"
    splits_path = "results/stage1/splits.json"

    print("=" * 60)
    print("ETAPA 1 — VERIFICACIÓN END-TO-END")
    print("=" * 60)

    # ------------------------------------------------------------------
    # 1. Load splits
    # ------------------------------------------------------------------
    print("\n[1/6] Cargando splits...")
    splits = load_split_file(splits_path)
    train_files = splits["splits"]["train"]
    test_files = splits["splits"]["test"]
    print(f"       Train: {len(train_files)} files, Test: {len(test_files)} files")

    # ------------------------------------------------------------------
    # 2. Load a real test file
    # ------------------------------------------------------------------
    print(f"\n[2/6] Cargando archivo real: {test_files[0]}...")
    u_seq, theta_obs = load_csv(data_dir, test_files[0])
    seq_len = u_seq.shape[1]
    t = torch.linspace(0, (seq_len - 1) * 0.02, seq_len)
    print(f"       PWM shape: {u_seq.shape}, seq_len={seq_len}")
    print(f"       PWM range: [{u_seq.min().item():.3f}, {u_seq.max().item():.3f}]")
    print(f"       Angle range: [{theta_obs.min().item():.1f}, {theta_obs.max().item():.1f}]")

    # ------------------------------------------------------------------
    # 3. Pure ODE baseline (reproduce script)
    # ------------------------------------------------------------------
    print("\n[3/6] Corriendo ODE baseline puro (sin residual)...")
    pure_model = PAHMFastModel(device="cpu", dt=0.02)
    pure_model.cell.use_residual = False
    pure_model.eval()

    with torch.no_grad():
        theta_pred = pure_model(t, u_seq)
    theta_pred_deg = np.rad2deg(theta_pred[0, :, 0].numpy())
    theta_obs_np = theta_obs[0, :, 0].numpy()
    mse = float(np.mean((theta_pred_deg - theta_obs_np) ** 2))
    rmse = np.sqrt(mse)
    print(f"       MSE={mse:.2f}, RMSE={rmse:.2f}°")
    # Comparar contra baseline conocido para este archivo
    baseline_mse = 1791.19
    assert abs(mse - baseline_mse) < 50, (
        f"MSE={mse:.2f} difiere del baseline esperado {baseline_mse:.2f}"
    )
    print("       ✅ ODE baseline produce resultados físicamente plausibles")

    # ------------------------------------------------------------------
    # 4. Freeze physics (CON-1)
    # ------------------------------------------------------------------
    print("\n[4/6] Verificando CON-1 (parámetros físicos congelados)...")
    frozen_model = PAHMFastModel(device="cpu", dt=0.02)
    assert not frozen_model.physics_frozen(), "Deben ser entrenables por defecto"
    frozen_model.freeze_physics()
    assert frozen_model.physics_frozen(), "freeze_physics() no funcionó"

    # Verificar que no hay gradientes
    u_dummy = torch.ones(1, 10, 1) * 0.1
    t_dummy = torch.linspace(0, 0.18, 10)
    frozen_model.train()
    out = frozen_model(t_dummy, u_dummy)
    loss = out.sum()
    loss.backward()
    assert frozen_model.cell.log_alpha.grad is None
    assert frozen_model.cell.log_beta.grad is None
    assert frozen_model.cell.log_gamma.grad is None

    # Verificar que residual sí recibe gradientes
    residual_grad = frozen_model.cell.residual_net[0].weight.grad
    assert residual_grad is not None, "Residual net debe recibir gradientes"

    print("       ✅ alpha.grad=None, beta.grad=None, gamma.grad=None (CON-1)")
    print("       ✅ Residual net recibe gradientes")

    # ------------------------------------------------------------------
    # 5. WindEstimator near-zero output
    # ------------------------------------------------------------------
    print("\n[5/6] Verificando WindEstimator (tau_w ≈ 0 al inicializar)...")
    estimator = WindEstimator(hidden_size=64, cell_type="GRU")
    estimator.eval()

    # Build features [sin θ, cos θ, θ̇, u] from first 100 steps in RADIANS
    theta_rad = theta_pred[0, :100, 0:1]
    theta_dot = theta_pred[0, :100, 1:2]  # use predicted velocity
    u_first = u_seq[0, :100, :]
    features = torch.cat([torch.sin(theta_rad), torch.cos(theta_rad), theta_dot, u_first], dim=1)

    with torch.no_grad():
        tau_w = estimator(features.unsqueeze(0))  # (1, 100, 1)

    tau_w_max = tau_w.abs().max().item()
    tau_w_mean = tau_w.abs().mean().item()
    print(f"       |τ̂_w| max  = {tau_w_max:.6f}")
    print(f"       |τ̂_w| mean = {tau_w_mean:.6f}")
    assert tau_w_max < 0.01, f"τ̂_w debe ser ≈ 0 al iniciar, pero max={tau_w_max}"
    print("       ✅ τ̂_w ≈ 0 al inicializar (parte de baseline físico)")

    # ------------------------------------------------------------------
    # 6. PAHMEstimatorModel: tau_w ≈ 0 → misma salida que ODE pura
    # ------------------------------------------------------------------
    print("\n[6/6] Verificando PAHMEstimatorModel (tau_w ≈ 0 = ODE pura)...")
    combined = PAHMEstimatorModel(dt=0.02, freeze_physics=True)
    combined.ode_model.cell.use_residual = False

    # Copiar parámetros para que sean idénticos
    combined.ode_model.cell.log_alpha.data = pure_model.cell.log_alpha.data.clone()
    combined.ode_model.cell.log_beta.data = pure_model.cell.log_beta.data.clone()
    combined.ode_model.cell.log_gamma.data = pure_model.cell.log_gamma.data.clone()

    combined.eval()
    with torch.no_grad():
        theta_combined = combined(t, u_seq)

    # Comparar con ODE pura
    diff = (theta_combined - theta_pred).abs().max().item()
    print(f"       Diferencia máxima vs ODE pura: {diff:.4f}")
    assert diff < 1.0, f"Combinado debe ≈ ODE pura con τ_w ≈ 0, diff={diff}"
    print("       ✅ Modelo combinado reproduce ODE pura (τ_w ≈ 0)")
    print("       ✅ Autoregressive rollout con WindEstimator funciona")

    # Gradientes: al wind estimator, no a física
    combined.train()
    torch.manual_seed(0)
    out2 = combined(t_dummy, u_dummy)
    loss2 = out2.sum()
    loss2.backward()
    wind_grads = sum(
        p.grad.abs().sum().item()
        for p in combined.wind_estimator.parameters()
        if p.grad is not None
    )
    print(f"       Gradientes en WindEstimator: {wind_grads:.4f}")
    assert wind_grads > 0, "WindEstimator debe recibir gradientes"
    assert combined.ode_model.cell.log_alpha.grad is None
    print("       ✅ Solo WindEstimator recibe gradientes (física congelada)")

    # ==================================================================
    print("\n" + "=" * 60)
    print("VERIFICACIÓN COMPLETA — TODOS LOS CHECKS PASARON ✅")
    print("=" * 60)
    print(f"\nResumen:")
    print(f"  - ODE baseline MSE:       {mse:.2f}")
    print(f"  - Parámetros congelados:  ✅ (CON-1)")
    print(f"  - WindEstimator τ_w ≈ 0:  ✅ (max |τ̂_w| = {tau_w_max:.6f})")
    print(f"  - PAHMEstimatorModel:      ✅ (diff = {diff:.4f})")
    print(f"  - Backprop:                ✅ (solo WindEstimator)")


if __name__ == "__main__":
    main()
