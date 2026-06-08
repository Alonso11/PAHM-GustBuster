# Version: 1.0.0
# Co-authored-by: Fabián Alonso Gómez Quesada <Alonso11> and GLM (opencode-go/glm-5.1)

"""Train the wind estimator (Stage 1) with physics parameters frozen.

CON-1: alpha, beta, gamma are frozen. Only the wind estimator and
optional residual network are trained.

Usage:
    uv run python pahm_model/train_wind_estimator.py
    uv run python pahm_model/train_wind_estimator.py --config configs/stage1_config.json
"""

import argparse
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from config import load_config
from pahm_fast import PAHMFastModel


def freeze_and_verify(model):
    """Freeze physics parameters and verify CON-1 compliance."""
    model.freeze_physics()
    assert model.physics_frozen(), "CON-1 violation: physics params not frozen!"

    frozen_params = []
    trainable_params = []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            frozen_params.append(name)
        else:
            trainable_params.append(name)

    print("CON-1 Verification:")
    print(f"  Frozen ({len(frozen_params)}): {frozen_params}")
    print(f"  Trainable ({len(trainable_params)}): {trainable_params}")
    return frozen_params, trainable_params


def main():
    parser = argparse.ArgumentParser(description="Train wind estimator (Stage 1)")
    parser.add_argument("--config", default="configs/stage1_config.json",
                        help="Path to stage1 config JSON")
    args = parser.parse_args()

    cfg = load_config(args.config)

    print("=== Stage 1 Wind Estimator Training ===")
    print(f"Config: {args.config}")
    print(f"Seed: {cfg.seed}")
    print(f"Device: {cfg.model.device}")
    print(f"Freeze physics: {cfg.model.freeze_physics}")
    print(f"Cell type: {cfg.model.cell_type}")
    print(f"Hidden size: {cfg.model.hidden_size}")
    print(f"Window size: {cfg.model.window_size}")
    print(f"LR: {cfg.training.learning_rate}")
    print(f"Epochs: {cfg.training.num_epochs}")
    print(f"Warmup epochs: {cfg.training.warmup_epochs}")
    print(f"Lambda 1: {cfg.loss.lambda_1}, Lambda 2: {cfg.loss.lambda_2}")

    torch.manual_seed(cfg.seed)

    model = PAHMFastModel(device=cfg.model.device, dt=cfg.ode.dt)
    print("\nPhysics params before freeze:")
    print(f"  alpha={model.cell.alpha.item():.4f}, "
          f"beta={model.cell.beta.item():.4f}, "
          f"gamma={model.cell.gamma.item():.4f}")

    if cfg.model.freeze_physics:
        freeze_and_verify(model)
        print("\nPhysics parameters FROZEN (CON-1 enforced).")
    else:
        print("\nWARNING: physics parameters are NOT frozen!")

    print("\nTODO: Implement wind estimator model and training loop.")
    print("This script serves as the entry point for Stage 1 training.")
    print("The wind estimator (GRU/LSTM) will be added in issue #10.")


if __name__ == "__main__":
    main()