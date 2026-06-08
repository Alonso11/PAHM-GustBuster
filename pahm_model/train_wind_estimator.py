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
import json
import os
import sys
import time

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from config import load_config
from dataloader import PAHMDataset, collate_fn
from pahm_estimator import PAHMEstimatorModel
from wind_loss import WindLoss


class FilteredDataset(Dataset):
    """Wraps PAHMDataset and filters by allowed filenames."""

    def __init__(self, full_dataset: PAHMDataset, allowed_files: set[str]):
        self.full_dataset = full_dataset
        self.indices = [
            i for i, fname in enumerate(full_dataset.file_names)
            if fname in allowed_files
        ]
        self.file_names = [full_dataset.file_names[i] for i in self.indices]

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, idx):
        return self.full_dataset[self.indices[idx]]


def load_splits(splits_path: str) -> tuple[list[str], list[str], list[str]]:
    """Load predefined train/val/test splits from JSON."""
    with open(splits_path) as f:
        data = json.load(f)
    return data["splits"]["train"], data["splits"]["val"], data["splits"]["test"]


def build_dataloaders(cfg, device: str):
    """Create train/val DataLoaders using predefined splits."""
    full_dataset = PAHMDataset(
        root_dir=cfg.data.data_dir,
        normalize_angles=cfg.data.normalize_angles,
        min_angle=cfg.data.min_angle,
        max_angle=cfg.data.max_angle,
        extension=cfg.data.extension,
    )

    train_files, val_files, _ = load_splits(cfg.data.splits_path)

    train_dataset = FilteredDataset(full_dataset, set(train_files))
    val_dataset = FilteredDataset(full_dataset, set(val_files))

    train_loader = DataLoader(
        train_dataset,
        batch_size=cfg.data.batch_size,
        shuffle=True,
        collate_fn=collate_fn,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=1,
        shuffle=False,
        collate_fn=collate_fn,
    )

    print(f"  Train files: {len(train_dataset)}")
    print(f"  Val files:   {len(val_dataset)}")
    return train_loader, val_loader


def main():
    parser = argparse.ArgumentParser(description="Train wind estimator (Stage 1)")
    parser.add_argument("--config", default="configs/stage1_config.json",
                        help="Path to stage1 config JSON")
    args = parser.parse_args()

    cfg = load_config(args.config)
    device = cfg.model.device

    torch.manual_seed(cfg.seed)

    print("=== Stage 1 Wind Estimator Training ===")
    print(f"Config:        {args.config}")
    print(f"Seed:          {cfg.seed}")
    print(f"Device:        {device}")
    print(f"Freeze:        {cfg.model.freeze_physics}")
    print(f"Cell:          {cfg.model.cell_type}")
    print(f"Hidden:        {cfg.model.hidden_size}")
    print(f"Window:        {cfg.model.window_size}")
    print(f"LR:            {cfg.training.learning_rate}")
    print(f"Weight decay:  {cfg.training.weight_decay}")
    print(f"Epochs:        {cfg.training.num_epochs}")
    print(f"Warmup:        {cfg.training.warmup_epochs}")
    print(f"Lambda 1/2:    {cfg.loss.lambda_1} / {cfg.loss.lambda_2}")
    print()

    # --- Data ---
    print("Loading data...")
    train_loader, val_loader = build_dataloaders(cfg, device)
    print()

    # --- Model ---
    print("Building model...")
    model = PAHMEstimatorModel(
        dt=cfg.ode.dt,
        hidden_size=cfg.model.hidden_size,
        num_layers=cfg.model.num_layers,
        cell_type=cfg.model.cell_type,
        freeze_physics=cfg.model.freeze_physics,
        device=device,
    )
    model.train()

    param_devices = {p.device for p in model.parameters()}
    print(f"  Params device: {param_devices}")
    assert len(param_devices) == 1, f"Params on multiple devices: {param_devices}"

    # --- Optimizer (only wind_estimator and residual_net) ---
    trainable_params = [
        p for p in model.parameters() if p.requires_grad
    ]
    print(f"  Trainable params: {len(trainable_params)}")
    optimizer = torch.optim.Adam(
        trainable_params,
        lr=cfg.training.learning_rate,
        weight_decay=cfg.training.weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lr_lambda=lambda epoch: min(1.0, (epoch + 1) / cfg.training.warmup_epochs),
    )

    # --- Loss ---
    loss_fn = WindLoss(
        lambda_1=cfg.loss.lambda_1,
        lambda_2=cfg.loss.lambda_2,
    )

    # --- Training loop ---
    best_val_loss = float("inf")
    epochs_no_improve = 0
    patience = cfg.training.patience

    print(f"\n{'Epoch':>6}  {'Train Loss':>12}  {'Val Loss':>12}  "
          f"{'L_recon':>10}  {'L_pars':>10}  {'L_smth':>10}  "
          f"{'LR':>10}  {'Time':>8}")
    print("-" * 88)

    for epoch in range(cfg.training.num_epochs):
        epoch_start = time.time()

        # --- Train ---
        model.train()
        train_losses = []

        for batch in train_loader:
            pwm_padded, lengths, angle_padded = batch
            seq_len = pwm_padded.shape[1]

            u = pwm_padded.to(device)
            theta_true = angle_padded.to(device)
            t = torch.linspace(0, (seq_len - 1) * cfg.ode.dt, seq_len, device=device)

            optimizer.zero_grad()

            theta_pred = model(t, u)  # (batch, seq_len, 2)

            # Pérdida regularizada: pasamos tau_w real para que los términos
            # de parsimonia λ₁·||τ̂_w||² y suavizado λ₂·||Δτ̂_w||² se
            # calculen.  Si tau_w=None, la regularización se desactiva
            # y solo se optimiza MSE (reconstrucción), que no fuerza al
            # estimador a ser pequeño ni suave.
            loss_total, components = loss_fn(
                theta_obs=theta_true[:, 1:, :],
                theta_hat=theta_pred[:, 1:, :1],
                tau_w=model._last_tau_w,
            )

            loss_total.backward()
            optimizer.step()

            train_losses.append(loss_total.item())

        # --- Validation ---
        model.eval()
        val_losses = []
        val_components = {"l_recon": [], "l_parsimony": [], "l_smooth": []}

        with torch.no_grad():
            for batch in val_loader:
                pwm_padded, lengths, angle_padded = batch
                seq_len = pwm_padded.shape[1]

                u = pwm_padded.to(device)
                theta_true = angle_padded.to(device)
                t = torch.linspace(0, (seq_len - 1) * cfg.ode.dt, seq_len, device=device)

                theta_pred = model(t, u)

                # Misma pérdida regularizada que en training
                loss_total, components = loss_fn(
                    theta_obs=theta_true[:, 1:, :],
                    theta_hat=theta_pred[:, 1:, :1],
                    tau_w=model._last_tau_w,
                )

                val_losses.append(loss_total.item())
                for key in val_components:
                    val_components[key].append(components[key].item())

        # --- Metrics ---
        avg_train_loss = np.mean(train_losses)
        avg_val_loss = np.mean(val_losses)
        avg_l_recon = np.mean(val_components["l_recon"])
        avg_l_pars = np.mean(val_components["l_parsimony"])
        avg_l_smth = np.mean(val_components["l_smooth"])
        current_lr = scheduler.get_last_lr()[0]
        elapsed = time.time() - epoch_start

        print(f"{epoch:>6}  {avg_train_loss:>12.6f}  {avg_val_loss:>12.6f}  "
              f"{avg_l_recon:>10.6f}  {avg_l_pars:>10.6f}  {avg_l_smth:>10.6f}  "
              f"{current_lr:>10.2e}  {elapsed:>7.1f}s")

        # --- LR scheduler ---
        scheduler.step()

        # --- Early stopping + checkpoint ---
        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            epochs_no_improve = 0
            checkpoint_path = os.path.join(cfg.checkpoint_dir, "best_model.pt")
            os.makedirs(cfg.checkpoint_dir, exist_ok=True)
            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "best_val_loss": best_val_loss,
                    "config": {
                        "seed": cfg.seed,
                        "cell_type": cfg.model.cell_type,
                        "hidden_size": cfg.model.hidden_size,
                        "num_layers": cfg.model.num_layers,
                        "device": device,
                        "dt": cfg.ode.dt,
                    },
                },
                checkpoint_path,
            )
        else:
            epochs_no_improve += 1

        if epochs_no_improve >= patience:
            print(f"\nEarly stopping after {epoch + 1} epochs (no improvement for {patience})")
            break

    # --- Final summary ---
    print("\n=== Training complete ===")
    print(f"Best val loss: {best_val_loss:.6f}")
    print(f"Checkpoint:    {os.path.join(cfg.checkpoint_dir, 'best_model.pt')}")
    print(f"Device used:   {device}")


if __name__ == "__main__":
    main()
