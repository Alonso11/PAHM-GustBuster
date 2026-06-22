#!/usr/bin/env python3
# Copyright (C) 2024-2026 Team GLMPV
# EL5857 Aprendizaje Automático — Proyecto 2 · Etapa 2
"""
=============================================================================
Autores: David Leiton 
         (Bajo la dirección del Prof. Pablo Alvarado Moya)
Curso: EL 5857 Aprendizaje Automático — I Semestre 2026

Auditoría de IA: Generado con asistencia de Claude (Anthropic) revisión manual de los autores.
=============================================================================
Pure VAE model for wind-perturbation representation  (FR-9, E2-05).

Architecture
------------
Encoder : Linear(input_dim→h1) → ReLU → Linear(h1→h2) → ReLU
          → Linear(h2→latent_dim*2)  [outputs μ and log σ²]
Decoder : Linear(latent_dim→h2) → ReLU → Linear(h2→h1) → ReLU
          → Linear(h1→input_dim)

Training objective
------------------
ELBO = E[log p(x|z)] - β · KL[q(z|x) ∥ p(z)]

where the reconstruction term uses MSE (features are continuous z-scored
values) and the KL term has the closed form:

    KL = -0.5 · mean(1 + log_var - mu² - exp(log_var))

Public interface consumed by downstream tasks
---------------------------------------------
* E2-06 (validation)   — encode_mean(X) → latent μ vectors for ARI/NMI.
* E2-07 (sampler)      — sample(n, device) → feature vectors for RL training.
* train_vae.py         — forward, compute_loss, save, load.

All methods are deterministic or explicitly seeded (NFR-4).
"""

from __future__ import annotations
 
from pathlib import Path
from typing import Optional
 
import torch
from torch import nn
from torch.nn import functional as F
 
 
# =============================================================================
# S  — Encoder: maps feature vectors to Gaussian posterior parameters
# =============================================================================
 
 
class Encoder(nn.Module):
    """Maps an input vector x to (mu, log_var) of q(z|x).
 
    Parameters
    ----------
    input_dim  : dimensionality of the input feature vector.
    hidden_dims: sizes of the two hidden layers.
    latent_dim : dimensionality of the latent space z.
    """
 
    def __init__(
        self,
        input_dim:   int,
        hidden_dims: tuple[int, int],
        latent_dim:  int,
    ) -> None:
        super().__init__()
        h1, h2 = hidden_dims
        self.net = nn.Sequential(
            nn.Linear(input_dim, h1),
            nn.ReLU(),
            nn.Linear(h1, h2),
            nn.ReLU(),
        )
        self.fc_mu      = nn.Linear(h2, latent_dim)
        self.fc_log_var = nn.Linear(h2, latent_dim)
 
    def __repr__(self) -> str:
        return f"Encoder(in={self.net[0].in_features}, latent={self.fc_mu.out_features})"
 
    def forward(self, x_in: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return (mu, log_var) for the posterior q(z|x).
 
        Parameters
        ----------
        x_in : (batch, input_dim) float tensor.
 
        Returns
        -------
        mu      : (batch, latent_dim) — posterior mean.
        log_var : (batch, latent_dim) — log of posterior variance.
        """
        h_out   = self.net(x_in)
        mu      = self.fc_mu(h_out)
        log_var = self.fc_log_var(h_out)
        return mu, log_var
 
 
# =============================================================================
# S  — Decoder: maps latent vectors back to feature space
# =============================================================================
 
 
class Decoder(nn.Module):
    """Maps a latent vector z to a reconstructed feature vector x̂.
 
    Parameters
    ----------
    latent_dim  : dimensionality of the latent space.
    hidden_dims : sizes of the two hidden layers (reversed from encoder).
    output_dim  : dimensionality of the output (= input_dim of encoder).
    """
 
    def __init__(
        self,
        latent_dim:  int,
        hidden_dims: tuple[int, int],
        output_dim:  int,
    ) -> None:
        super().__init__()
        h1, h2 = hidden_dims
        self.net = nn.Sequential(
            nn.Linear(latent_dim, h2),
            nn.ReLU(),
            nn.Linear(h2, h1),
            nn.ReLU(),
            nn.Linear(h1, output_dim),
        )
 
    def __repr__(self) -> str:
        return f"Decoder(latent={self.net[0].in_features}, out={self.net[-1].out_features})"
 
    def forward(self, z_in: torch.Tensor) -> torch.Tensor:
        """Return the reconstructed feature vector x̂.
 
        Parameters
        ----------
        z_in : (batch, latent_dim) float tensor.
 
        Returns
        -------
        x_hat : (batch, output_dim) float tensor.
        """
        return self.net(z_in)
 
 
# =============================================================================
# S  — WindVAE: combines encoder + decoder with reparameterization trick
# =============================================================================
 
 
class WindVAE(nn.Module):  # pylint: disable=too-many-instance-attributes
    """Variational Autoencoder for wind-torque feature vectors.
 
    Parameters
    ----------
    input_dim   : number of features (17 for the 12-stat + 5-FFT matrix).
    hidden_dims : (h1, h2) sizes of the hidden layers.
    latent_dim  : dimensionality of the latent space z.
    beta        : weight of the KL term in the ELBO.  beta=1 is standard VAE;
                  beta>1 encourages more disentangled latent factors (β-VAE).
    """
 
    def __init__(
        self,
        input_dim:   int   = 17,
        hidden_dims: tuple = (64, 32),
        latent_dim:  int   = 4,
        beta:        float = 1.0,
    ) -> None:
        super().__init__()
        self.input_dim  = input_dim
        self.latent_dim = latent_dim
        self.beta       = beta
 
        self.hidden_dims = tuple(hidden_dims)  # stored for save/load
        self.encoder = Encoder(input_dim, hidden_dims, latent_dim)
        self.decoder = Decoder(latent_dim, tuple(reversed(hidden_dims)), input_dim)
 
    # ── Core VAE operations ───────────────────────────────────────────────────
 
    def encode(self, x_in: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Map x to posterior parameters (mu, log_var).
 
        Parameters
        ----------
        x_in : (batch, input_dim)
 
        Returns
        -------
        (mu, log_var) each of shape (batch, latent_dim).
        """
        return self.encoder(x_in)
 
    def reparameterize(
        self,
        mu:      torch.Tensor,
        log_var: torch.Tensor,
    ) -> torch.Tensor:
        """Sample z = mu + eps * sigma using the reparameterization trick.
 
        During training: z is stochastic (eps ~ N(0,I)).
        During eval:     z = mu (deterministic, no gradient noise).
        """
        if self.training:
            std = torch.exp(0.5 * log_var)
            eps = torch.randn_like(std)
            return mu + eps * std
        return mu
 
    def decode(self, z_in: torch.Tensor) -> torch.Tensor:
        """Map a latent vector z to a reconstructed feature vector x̂.
 
        Parameters
        ----------
        z_in : (batch, latent_dim)
 
        Returns
        -------
        x_hat : (batch, input_dim)
        """
        return self.decoder(z_in)
 
    def forward(
        self,
        x_in: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Full forward pass: encode → reparameterize → decode.
 
        Parameters
        ----------
        x_in : (batch, input_dim)
 
        Returns
        -------
        (x_hat, mu, log_var)
            x_hat   : (batch, input_dim)   — reconstructed features.
            mu      : (batch, latent_dim)  — posterior mean.
            log_var : (batch, latent_dim)  — posterior log variance.
        """
        mu, log_var = self.encode(x_in)
        z_sample    = self.reparameterize(mu, log_var)
        x_hat       = self.decode(z_sample)
        return x_hat, mu, log_var
 
    # ── Downstream interface ──────────────────────────────────────────────────
 
    def encode_mean(self, x_in: torch.Tensor) -> torch.Tensor:
        """Return the posterior mean mu(x) without sampling.
 
        Used by E2-06 to obtain deterministic latent representations
        for ARI/NMI computation on labeled synthetic data.
 
        Parameters
        ----------
        x_in : (N, input_dim)
 
        Returns
        -------
        mu : (N, latent_dim) — latent embedding for each sample.
        """
        self.eval()
        with torch.no_grad():
            mu, _ = self.encode(x_in)
        return mu
 
    def reconstruct(self, x_in: torch.Tensor) -> torch.Tensor:
        """Deterministic reconstruction: encode to mu then decode.
 
        Parameters
        ----------
        x_in : (N, input_dim)
 
        Returns
        -------
        x_hat : (N, input_dim)
        """
        self.eval()
        with torch.no_grad():
            mu, _ = self.encode(x_in)
            return self.decode(mu)
 
    def sample(
        self,
        n_samples:    int,
        device:       torch.device,
        random_state: Optional[int] = None,
    ) -> torch.Tensor:
        """Draw samples from the prior p(z) = N(0,I) and decode them.
 
        Used by E2-07 to generate realistic wind feature vectors for
        RL training (FR-11).
 
        Parameters
        ----------
        n_samples    : number of samples to generate.
        device       : torch device for tensor allocation.
        random_state : optional seed for reproducibility.
 
        Returns
        -------
        x_samples : (n_samples, input_dim) float tensor.
        """
        if random_state is not None:
            torch.manual_seed(random_state)
        self.eval()
        with torch.no_grad():
            z_noise = torch.randn(n_samples, self.latent_dim, device=device)
            return self.decode(z_noise)
 
    # ── Loss computation ──────────────────────────────────────────────────────
 
    def compute_loss(
        self,
        x_in:    torch.Tensor,
        x_hat:   torch.Tensor,
        mu:      torch.Tensor,
        log_var: torch.Tensor,
    ) -> tuple[torch.Tensor, dict]:
        """Compute the ELBO loss and its components.
 
        ELBO = -MSE(x, x̂) - beta * KL[q(z|x) ∥ N(0,I)]
 
        We minimise -ELBO = MSE + beta * KL.
 
        Parameters
        ----------
        x_in    : (batch, input_dim)   — original features.
        x_hat   : (batch, input_dim)   — reconstructed features.
        mu      : (batch, latent_dim)  — posterior mean.
        log_var : (batch, latent_dim)  — posterior log variance.
 
        Returns
        -------
        (total_loss, metrics_dict)
            total_loss : scalar tensor — MSE + beta * KL.
            metrics    : {recon_loss, kl_loss, elbo} as Python floats.
        """
        recon_loss = F.mse_loss(x_hat, x_in, reduction="mean")
        kl_loss    = -0.5 * torch.mean(1.0 + log_var - mu.pow(2) - log_var.exp())
        total_loss = recon_loss + self.beta * kl_loss
        metrics    = {
            "recon_loss": float(recon_loss.item()),
            "kl_loss":    float(kl_loss.item()),
            "elbo":       float(-(recon_loss + kl_loss).item()),
        }
        return total_loss, metrics
 
    # ── Persistence ───────────────────────────────────────────────────────────
 
    def save(self, path: Path) -> Path:
        """Save model weights and config to a .pt file.
 
        Parameters
        ----------
        path : destination file (e.g. results/stage2/vae/vae_d4.pt).
 
        Returns
        -------
        Path — the saved file.
        """
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({
            "state_dict": self.state_dict(),
            "config": {
                "input_dim":   self.input_dim,
                "latent_dim":  self.latent_dim,
                "hidden_dims": self.hidden_dims,
                "beta":        self.beta,
            },
        }, path)
        return path
 
    @classmethod
    def load(cls, path: Path, device: Optional[torch.device] = None) -> "WindVAE":
        """Load a model previously saved with ``save``.
 
        Parameters
        ----------
        path   : path to the .pt file.
        device : optional target device (default: cpu).
 
        Returns
        -------
        WindVAE — ready for encode/decode/sample.
        """
        dev  = device or torch.device("cpu")
        ckpt = torch.load(str(path), map_location=dev, weights_only=False)
        cfg  = ckpt["config"]
        sd   = ckpt["state_dict"]
        # Infer hidden_dims from state_dict weights (handles legacy checkpoints
        # where hidden_dims was saved in reversed order).
        h1 = int(sd["encoder.net.0.weight"].shape[0])  # first encoder layer
        h2 = int(sd["encoder.net.2.weight"].shape[0])  # second encoder layer
        model = cls(
            input_dim   = cfg["input_dim"],
            hidden_dims = (h1, h2),
            latent_dim  = cfg["latent_dim"],
            beta        = cfg.get("beta", 1.0),
        )
        model.load_state_dict(ckpt["state_dict"])
        model.to(dev)
        model.eval()
        return model
 
    def __repr__(self) -> str:
        return (
            f"WindVAE(input={self.input_dim}, "
            f"latent={self.latent_dim}, "
            f"beta={self.beta})"
        )
 