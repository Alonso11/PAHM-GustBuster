# Version: 1.0.0
# Co-authored-by: Fabián Alonso Gómez Quesada <Alonso11> and GLM (opencode-go/glm-5.1)

"""Regularized loss for Stage 1 (Issue #15 / E1-12).

Three-component loss:
    L = L_recon + lambda_1 * L_parsimony + lambda_2 * L_smoothness

    L_recon      = MSE(theta_obs, theta_hat)
    L_parsimony  = ||tau_w||^2         (keeps wind estimates small)
    L_smoothness = ||Delta tau_w||^2   (discourages high-frequency jitter)

All components are returned separately for logging and debugging.
"""

from __future__ import annotations

import torch
import torch.nn as nn


def mse_loss(
    theta_obs: torch.Tensor,
    theta_hat: torch.Tensor,
) -> torch.Tensor:
    """Reconstruction loss: MSE between observed and predicted angle.

    Parameters
    ----------
    theta_obs:
        Ground truth angle ``(batch, seq_len, 1)``.
    theta_hat:
        Predicted angle ``(batch, seq_len, 1)``.

    Returns
    -------
    torch.Tensor
        Scalar MSE (mean over batch, sequence, and angle dimension).
    """
    return torch.mean((theta_obs - theta_hat) ** 2)


def parsimony_loss(tau_w: torch.Tensor, lambda_1: float = 1.0) -> torch.Tensor:
    """Parsimony term: encourages tau_w to stay small.

    Parameters
    ----------
    tau_w:
        Wind torque estimate ``(batch, seq_len, 1)``.
    lambda_1:
        Weight for this term (from config).

    Returns
    -------
    torch.Tensor
        ``lambda_1 * mean(tau_w^2)``.
    """
    return lambda_1 * torch.mean(tau_w ** 2)


def smoothness_loss(tau_w: torch.Tensor, lambda_2: float = 0.01) -> torch.Tensor:
    """Smoothness term: penalises large step-to-step changes in tau_w.

    Computes ``tau_w[t+1] - tau_w[t]`` along the sequence dimension
    and returns ``lambda_2 * mean(diff^2)``.

    Parameters
    ----------
    tau_w:
        Wind torque estimate ``(batch, seq_len, 1)``.
    lambda_2:
        Weight for this term (from config).

    Returns
    -------
    torch.Tensor
        Scalar smoothness penalty.
    """
    diff = tau_w[:, 1:, :] - tau_w[:, :-1, :]  # (batch, seq_len-1, 1)
    return lambda_2 * torch.mean(diff ** 2)


class WindLoss(nn.Module):
    """Combined Stage 1 loss: reconstruction + parsimony + smoothness.

    Parameters
    ----------
    lambda_1:
        Parsimony weight (default from ``stage1_config.json``).
    lambda_2:
        Smoothness weight (default from ``stage1_config.json``).

    Example
    -------
    >>> loss_fn = WindLoss(lambda_1=1.0, lambda_2=0.01)
    >>> L_total, components = loss_fn(
    ...     theta_obs=theta,
    ...     theta_hat=theta_pred,
    ...     tau_w=tau_hat,
    ... )
    >>> L_total.backward()
    >>> print(components["l_recon"], components["l_parsimony"], components["l_smooth"])
    """

    def __init__(self, lambda_1: float = 1.0, lambda_2: float = 0.01) -> None:
        super().__init__()
        self.lambda_1 = lambda_1
        self.lambda_2 = lambda_2

    def forward(
        self,
        theta_obs: torch.Tensor,
        theta_hat: torch.Tensor,
        tau_w: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """Compute total loss and component dictionary.

        Parameters
        ----------
        theta_obs:
            Ground truth ``(batch, seq_len, 1)``.
        theta_hat:
            Predicted ``(batch, seq_len, 1)``.
        tau_w:
            Wind torque ``(batch, seq_len, 1)``.
            If *None*, parsimony and smoothness contributions are zero.

        Returns
        -------
        (total_loss, components)
            ``components`` is a dict with keys ``l_recon``, ``l_parsimony``,
            ``l_smooth``.
        """
        components: dict[str, torch.Tensor] = {}

        l_recon = mse_loss(theta_obs, theta_hat)
        components["l_recon"] = l_recon.detach()

        if tau_w is not None:
            l_parsimony = parsimony_loss(tau_w, self.lambda_1)
            l_smooth = smoothness_loss(tau_w, self.lambda_2)
            components["l_parsimony"] = l_parsimony.detach()
            components["l_smooth"] = l_smooth.detach()
        else:
            l_parsimony = torch.tensor(0.0, device=theta_obs.device)
            l_smooth = torch.tensor(0.0, device=theta_obs.device)
            components["l_parsimony"] = l_parsimony
            components["l_smooth"] = l_smooth

        total = l_recon + l_parsimony + l_smooth
        components["l_total"] = total.detach()

        return total, components

    def extra_repr(self) -> str:
        return f"lambda_1={self.lambda_1}, lambda_2={self.lambda_2}"
