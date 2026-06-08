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


def _masked_mean(x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Media de ``x`` solo sobre las posiciones válidas (``mask == 1``).

    Permite entrenar con ``batch_size > 1``: las secuencias cortas se
    rellenan con ceros (padding) para igualar longitudes, y esos pasos
    no deben contribuir a la pérdida.  ``mask`` es 1.0 en pasos reales y
    0.0 en padding, broadcastable contra ``x``.
    """
    mask = mask.to(x.dtype)
    denom = mask.sum().clamp(min=1.0)
    return (x * mask).sum() / denom


def mse_loss(
    theta_obs: torch.Tensor,
    theta_hat: torch.Tensor,
    mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Reconstruction loss: MSE between observed and predicted angle.

    Parameters
    ----------
    theta_obs:
        Ground truth angle ``(batch, seq_len, 1)``.
    theta_hat:
        Predicted angle ``(batch, seq_len, 1)``.
    mask:
        Optional validity mask ``(batch, seq_len, 1)`` (1 = paso real,
        0 = padding).  Si es *None* se promedia sobre todo el tensor.

    Returns
    -------
    torch.Tensor
        Scalar MSE (mean over valid steps and angle dimension).
    """
    sq = (theta_obs - theta_hat) ** 2
    if mask is None:
        return torch.mean(sq)
    return _masked_mean(sq, mask)


def parsimony_loss(
    tau_w: torch.Tensor,
    lambda_1: float = 1.0,
    mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Parsimony term: encourages tau_w to stay small.

    Parameters
    ----------
    tau_w:
        Wind torque estimate ``(batch, seq_len, 1)``.
    lambda_1:
        Weight for this term (from config).
    mask:
        Optional validity mask ``(batch, seq_len, 1)``.

    Returns
    -------
    torch.Tensor
        ``lambda_1 * mean(tau_w^2)`` over valid steps.
    """
    sq = tau_w ** 2
    if mask is None:
        return lambda_1 * torch.mean(sq)
    return lambda_1 * _masked_mean(sq, mask)


def smoothness_loss(
    tau_w: torch.Tensor,
    lambda_2: float = 0.01,
    mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Smoothness term: penalises large step-to-step changes in tau_w.

    Computes ``tau_w[t+1] - tau_w[t]`` along the sequence dimension
    and returns ``lambda_2 * mean(diff^2)``.

    Parameters
    ----------
    tau_w:
        Wind torque estimate ``(batch, seq_len, 1)``.
    lambda_2:
        Weight for this term (from config).
    mask:
        Optional validity mask ``(batch, seq_len, 1)``.  Una diferencia
        ``t->t+1`` solo cuenta si ambos extremos son pasos reales.

    Returns
    -------
    torch.Tensor
        Scalar smoothness penalty.
    """
    diff = tau_w[:, 1:, :] - tau_w[:, :-1, :]  # (batch, seq_len-1, 1)
    if mask is None:
        return lambda_2 * torch.mean(diff ** 2)
    mask_diff = mask[:, 1:, :] * mask[:, :-1, :]  # válido si ambos extremos lo son
    return lambda_2 * _masked_mean(diff ** 2, mask_diff)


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
        mask: torch.Tensor | None = None,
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
        mask:
            Optional validity mask ``(batch, seq_len, 1)`` (1 = paso real,
            0 = padding).  Necesaria cuando ``batch_size > 1`` para que el
            relleno no contribuya a la pérdida.  Si es *None* se promedia
            sobre todos los pasos (comportamiento clásico de batch=1).

        Returns
        -------
        (total_loss, components)
            ``components`` is a dict with keys ``l_recon``, ``l_parsimony``,
            ``l_smooth``.
        """
        components: dict[str, torch.Tensor] = {}

        l_recon = mse_loss(theta_obs, theta_hat, mask=mask)
        components["l_recon"] = l_recon.detach()

        if tau_w is not None:
            l_parsimony = parsimony_loss(tau_w, self.lambda_1, mask=mask)
            l_smooth = smoothness_loss(tau_w, self.lambda_2, mask=mask)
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
