# Version: 1.0.0
# Co-authored-by: Fabián Alonso Gómez Quesada <Alonso11> and GLM (opencode-go/glm-5.1)

"""Combined PAHM model: WindEstimator → PAHMFastModel (ODE + tau_w).

Integrates the wind estimator output as an additive torque term in the
physics-based ODE.  During Stage 1 the physics parameters are frozen;
only the WindEstimator (and optionally the residual net) are trained.

Forward flow
------------
1.  For each time step *t*, build feature vector
    ``x_t = [sin θ_t, cos θ_t, θ̇_t, u_t]`` from the current state.
2.  Feed the full feature window to ``WindEstimator`` → ``τ̂_w``.
3.  Feed ``u`` **and** ``τ̂_w`` to the frozen ``PAHMFastModel`` → predicted state.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from wind_estimator import WindEstimator
from pahm_fast import PAHMFastModel


class PAHMEstimatorModel(nn.Module):
    """Wind-augmented PAHM: ODE + learned perturbation estimator.

    Parameters
    ----------
    dt:
        Integration time-step (must match the data sampling period).
    hidden_size:
        Number of units in the GRU / LSTM hidden state.
    num_layers:
        Number of stacked recurrent layers.
    cell_type:
        ``"GRU"`` or ``"LSTM"`` (case-insensitive).
    freeze_physics:
        If *True* (default for Stage 1) the physical parameters
        ``α, β, γ`` are frozen.
    """

    def __init__(
        self,
        dt: float = 0.02,
        hidden_size: int = 64,
        num_layers: int = 1,
        cell_type: str = "GRU",
        freeze_physics: bool = True,
        use_residual: bool = True,
        device: str = "cpu",
    ) -> None:
        super().__init__()

        # --- Wind estimator (trainable) ---
        self.wind_estimator = WindEstimator(
            input_size=4,
            hidden_size=hidden_size,
            num_layers=num_layers,
            cell_type=cell_type,
        )

        # --- Physics ODE cell (frozen in Stage 1) ---
        self.ode_model = PAHMFastModel(device=device, dt=dt)

        if freeze_physics:
            self.ode_model.freeze_physics()

        # En Etapa 1 el viento (tau_w) debe ser la ÚNICA corrección aprendida
        # sobre la física congelada, así que el residual_net genérico debe poder
        # apagarse desde la config.  Si no, el residual absorbe la dinámica no
        # modelada y el estimador de viento queda sin nada que aprender.
        self.ode_model.use_residual = use_residual
        if not use_residual:
            for p in self.ode_model.cell.residual_net.parameters():
                p.requires_grad_(False)

        self.to(device)

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _build_features(state: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
        """Build [sin θ, cos θ, θ̇, u] from state and control.

        Parameters
        ----------
        state:
            ``(batch, 2)`` — ``[θ, θ̇]``.
        u:
            ``(batch, 1)`` — PWM control.

        Returns
        -------
        torch.Tensor
            ``(batch, 4)`` — feature vector.
        """
        theta = state[:, 0:1]
        theta_dot = state[:, 1:2]
        return torch.cat([torch.sin(theta), torch.cos(theta), theta_dot, u], dim=1)

    # ------------------------------------------------------------------
    # Forward
    # ------------------------------------------------------------------

    def forward(
        self,
        t: torch.Tensor,
        u_sequences: torch.Tensor,
        initial_state: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Autoregressive rollout with wind estimation.

        At every step the current state is used to build features for the
        wind estimator; the resulting ``τ̂_w`` is fed to the ODE integrator.

        Parameters
        ----------
        t:
            Time tensor ``(seq_len,)`` — used only for shape; the solver
            uses the implicit ``dt`` from ``PAHMFastModel``.
        u_sequences:
            Control input ``(batch, seq_len, 1)``.
        initial_state:
            Optional initial state ``(batch, 2)``.  Defaults to zero.

        Returns
        -------
        torch.Tensor
            Predicted state ``(batch, seq_len, 2)`` — ``[θ, θ̇]``.
        """
        batch_size, seq_len, _ = u_sequences.shape

        if initial_state is None:
            state = torch.zeros(batch_size, 2, device=u_sequences.device)
        else:
            state = initial_state

        outputs: list[torch.Tensor] = [state.unsqueeze(1)]

        # El WindEstimator se usa en modo stateful (step a paso) en vez de
        # llamar forward() con seq_len=1, porque si recibe un solo paso no
        # activa la recurrencia de la GRU — sería equivalente a una red
        # feed-forward.  Con step() el hidden state se mantiene entre pasos
        # y la GRU funciona como filtro temporal.
        hidden = self.wind_estimator.init_hidden(batch_size, u_sequences.device)
        tau_w_list: list[torch.Tensor] = []

        for i in range(seq_len - 1):
            features = self._build_features(state, u_sequences[:, i, :])

            tau_w, hidden = self.wind_estimator.step(features, hidden)
            tau_w_list.append(tau_w)

            state = self.ode_model.cell(state, u_sequences[:, i, :], tau_w)
            outputs.append(state.unsqueeze(1))

        # Guardamos τ̂_w para que la función de pérdida (WindLoss) pueda
        # calcular los términos de parsimonia λ₁·||τ̂_w||² y de suavizado
        # λ₂·||Δτ̂_w||².  Si no se pasa tau_w a WindLoss, la regularización
        # se desactiva (los términos son siempre cero).
        self._last_tau_w = torch.stack(tau_w_list, dim=1)

        return torch.cat(outputs, dim=1)

    # ------------------------------------------------------------------
    # Convenience wrappers
    # ------------------------------------------------------------------

    def freeze_physics(self) -> None:
        """Freeze physical parameters in the ODE cell."""
        self.ode_model.freeze_physics()

    def unfreeze_physics(self) -> None:
        """Unfreeze physical parameters for end-to-end fine-tuning."""
        self.ode_model.unfreeze_physics()

    def physics_frozen(self) -> bool:
        """Return *True* if physical parameters are frozen."""
        return self.ode_model.physics_frozen()

    def get_physical_parameters(self) -> dict[str, float]:
        return self.ode_model.get_physical_parameters()

    def extra_repr(self) -> str:
        return (
            f"wind_estimator={self.wind_estimator.cell_type}, "
            f"freeze_physics={self.physics_frozen()}"
        )
