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

import logging

import torch
import torch.nn as nn

from wind_estimator import WindEstimator
from pahm_fast import PAHMFastModel

_logger = logging.getLogger(__name__)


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
        tbptt_window: int = 0,
        physics_checkpoint: str | None = None,
        device: str = "cpu",
    ) -> None:
        super().__init__()

        # Truncated BPTT: cada `tbptt_window` pasos el rollout corta la cadena
        # de gradiente (ver `forward`).  0 (o None) => BPTT completo sobre toda
        # la secuencia (comportamiento anterior).
        self.tbptt_window = tbptt_window or 0

        # --- Wind estimator (trainable) ---
        self.wind_estimator = WindEstimator(
            input_size=4,
            hidden_size=hidden_size,
            num_layers=num_layers,
            cell_type=cell_type,
        )

        # --- Physics ODE cell (frozen in Stage 1) ---
        self.ode_model = PAHMFastModel(device=device, dt=dt)

        # Carga la física CALIBRADA (α, β, γ ajustados a los datos) desde un
        # checkpoint del baseline antes de congelar.  Sin esto se congela el
        # init (α=20, β=0.5, γ=10), que está descalibrado (α real ~174): el
        # estimador de viento terminaría compensando el error de ganancia en
        # vez de estimar viento.  CON-1 pide congelar la *física conocida*.
        if physics_checkpoint:
            self._load_calibrated_physics(physics_checkpoint, device)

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

    def _load_calibrated_physics(self, checkpoint_path: str, device: str) -> None:
        """Copia α, β, γ calibrados (log-space) desde un checkpoint del baseline.

        Solo toca los parámetros físicos del ODE (`log_alpha/beta/gamma`); no
        carga el residual_net ni nada más.  Acepta el formato de
        ``PAHMFastModel.save_model`` (``{'state_dict': ...}``) o un state_dict
        plano.  Las claves se buscan por sufijo para tolerar prefijos.
        """
        ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
        state = ckpt.get("state_dict", ckpt) if isinstance(ckpt, dict) else ckpt
        cell = self.ode_model.cell
        loaded = {}
        with torch.no_grad():
            for name in ("log_alpha", "log_beta", "log_gamma"):
                key = next((k for k in state if k.endswith(name)), None)
                if key is None:
                    raise KeyError(
                        f"'{name}' no está en {checkpoint_path}; no se puede "
                        "cargar la física calibrada."
                    )
                getattr(cell, name).copy_(state[key].to(device))
                loaded[name] = float(torch.exp(state[key]).item())
        _logger.info(
            "Física calibrada cargada de %s: α=%.2f β=%.3f γ=%.2f",
            checkpoint_path,
            loaded["log_alpha"],
            loaded["log_beta"],
            loaded["log_gamma"],
        )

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

    @staticmethod
    def _detach_hidden(hidden):
        """Detach the recurrent hidden state (GRU tensor or LSTM tuple).

        Corta el grafo de autograd que arrastra el hidden state sin
        modificar su valor, para el truncated BPTT.
        """
        if isinstance(hidden, tuple):
            return tuple(h.detach() for h in hidden)
        return hidden.detach()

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
            # Truncated BPTT: cada `tbptt_window` pasos cortamos la cadena de
            # gradiente (detach del estado físico y del hidden de la GRU).  El
            # backward deja de recorrer toda la secuencia (~24k pasos), donde el
            # gradiente se desvanecía y dejaba al estimador pegado en τ̂_w≈cte.
            # La simulación NO se reinicia: el estado y el hidden siguen
            # avanzando; solo se corta el grafo de autograd entre ventanas.
            if self.tbptt_window and i > 0 and i % self.tbptt_window == 0:
                state = state.detach()
                hidden = self._detach_hidden(hidden)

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

    @property
    def last_tau_w(self) -> torch.Tensor:
        """Último τ̂_w producido por ``forward`` (shape ``(batch, seq-1, 1)``).

        Acceso público al ``_last_tau_w`` privado, para que los evaluadores
        (``evaluate_stage1``, ``evaluate_wind_recovery``, ``eval_synthetic``)
        no alcancen atributo protegido.  Si ``forward`` aún no se ha
        llamado, lanza ``AttributeError`` tal como el original.
        """
        return self._last_tau_w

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
