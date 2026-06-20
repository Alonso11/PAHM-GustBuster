# Version: 1.0.0
# Co-authored-by: [team]

"""Wind perturbation estimator (Stage 1, Issue #10).

Implements a recurrent estimator (GRU or LSTM) that maps a sliding window
of observable state features to a scalar wind-torque estimate τ_w(t) at
every time step.

Interface contract
------------------
* Input:  (batch, seq_len, 4)  — [sin θ, cos θ, θ̇, u]
* Output: (batch, seq_len, 1)  — τ̂_w(t) per step

Design decisions
----------------
1. ``input_size`` is fixed to 4 and enforced via a hard assertion inside
   ``forward``.  This protects CON-2: the residual r(t) = θ_obs − θ̂_ODE
   must **not** be fed as a feature; the network must infer the perturbation
   solely from the physical state and control input.

2. The output keeps the full time axis (``batch_first=True``, no collapsing
   of seq_len).  The ODE integrator needs τ̂_w at every integration step, not
   only at the end of the window.

3. The final projection is a linear layer with near-zero initialization so
   the estimator starts close to τ̂_w ≈ 0 (pure-physics baseline) before
   training nudges it away from zero.

4. Cell type ("GRU" or "LSTM", case-insensitive) is selected at construction
   time; this lets ``stage1_config.json`` drive the architecture without code
   changes.
"""

from __future__ import annotations

import torch
import torch.nn as nn

_ALLOWED_INPUT_SIZE = 4
_SUPPORTED_CELL_TYPES = {"GRU", "LSTM"}


class WindEstimator(nn.Module):
    """Recurrent wind-torque estimator.

    Parameters
    ----------
    input_size:
        Number of input features per time step.  **Must be 4** (CON-2).
        Passing any other value raises ``ValueError`` at construction time.
    hidden_size:
        Number of units in the recurrent hidden state.
    num_layers:
        Number of stacked recurrent layers.
    cell_type:
        Recurrent cell family — ``"GRU"`` or ``"LSTM"`` (case-insensitive).
    """

    def __init__(
        self,
        input_size: int = 4,
        hidden_size: int = 64,
        num_layers: int = 1,
        cell_type: str = "GRU",
    ) -> None:
        super().__init__()

        # --- CON-2 guard: exactly 4 features allowed ---
        if input_size != _ALLOWED_INPUT_SIZE:
            raise ValueError(
                f"WindEstimator only accepts input_size={_ALLOWED_INPUT_SIZE} "
                f"(sin θ, cos θ, θ̇, u).  Got input_size={input_size}.  "
                "Do NOT include the ODE residual r(t) as a feature (CON-2)."
            )

        normalized_cell = cell_type.upper()
        if normalized_cell not in _SUPPORTED_CELL_TYPES:
            raise ValueError(
                f"Unsupported cell_type '{cell_type}'. "
                f"Choose one of {sorted(_SUPPORTED_CELL_TYPES)}."
            )

        self.input_size = input_size
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.cell_type = normalized_cell

        # --- Recurrent backbone ---
        rnn_cls = nn.GRU if normalized_cell == "GRU" else nn.LSTM
        self.rnn = rnn_cls(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,  # (batch, seq_len, features)
        )

        # --- Output projection: hidden → scalar τ̂_w ---
        self.output_proj = nn.Linear(hidden_size, 1)
        # Near-zero init: start from physics-only baseline (τ̂_w ≈ 0)
        nn.init.uniform_(self.output_proj.weight, -1e-4, 1e-4)
        nn.init.zeros_(self.output_proj.bias)

    # ------------------------------------------------------------------
    # Forward (batched)
    # ------------------------------------------------------------------

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Estimate wind torque for every step in the input window.

        Parameters
        ----------
        x:
            Tensor of shape ``(batch, seq_len, 4)`` containing
            [sin θ, cos θ, θ̇, u] at each time step.

        Returns
        -------
        torch.Tensor
            Shape ``(batch, seq_len, 1)`` — τ̂_w(t) per step.

        Raises
        ------
        ValueError
            If the last dimension of ``x`` is not 4 (CON-2).
        """
        if x.shape[-1] != _ALLOWED_INPUT_SIZE:
            raise ValueError(
                f"WindEstimator.forward received input with {x.shape[-1]} features "
                f"but requires exactly {_ALLOWED_INPUT_SIZE} "
                "(sin θ, cos θ, θ̇, u).  "
                "The residual r(t) must NOT be included (CON-2)."
            )

        rnn_out, _ = self.rnn(x)

        tau_hat = self.output_proj(rnn_out)
        return tau_hat

    # ------------------------------------------------------------------
    # Stateful step (for autoregressive rollout)
    # ------------------------------------------------------------------
    #
    # Por qué existe `step()` además de `forward()`:
    #
    #   `forward()` procesa una secuencia completa de una sola vez
    #   (batch, seq_len, 4) → (batch, seq_len, 1).  Sirve para inferencia
    #   en lote o evaluación.
    #
    #   `step()` procesa un solo paso (batch, 4) → (batch, 1) y recibe
    #   el hidden state anterior, devolviendo el nuevo.  Esto es necesario
    #   en el rollout autoregresivo de PAHMEstimatorModel:
    #
    #       for i in range(seq_len):
    #           tau_w, hidden = wind_estimator.step(features, hidden)
    #           state = ode_cell(state, u[i], tau_w)
    #
    #   Si en ese loop llamáramos `forward(features.unsqueeze(1))` con
    #   seq_len=1, la GRU nunca usaría su recurrencia — sería equivalente
    #   a una red feed-forward.  Con `step()` el hidden state se mantiene
    #   a lo largo del tiempo, y la GRU funciona como un verdadero filtro
    #   temporal.  (Esto es análogo a usar un GRUCell en lugar de GRU).
    #
    # ------------------------------------------------------------------

    def init_hidden(self, batch_size: int, device: torch.device):
        """Return a zero hidden state for the recurrent cell.

        For GRU: ``(num_layers, batch, hidden_size)``.
        For LSTM: ``(h0, c0)`` each of shape ``(num_layers, batch, hidden_size)``.
        """
        if self.cell_type == "LSTM":
            h0 = torch.zeros(self.num_layers, batch_size, self.hidden_size, device=device)
            c0 = torch.zeros(self.num_layers, batch_size, self.hidden_size, device=device)
            return (h0, c0)
        return torch.zeros(self.num_layers, batch_size, self.hidden_size, device=device)

    def step(self, x: torch.Tensor, hidden):
        """Single recurrent step: process one feature vector.

        Parameters
        ----------
        x:
            ``(batch, 4)`` — one row of [sin θ, cos θ, θ̇, u].
        hidden:
            Previous hidden state from ``init_hidden`` or previous ``step``.

        Returns
        -------
        (tau_w, new_hidden)
            tau_w:    ``(batch, 1)`` — torque estimate for this step.
            new_hidden: updated hidden state (same shape as input ``hidden``).
        """
        rnn_out, new_hidden = self.rnn(x.unsqueeze(1), hidden)
        tau_w = self.output_proj(rnn_out[:, 0, :])  # (batch, 1)
        return tau_w, new_hidden

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def extra_repr(self) -> str:
        return (
            f"cell_type={self.cell_type}, "
            f"input_size={self.input_size}, "
            f"hidden_size={self.hidden_size}, "
            f"num_layers={self.num_layers}"
        )
