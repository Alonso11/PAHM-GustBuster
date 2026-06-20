# Version: 1.0.0
# Co-authored-by: [team]

"""Tests for WindEstimator (Stage 1, NFR-6).

Validates tensor-contract properties of the wind estimator *before*
any training takes place.  No GPU, no W&B, no real data are required.

Covered requirements
--------------------
NFR-6 b) Estimator produces outputs with the correct dimensionality.
NFR-6 c) Estimator outputs near-zero when fed pure-physics data
         (guaranteed by near-zero initialization, checked via threshold).
CON-2   The estimator refuses inputs with features ≠ 4 (no residual).
"""

from __future__ import annotations

import json
import os
import sys

import pytest
import torch

# ---------------------------------------------------------------------------
# Path setup — mirror the pattern used in test_freeze_physics.py
# ---------------------------------------------------------------------------
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from wind_estimator import WindEstimator  # noqa: E402  (after sys.path setup)

# ---------------------------------------------------------------------------
# Config helpers
# ---------------------------------------------------------------------------

_CONFIG_PATH = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "..",
    "..",
    "configs",
    "stage1_config.json",
)

_FALLBACK_HIDDEN_SIZE = 64
_FALLBACK_WINDOW_SIZE = 20
_FALLBACK_NUM_LAYERS = 1


def _load_cfg() -> dict:
    """Return config dict, falling back to safe defaults if file is missing."""
    try:
        with open(_CONFIG_PATH) as fh:
            raw = json.load(fh)
        return raw
    except FileNotFoundError:
        return {}


_CFG = _load_cfg()
HIDDEN_SIZE: int = _CFG.get("hidden_size", _FALLBACK_HIDDEN_SIZE)
WINDOW_SIZE: int = _CFG.get("window_size", _FALLBACK_WINDOW_SIZE)
NUM_LAYERS: int = _CFG.get("num_layers", _FALLBACK_NUM_LAYERS)

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture()
def gru_estimator() -> WindEstimator:
    """Freshly constructed GRU estimator on CPU."""
    return WindEstimator(
        input_size=4,
        hidden_size=HIDDEN_SIZE,
        num_layers=NUM_LAYERS,
        cell_type="GRU",
    ).to("cpu")


@pytest.fixture()
def lstm_estimator() -> WindEstimator:
    """Freshly constructed LSTM estimator on CPU."""
    return WindEstimator(
        input_size=4,
        hidden_size=HIDDEN_SIZE,
        num_layers=NUM_LAYERS,
        cell_type="LSTM",
    ).to("cpu")


def _make_input(batch: int, seq_len: int, features: int = 4) -> torch.Tensor:
    """Return a random tensor of shape (batch, seq_len, features) on CPU."""
    torch.manual_seed(0)
    return torch.randn(batch, seq_len, features, dtype=torch.float32)


# ===========================================================================
# Test 1 — GRU output shape
# ===========================================================================


class TestGRUOutputShape:
    """NFR-6 b): GRU estimator must return (batch, window_size, 1)."""

    def test_gru_output_shape(self, gru_estimator: WindEstimator) -> None:
        batch = 8
        x = _make_input(batch, WINDOW_SIZE)
        with torch.no_grad():
            out = gru_estimator(x)

        assert out.shape == (batch, WINDOW_SIZE, 1), (
            f"Expected (8, {WINDOW_SIZE}, 1), got {tuple(out.shape)}"
        )

    def test_gru_output_dtype_is_float32(self, gru_estimator: WindEstimator) -> None:
        x = _make_input(4, WINDOW_SIZE)
        with torch.no_grad():
            out = gru_estimator(x)
        assert out.dtype == torch.float32

    def test_gru_output_device_is_cpu(self, gru_estimator: WindEstimator) -> None:
        x = _make_input(4, WINDOW_SIZE)
        with torch.no_grad():
            out = gru_estimator(x)
        assert out.device.type == "cpu"


# ===========================================================================
# Test 2 — LSTM output shape
# ===========================================================================


class TestLSTMOutputShape:
    """NFR-6 b): LSTM estimator must return (batch, window_size, 1)."""

    def test_lstm_output_shape(self, lstm_estimator: WindEstimator) -> None:
        batch = 8
        x = _make_input(batch, WINDOW_SIZE)
        with torch.no_grad():
            out = lstm_estimator(x)

        assert out.shape == (batch, WINDOW_SIZE, 1), (
            f"Expected (8, {WINDOW_SIZE}, 1), got {tuple(out.shape)}"
        )

    def test_lstm_output_dtype_is_float32(self, lstm_estimator: WindEstimator) -> None:
        x = _make_input(4, WINDOW_SIZE)
        with torch.no_grad():
            out = lstm_estimator(x)
        assert out.dtype == torch.float32


# ===========================================================================
# Test 3 — Parametrized output shape over (batch, seq_len) combinations
# ===========================================================================


@pytest.mark.parametrize(
    "batch_size, window_size",
    [
        (1, 10),
        (4, 20),
        (8, 50),
        (16, 100),
        (2, 1),     # edge: single time step
        (1, 200),   # edge: long sequence
    ],
)
@pytest.mark.parametrize("cell_type", ["GRU", "LSTM"])
def test_output_shape_parametrized(
    batch_size: int, window_size: int, cell_type: str
) -> None:
    """NFR-6 b): output shape must be (batch, seq_len, 1) for all valid inputs."""
    estimator = WindEstimator(
        input_size=4,
        hidden_size=HIDDEN_SIZE,
        num_layers=NUM_LAYERS,
        cell_type=cell_type,
    ).to("cpu")

    x = _make_input(batch_size, window_size)
    with torch.no_grad():
        out = estimator(x)

    assert out.shape == (batch_size, window_size, 1), (
        f"[{cell_type}] batch={batch_size} seq={window_size}: "
        f"expected {(batch_size, window_size, 1)}, got {tuple(out.shape)}"
    )


# ===========================================================================
# Test 4 — Strict rejection of inputs with features ≠ 4
# ===========================================================================


class TestInputFeaturesStrict:
    """CON-2: estimator must reject any input whose last dim is not 4."""

    @pytest.mark.parametrize("bad_features", [1, 2, 3, 5, 8])
    def test_wrong_feature_count_raises_at_construction(
        self, bad_features: int
    ) -> None:
        """Construction with input_size ≠ 4 must raise ValueError."""
        with pytest.raises(ValueError, match="input_size"):
            WindEstimator(input_size=bad_features, hidden_size=32, num_layers=1)

    @pytest.mark.parametrize("bad_features", [1, 2, 3, 5, 8])
    def test_wrong_feature_count_raises_at_forward(
        self, gru_estimator: WindEstimator, bad_features: int
    ) -> None:
        """forward() with wrong last dim must raise ValueError (defensive guard)."""
        bad_x = torch.randn(4, WINDOW_SIZE, bad_features)
        with pytest.raises(ValueError):
            gru_estimator(bad_x)


# ===========================================================================
# Test 5 — Explicit rejection of the residual as a 5th feature (CON-2)
# ===========================================================================


class TestNoResidualAsFeature:
    """CON-2: WindEstimator must not accept a 5-feature input.

    The forbidden layout would be [sin θ, cos θ, θ̇, u, r(t)] where
    r(t) = θ_obs − θ̂_ODE is the ODE residual.  Adding it as a feature
    would short-circuit the latent-state estimation task.
    """

    def test_five_features_raises_at_construction(self) -> None:
        """Constructing with input_size=5 must raise ValueError."""
        with pytest.raises(ValueError, match="input_size"):
            WindEstimator(input_size=5, hidden_size=32, num_layers=1)

    def test_five_features_raises_at_forward(
        self, gru_estimator: WindEstimator
    ) -> None:
        """Passing a 5-feature tensor to forward() must raise ValueError."""
        # Simulate: someone appended r(t) as the 5th column
        state_4 = _make_input(4, WINDOW_SIZE, features=4)
        residual = torch.randn(4, WINDOW_SIZE, 1)  # r(t) — forbidden
        forbidden_input = torch.cat([state_4, residual], dim=-1)  # (4, W, 5)

        assert forbidden_input.shape[-1] == 5, "Test setup error"

        with pytest.raises(ValueError, match="CON-2|residual|4 features"):
            gru_estimator(forbidden_input)

    def test_error_message_mentions_con2(self) -> None:
        """ValueError at construction must mention CON-2 for traceability."""
        with pytest.raises(ValueError, match="CON-2"):
            WindEstimator(input_size=5, hidden_size=32, num_layers=1)

    def test_error_message_at_forward_mentions_con2(
        self, gru_estimator: WindEstimator
    ) -> None:
        """ValueError at forward must also mention CON-2."""
        bad_x = torch.randn(2, WINDOW_SIZE, 5)
        with pytest.raises(ValueError, match="CON-2"):
            gru_estimator(bad_x)


# ===========================================================================
# Bonus — NFR-6 c): near-zero output on unperturbed (pure physics) data
# ===========================================================================


class TestNearZeroOutputOnPurePhysics:
    """NFR-6 c): untrained estimator should produce |τ̂_w| < tolerance.

    This is guaranteed structurally by the near-zero initialization of
    ``output_proj``.  The test uses a conservative threshold (0.01 N·m)
    that any freshly created estimator should trivially satisfy.
    """

    _TOLERANCE = 0.01  # N·m — well above numerical noise, well below physics scale

    @pytest.mark.parametrize("cell_type", ["GRU", "LSTM"])
    def test_fresh_estimator_output_near_zero(self, cell_type: str) -> None:
        estimator = WindEstimator(
            input_size=4,
            hidden_size=HIDDEN_SIZE,
            num_layers=NUM_LAYERS,
            cell_type=cell_type,
        ).to("cpu")
        estimator.eval()

        # Simulate a pure-physics trajectory: small angle, no wind
        torch.manual_seed(42)
        x = _make_input(batch=4, seq_len=WINDOW_SIZE)

        with torch.no_grad():
            tau_hat = estimator(x)

        max_abs = tau_hat.abs().max().item()
        assert max_abs < self._TOLERANCE, (
            f"[{cell_type}] Fresh estimator output too large: "
            f"max |τ̂_w| = {max_abs:.6f} ≥ {self._TOLERANCE} (threshold).  "
            "Check near-zero initialization of output_proj."
        )
