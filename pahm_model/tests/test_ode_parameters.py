"""Tests for verifying the learned physical parameters of the ODE base models (NFR-6 checklist (a)).

This test checks that loading the pre-trained checkpoints (both the torchdiffeq-based
PAHMHybridODE and the fast vectorised PAHMFastModel) yields the exact calibrated
physical parameters (alpha, beta, gamma) matching the baseline expectations.
"""

from pathlib import Path
import pytest

from pahm_ode import PAHMHybridODE
from pahm_fast import PAHMFastModel

HERE = Path(__file__).resolve().parent
MODEL_DIR = HERE.parent

# Baseline expectations verified from the provided .pth files:
EXPECTED_ODE_PHYSICS = {
    "alpha (gain)": 229.91053771972656,
    "beta (friction)": 0.5388615727424622,
    "gamma (gravity)": 18.13859748840332,
}

EXPECTED_FAST_PHYSICS = {
    "alpha (gain)": 174.2838134765625,
    "beta (friction)": 0.4842835068702698,
    "gamma (gravity)": 19.903053283691406,
}


def test_hybrid_ode_parameters_loaded_correctly():
    """Verify that loading the hybrid ODE model loads the correct alpha, beta, gamma."""
    model_path = MODEL_DIR / "pahm_ode_v4_best.pth"
    assert model_path.exists(), f"Expected checkpoint not found at: {model_path}"

    model = PAHMHybridODE(device="cpu")
    physics_params = model.load_model(str(model_path))

    # Verify return dictionary
    for key, expected_val in EXPECTED_ODE_PHYSICS.items():
        assert key in physics_params
        assert pytest.approx(physics_params[key], rel=1e-5) == expected_val

    # Verify actual loaded properties in the model instance
    assert pytest.approx(model.alpha.item(), rel=1e-5) == EXPECTED_ODE_PHYSICS["alpha (gain)"]
    assert pytest.approx(model.beta.item(), rel=1e-5) == EXPECTED_ODE_PHYSICS["beta (friction)"]
    assert pytest.approx(model.gamma.item(), rel=1e-5) == EXPECTED_ODE_PHYSICS["gamma (gravity)"]


def test_fast_model_parameters_loaded_correctly():
    """Verify that loading the fast model loads the correct alpha, beta, gamma."""
    model_path = MODEL_DIR / "pahm_fast_v2_best.pth"
    assert model_path.exists(), f"Expected checkpoint not found at: {model_path}"

    model = PAHMFastModel(device="cpu", dt=0.02)
    physics_params = model.load_model(str(model_path))

    # Verify return dictionary
    for key, expected_val in EXPECTED_FAST_PHYSICS.items():
        assert key in physics_params
        assert pytest.approx(physics_params[key], rel=1e-5) == expected_val

    # Verify actual loaded properties in the model instance (via model.cell)
    assert pytest.approx(model.cell.alpha.item(), rel=1e-5) == EXPECTED_FAST_PHYSICS["alpha (gain)"]
    assert pytest.approx(model.cell.beta.item(), rel=1e-5) == EXPECTED_FAST_PHYSICS["beta (friction)"]
    assert pytest.approx(model.cell.gamma.item(), rel=1e-5) == EXPECTED_FAST_PHYSICS["gamma (gravity)"]
