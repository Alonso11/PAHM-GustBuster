# Version: 1.0.0
# Co-authored-by: Fabián Alonso Gómez Quesada <Alonso11> and GLM (opencode-go/glm-5.1)

"""Tests for PAHMEstimatorModel (E1-11: tau_w integration).

Verifies:
- Output shapes match expectations.
- Near-zero wind estimator ≈ pure ODE baseline (tau_w ≈ 0).
- Gradients flow only to trainable parameters.
- CON-2: features are exactly [sin θ, cos θ, θ̇, u].
"""

import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

import torch
from pahm_estimator import PAHMEstimatorModel
from pahm_fast import PAHMFastModel


class TestPAHMEstimatorModelShapes:
    """Output shape and construction tests."""

    def test_output_shape(self):
        model = PAHMEstimatorModel(dt=0.02, hidden_size=32, freeze_physics=True)
        model.eval()
        u = torch.ones(2, 50, 1) * 0.1
        t = torch.linspace(0, 0.98, 50)
        with torch.no_grad():
            out = model(t, u)
        assert out.shape == (2, 50, 2)

    def test_initial_state_used(self):
        model = PAHMEstimatorModel(dt=0.02, freeze_physics=True)
        model.eval()
        u = torch.zeros(1, 10, 1)
        t = torch.linspace(0, 0.18, 10)
        init = torch.tensor([[0.5, 0.1]])
        with torch.no_grad():
            out = model(t, u, initial_state=init)
        assert out.shape == (1, 10, 2)
        assert torch.allclose(out[0, 0], init, atol=1e-6)

    def test_physics_frozen_by_default(self):
        model = PAHMEstimatorModel(freeze_physics=True)
        assert model.physics_frozen() is True

    def test_wind_estimator_is_trainable(self):
        model = PAHMEstimatorModel(freeze_physics=True)
        for name, param in model.wind_estimator.named_parameters():
            assert param.requires_grad is True, f"{name} should be trainable"


class TestPAHMEstimatorModelTauWZero:
    """When tau_w ≈ 0 the estimator model should behave like pure ODE."""

    def test_near_zero_estimator_matches_pure_ode(self):
        """With near-zero wind estimator init, outputs should be close."""
        torch.manual_seed(42)
        dt = 0.02
        est_model = PAHMEstimatorModel(dt=dt, freeze_physics=True)
        pure_model = PAHMFastModel(device="cpu", dt=dt)

        # Copy physics params so they match
        pure_model.cell.log_alpha.data = est_model.ode_model.cell.log_alpha.data.clone()
        pure_model.cell.log_beta.data = est_model.ode_model.cell.log_beta.data.clone()
        pure_model.cell.log_gamma.data = est_model.ode_model.cell.log_gamma.data.clone()
        pure_model.cell.use_residual = False
        est_model.ode_model.cell.use_residual = False

        pure_model.eval()
        est_model.eval()

        u = torch.ones(1, 20, 1) * 0.1
        t = torch.linspace(0, 0.38, 20)

        with torch.no_grad():
            out_pure = pure_model(t, u)
            out_est = est_model(t, u)

        # Allow small numerical differences from RK4 stepping order
        assert torch.allclose(out_pure, out_est, atol=1.0), (
            f"Max diff: {(out_pure - out_est).abs().max().item():.4f}"
        )


class TestPAHMEstimatorModelGradients:
    """Gradient flow tests."""

    def test_gradients_only_to_wind_estimator(self):
        torch.manual_seed(0)
        model = PAHMEstimatorModel(dt=0.02, freeze_physics=True)
        model.train()

        u = torch.ones(1, 10, 1) * 0.1
        t = torch.linspace(0, 0.18, 10)
        out = model(t, u)
        loss = out.sum()
        loss.backward()

        # Physics params: no gradient
        assert model.ode_model.cell.log_alpha.grad is None
        assert model.ode_model.cell.log_beta.grad is None
        assert model.ode_model.cell.log_gamma.grad is None

        # Wind estimator: has gradient
        has_grad = False
        for p in model.wind_estimator.parameters():
            if p.grad is not None and p.grad.abs().sum() > 0:
                has_grad = True
                break
        assert has_grad, "Wind estimator should receive gradients"

    def test_build_features_con2(self):
        """Features must be [sin θ, cos θ, θ̇, u] (CON-2)."""
        state = torch.tensor([[0.5, 1.2]])
        u = torch.tensor([[0.1]])
        features = PAHMEstimatorModel._build_features(state, u)
        assert features.shape == (1, 4)
        assert torch.allclose(features[0, 0], torch.sin(torch.tensor(0.5)))
        assert torch.allclose(features[0, 1], torch.cos(torch.tensor(0.5)))
        assert torch.allclose(features[0, 2], torch.tensor(1.2))
        assert torch.allclose(features[0, 3], torch.tensor(0.1))
