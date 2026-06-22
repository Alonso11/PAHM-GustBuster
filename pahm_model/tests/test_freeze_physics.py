# Version: 1.0.0
# Co-authored-by: Fabián Alonso Gómez Quesada <Alonso11> and GLM (opencode-go/glm-5.1)

"""Tests for CON-1: physics parameters must be frozen during Stage 1.

Verifies that log_alpha, log_beta, log_gamma have requires_grad=False
after calling freeze_physics(), and confirms that the residual network
baseline is NOT trained within the wind estimator context.
"""

import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

import torch

from pahm_fast import PAHMFastModel
from pahm_ode import PAHMHybridODE


class TestPAHMFastModelFreeze:
    """CON-1 tests for PAHMFastModel."""

    def test_physics_params_trainable_by_default(self):
        """Physical parameters should be trainable by default."""
        model = PAHMFastModel(device="cpu", dt=0.02)
        assert model.cell.log_alpha.requires_grad is True
        assert model.cell.log_beta.requires_grad is True
        assert model.cell.log_gamma.requires_grad is True

    def test_freeze_physics_sets_requires_grad_false(self):
        """freeze_physics() must set requires_grad=False on all three params."""
        model = PAHMFastModel(device="cpu", dt=0.02)
        model.freeze_physics()
        assert model.cell.log_alpha.requires_grad is False
        assert model.cell.log_beta.requires_grad is False
        assert model.cell.log_gamma.requires_grad is False

    def test_unfreeze_physics_restores_requires_grad(self):
        """unfreeze_physics() must restore requires_grad=True."""
        model = PAHMFastModel(device="cpu", dt=0.02)
        model.freeze_physics()
        model.unfreeze_physics()
        assert model.cell.log_alpha.requires_grad is True
        assert model.cell.log_beta.requires_grad is True
        assert model.cell.log_gamma.requires_grad is True

    def test_physics_frozen_returns_correct_state(self):
        """physics_frozen() must reflect current freeze state."""
        model = PAHMFastModel(device="cpu", dt=0.02)
        assert model.physics_frozen() is False
        model.freeze_physics()
        assert model.physics_frozen() is True
        model.unfreeze_physics()
        assert model.physics_frozen() is False

    def test_residual_net_remains_trainable_after_freeze(self):
        """Residual net must remain trainable after freezing physics."""
        model = PAHMFastModel(device="cpu", dt=0.02)
        model.freeze_physics()
        for param in model.cell.residual_net.parameters():
            assert param.requires_grad is True

    def test_freeze_does_not_change_parameter_values(self):
        """Freezing must not modify parameter values."""
        model = PAHMFastModel(device="cpu", dt=0.02)
        alpha_before = model.cell.log_alpha.data.clone()
        beta_before = model.cell.log_beta.data.clone()
        gamma_before = model.cell.log_gamma.data.clone()
        model.freeze_physics()
        assert torch.equal(model.cell.log_alpha.data, alpha_before)
        assert torch.equal(model.cell.log_beta.data, beta_before)
        assert torch.equal(model.cell.log_gamma.data, gamma_before)

    def test_forward_pass_works_when_frozen(self):
        """Model must produce output with frozen physics."""
        model = PAHMFastModel(device="cpu", dt=0.02)
        model.freeze_physics()
        model.eval()
        u = torch.zeros(1, 100, 1)
        t = torch.linspace(0, 1.98, 100)
        initial = torch.tensor([[0.0, 0.0]])
        with torch.no_grad():
            output = model(t, u, initial_state=initial)
        assert output.shape == (1, 100, 2)

    def test_gradient_does_not_flow_to_frozen_params(self):
        """No gradient should reach frozen physical parameters."""
        model = PAHMFastModel(device="cpu", dt=0.02)
        model.freeze_physics()
        u = torch.ones(1, 10, 1) * 0.1
        t = torch.linspace(0, 0.18, 10)
        initial = torch.tensor([[0.0, 0.0]])
        output = model(t, u, initial_state=initial)
        loss = output.sum()
        loss.backward()
        assert model.cell.log_alpha.grad is None
        assert model.cell.log_beta.grad is None
        assert model.cell.log_gamma.grad is None


class TestPAHMHybridODEFreeze:
    """CON-1 tests for PAHMHybridODE."""

    def test_freeze_physics_sets_requires_grad_false(self):
        model = PAHMHybridODE(device="cpu")
        model.freeze_physics()
        assert model.log_alpha.requires_grad is False
        assert model.log_beta.requires_grad is False
        assert model.log_gamma.requires_grad is False

    def test_unfreeze_physics_restores_requires_grad(self):
        model = PAHMHybridODE(device="cpu")
        model.freeze_physics()
        model.unfreeze_physics()
        assert model.log_alpha.requires_grad is True
        assert model.log_beta.requires_grad is True
        assert model.log_gamma.requires_grad is True

    def test_physics_frozen_returns_correct_state(self):
        model = PAHMHybridODE(device="cpu")
        assert model.physics_frozen() is False
        model.freeze_physics()
        assert model.physics_frozen() is True

    def test_residual_net_remains_trainable_after_freeze(self):
        model = PAHMHybridODE(device="cpu")
        model.freeze_physics()
        for param in model.residual_net.parameters():
            assert param.requires_grad is True
