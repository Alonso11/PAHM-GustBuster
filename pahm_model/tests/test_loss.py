# Version: 1.0.0
# Co-authored-by: Fabián Alonso Gómez Quesada <Alonso11> and GLM (opencode-go/glm-5.1)

"""Tests for regularized loss (E1-12 / issue #15).

Verifies:
- MSE computes correctly against known values.
- Parsimony term with tau_w=0 gives 0.
- Smoothness term with constant tau_w gives 0.
- Smoothness term penalises jumps.
- WindLoss returns total and components.
- Config loading of lambda_1 and lambda_2.
- Backward pass works (gradients flow).
"""

import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

import torch

from wind_loss import mse_loss, parsimony_loss, smoothness_loss, WindLoss
from config import load_config


class TestMSELoss:
    """Reconstruction loss (L_recon)."""

    def test_identical_gives_zero(self):
        x = torch.randn(2, 10, 1)
        loss_val = mse_loss(x, x)
        assert loss_val.item() == 0.0

    def test_known_value(self):
        a = torch.tensor([[[1.0]], [[2.0]]])
        b = torch.tensor([[[3.0]], [[5.0]]])
        # MSE = ((1-3)^2 + (2-5)^2) / 2 = (4 + 9) / 2 = 6.5
        loss_val = mse_loss(a, b)
        assert abs(loss_val.item() - 6.5) < 1e-5

    def test_different_shapes_broadcast(self):
        a = torch.randn(2, 10, 1)
        b = torch.randn(2, 10, 1)
        loss_val = mse_loss(a, b)
        assert loss_val.shape == ()


class TestParsimonyLoss:
    """L_parsimony = lambda_1 * mean(tau_w^2)."""

    def test_zero_tau_w(self):
        tau = torch.zeros(3, 50, 1)
        loss_val = parsimony_loss(tau, lambda_1=1.0)
        assert loss_val.item() == 0.0

    def test_known_value(self):
        tau = torch.ones(2, 10, 1) * 3.0
        loss_val = parsimony_loss(tau, lambda_1=2.0)
        # mean(tau^2) = 9.0, lambda_1 * 9.0 = 18.0
        assert abs(loss_val.item() - 18.0) < 1e-5

    def test_lambda_scales_linearly(self):
        tau = torch.randn(2, 10, 1)
        l1 = parsimony_loss(tau, lambda_1=1.0)
        l5 = parsimony_loss(tau, lambda_1=5.0)
        assert abs(l5.item() - 5.0 * l1.item()) < 1e-5


class TestSmoothnessLoss:
    """L_smoothness = lambda_2 * mean((tau_w[t+1] - tau_w[t])^2)."""

    def test_constant_tau_w_gives_zero(self):
        tau = torch.ones(2, 50, 1) * 0.5
        loss_val = smoothness_loss(tau, lambda_2=0.01)
        assert loss_val.item() == 0.0

    def test_known_value(self):
        # tau_w = [0, 1, 0] -> diffs = [1, -1]
        tau = torch.tensor([[[0.0], [1.0], [0.0]]])  # (1, 3, 1)
        loss_val = smoothness_loss(tau, lambda_2=0.5)
        # mean(diff^2) = (1^2 + (-1)^2) / 2 = 1.0
        # 0.5 * 1.0 = 0.5
        assert abs(loss_val.item() - 0.5) < 1e-5

    def test_lambda_scales_linearly(self):
        tau = torch.randn(2, 10, 1)
        l1 = smoothness_loss(tau, lambda_2=1.0)
        l3 = smoothness_loss(tau, lambda_2=3.0)
        assert abs(l3.item() - 3.0 * l1.item()) < 1e-5


class TestWindLoss:
    """Combined WindLoss."""

    def test_total_without_tau_w(self):
        """When tau_w is None, parsimony and smoothness are zero."""
        loss_fn = WindLoss(lambda_1=1.0, lambda_2=0.01)
        theta_obs = torch.randn(2, 10, 1)
        theta_hat = torch.randn(2, 10, 1)
        total, comp = loss_fn(theta_obs, theta_hat, tau_w=None)
        assert comp["l_parsimony"].item() == 0.0
        assert comp["l_smooth"].item() == 0.0
        assert abs(total.item() - comp["l_recon"].item()) < 1e-5

    def test_total_with_tau_w(self):
        """All three components contribute when tau_w is given."""
        loss_fn = WindLoss(lambda_1=0.5, lambda_2=0.1)
        theta_obs = torch.randn(2, 10, 1)
        theta_hat = torch.randn(2, 10, 1)
        tau_w = torch.randn(2, 10, 1)
        total, comp = loss_fn(theta_obs, theta_hat, tau_w)
        expected = comp["l_recon"] + comp["l_parsimony"] + comp["l_smooth"]
        assert abs(total.item() - expected.item()) < 1e-5

    def test_identical_theta_gives_only_regularization(self):
        """If theta_obs == theta_hat, total loss is just regularization."""
        loss_fn = WindLoss(lambda_1=1.0, lambda_2=0.01)
        theta = torch.randn(2, 10, 1)
        tau_w = torch.randn(2, 10, 1) * 0.1
        total, comp = loss_fn(theta, theta, tau_w)
        assert comp["l_recon"].item() == 0.0
        assert total.item() > 0.0  # regularization terms are positive

    def test_components_dict_keys(self):
        loss_fn = WindLoss()
        theta_obs = torch.randn(2, 10, 1)
        theta_hat = torch.randn(2, 10, 1)
        tau_w = torch.randn(2, 10, 1)
        _, comp = loss_fn(theta_obs, theta_hat, tau_w)
        expected_keys = {"l_recon", "l_parsimony", "l_smooth", "l_total"}
        assert set(comp.keys()) == expected_keys

    def test_backward(self):
        """Gradients flow through the loss."""
        loss_fn = WindLoss()
        theta_obs = torch.randn(2, 10, 1, requires_grad=False)
        theta_hat = torch.randn(2, 10, 1, requires_grad=True)
        tau_w = torch.randn(2, 10, 1, requires_grad=True)
        total, _ = loss_fn(theta_obs, theta_hat, tau_w)
        total.backward()
        assert theta_hat.grad is not None
        assert tau_w.grad is not None

    def test_extra_repr(self):
        loss_fn = WindLoss(lambda_1=2.0, lambda_2=0.5)
        r = loss_fn.extra_repr()
        assert "lambda_1=2.0" in r
        assert "lambda_2=0.5" in r


class TestConfigLoading:
    """Lambda values must be readable from stage1_config.json."""

    def test_lambdas_from_config(self):
        cfg = load_config()
        assert cfg.loss.lambda_1 == 0.01
        assert cfg.loss.lambda_2 == 0.01

    def test_windloss_from_config(self):
        cfg = load_config()
        loss_fn = WindLoss(lambda_1=cfg.loss.lambda_1, lambda_2=cfg.loss.lambda_2)
        theta = torch.randn(1, 10, 1)
        total, _ = loss_fn(theta, theta, None)
        assert total.item() == 0.0
