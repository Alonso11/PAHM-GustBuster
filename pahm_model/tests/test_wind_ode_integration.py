# Version: 1.0.0
# Co-authored-by: Fabián Alonso Gómez Quesada <Alonso11> and GLM (opencode-go/glm-5.1)

"""Integration tests: loss + ODE + tau_w=0 (E1-13 / issue #14).

Tolerances documented
---------------------
- ``ATOL_THETA = 1.0``   — max angle diff (deg) between ODE+tau_w=0 and pure ODE.
  The physics cell uses RK4 with dt=0.02; accumulated numerical errors
  over 50+ steps stay below 1°.
- ``ATOL_LOSS = 1e-5``   — floating-point equality for loss components.
- ``ATOL_ZERO  = 1e-10``  — literal zero checks (parsimony with tau_w=0).

These tests run on CPU and have **no dependency on W&B, GPU,
or external checkpoint files** (NFR-6).
"""

import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

import torch
import math

from pahm_fast import PAHMFastModel
from pahm_estimator import PAHMEstimatorModel
from wind_loss import WindLoss


# --- Documented tolerances ---
ATOL_THETA = 1.0        # degrees: tau_w ≈ 0 must match pure ODE
ATOL_LOSS  = 1e-5       # loss component equality
ATOL_ZERO  = 1e-10      # literal zero


class TestTauWZeroIntegration:
    """When tau_w ≈ 0, the combined model must reproduce the pure ODE."""

    def test_pure_ode_equivalence(self):
        """ODE + tau_w=0 must match pure ODE within ATOL_THETA."""
        torch.manual_seed(0)
        dt = 0.02

        combined = PAHMEstimatorModel(dt=dt, freeze_physics=True)
        pure     = PAHMFastModel(device="cpu", dt=dt)

        # Match physics params
        pure.cell.log_alpha.data = combined.ode_model.cell.log_alpha.data.clone()
        pure.cell.log_beta.data  = combined.ode_model.cell.log_beta.data.clone()
        pure.cell.log_gamma.data = combined.ode_model.cell.log_gamma.data.clone()
        pure.cell.use_residual = False
        combined.ode_model.cell.use_residual = False

        # Synced initial state
        init = torch.tensor([[0.2, 0.0]])

        u = torch.ones(1, 60, 1) * 0.15
        t = torch.linspace(0, 1.18, 60)

        pure.eval()
        combined.eval()
        with torch.no_grad():
            out_pure    = pure(t, u, initial_state=init)
            out_combined = combined(t, u, initial_state=init)

        # Convert to degrees for comparison
        theta_pure_deg    = torch.rad2deg(out_pure[0, :, 0])
        theta_combined_deg = torch.rad2deg(out_combined[0, :, 0])

        max_diff = (theta_pure_deg - theta_combined_deg).abs().max().item()
        assert max_diff < ATOL_THETA, (
            f"Max diff {max_diff:.4f}° exceeds tolerance {ATOL_THETA}°"
        )

    def test_multiple_initial_states(self):
        """Equivalence must hold from different starting angles."""
        for angle_deg in [0.0, 45.0, -30.0]:
            angle_rad = math.radians(angle_deg)
            combined = PAHMEstimatorModel(dt=0.02, freeze_physics=True)
            pure     = PAHMFastModel(device="cpu", dt=0.02)
            pure.cell.use_residual = False
            combined.ode_model.cell.use_residual = False
            # Copy params
            pure.cell.log_alpha.data = combined.ode_model.cell.log_alpha.data.clone()
            pure.cell.log_beta.data  = combined.ode_model.cell.log_beta.data.clone()
            pure.cell.log_gamma.data = combined.ode_model.cell.log_gamma.data.clone()

            init = torch.tensor([[angle_rad, 0.0]])
            u = torch.zeros(1, 30, 1)
            t = torch.linspace(0, 0.58, 30)

            with torch.no_grad():
                out_pure    = pure(t, u, initial_state=init)
                out_combined = combined(t, u, initial_state=init)

            theta_pure_deg    = torch.rad2deg(out_pure[0, :, 0])
            theta_combined_deg = torch.rad2deg(out_combined[0, :, 0])
            max_diff = (theta_pure_deg - theta_combined_deg).abs().max().item()
            assert max_diff < ATOL_THETA, (
                f"Angle {angle_deg}°: max diff {max_diff:.4f}° > {ATOL_THETA}°"
            )


class TestLossWithTauWZero:
    """Loss function behavior when tau_w = 0."""

    def test_parsimony_zero_when_tau_zero(self):
        """Parsimony term must be exactly 0 when tau_w = 0."""
        tau = torch.zeros(2, 50, 1)
        loss_fn = WindLoss(lambda_1=1.0)
        _, comp = loss_fn(torch.randn(2, 50, 1), torch.randn(2, 50, 1), tau)
        assert comp["l_parsimony"].item() < ATOL_ZERO

    def test_smoothness_zero_when_tau_constant(self):
        """Smoothness term must be 0 when tau_w is constant."""
        tau = torch.ones(2, 50, 1) * 0.3
        loss_fn = WindLoss(lambda_2=0.01)
        _, comp = loss_fn(torch.randn(2, 50, 1), torch.randn(2, 50, 1), tau)
        assert comp["l_smooth"].item() < ATOL_ZERO

    def test_smoothness_penalises_jumps(self):
        """Smoothness must penalise abrupt changes in tau_w."""
        tau_constant = torch.ones(2, 50, 1) * 0.5
        tau_jumpy    = torch.cat([
            torch.ones(2, 25, 1) * 0.0,
            torch.ones(2, 25, 1) * 1.0,
        ], dim=1)

        loss_fn = WindLoss(lambda_2=1.0)
        _, comp_c = loss_fn(torch.randn(2, 50, 1), torch.randn(2, 50, 1), tau_constant)
        _, comp_j = loss_fn(torch.randn(2, 50, 1), torch.randn(2, 50, 1), tau_jumpy)

        assert comp_c["l_smooth"].item() < ATOL_ZERO
        assert comp_j["l_smooth"].item() > ATOL_LOSS

    def test_total_loss_equals_recon_when_tau_zero(self):
        """With tau_w = 0, total loss must equal reconstruction loss."""
        loss_fn = WindLoss(lambda_1=1.0, lambda_2=0.01)
        theta_obs = torch.randn(2, 10, 1)
        theta_hat = torch.randn(2, 10, 1)
        tau = torch.zeros(2, 10, 1)
        total, comp = loss_fn(theta_obs, theta_hat, tau)
        assert abs(total.item() - comp["l_recon"].item()) < ATOL_LOSS


class TestNoExternalDependencies:
    """These tests must not require W&B, GPU, or checkpoint files (NFR-6)."""

    def test_runs_on_cpu_without_gpu(self):
        """All computations must work on CPU without requiring GPU."""
        model = PAHMEstimatorModel(dt=0.02, freeze_physics=True)
        u = torch.randn(1, 20, 1)
        t = torch.linspace(0, 0.38, 20)
        with torch.no_grad():
            model(t, u)
        # No exception = pass

    def test_no_checkpoint_required(self):
        """Model must produce output from default params, no loading needed."""
        model = PAHMEstimatorModel(dt=0.02, freeze_physics=True)
        u = torch.randn(1, 10, 1)
        t = torch.linspace(0, 0.18, 10)
        with torch.no_grad():
            out = model(t, u)
        assert out.shape == (1, 10, 2)
