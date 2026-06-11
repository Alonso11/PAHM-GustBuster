"""Synthetic wind recovery evaluation (Issue #19 — NFR-6f).

Purpose
-------
Answers the question: does the trained WindEstimator actually recover a
known wind torque, or does it merely reduce MSE by chance?

On real data there is no ground truth for tau_w(t). The only rigorous
verification is to:

1. Inject a *known* tau_w(t) pattern into the ODE (step, ramp, sine, or a
   Gaussian gust) to generate a synthetic trajectory.
2. Feed that trajectory through the trained estimator to obtain tau_hat_w(t).
3. Compute correlation and RMSE between the true tau_w and the estimate.

If the estimator is working it should produce high Pearson correlation
(>= 0.70) and low normalised RMSE (<= 0.60). If it produces tau_hat_w ~= 0
regardless of the pattern, the lambda_1 problem is still present.

This covers NFR-6f: "El estimador de viento recupera, dentro de una
tolerancia, un torque de perturbacion conocido inyectado en datos
sinteticos."

Usage
-----
    uv run python pahm_model/eval_synthetic.py \\
        --checkpoint results/stage1/checkpoints/best_model.pt \\
        --config    configs/stage1_config.json \\
        --output    results/stage1/synthetic_eval.json

SOLID mapping
-------------
- S (Single Responsibility): TrajectoryGenerator, EstimatorRunner,
  MetricsComputer, and Reporter each do exactly one thing.
- O (Open/Closed): new wind patterns subclass WindPatternBase without
  touching the evaluator.
- L (Liskov Substitution): all WindPatternBase subclasses are
  interchangeable wherever a WindPatternBase is expected.
- I (Interface Segregation): WindPatternBase exposes only the two methods
  its consumers need; Reporter exposes only report() and supports_format().
- D (Dependency Inversion): SyntheticEvaluator depends on EvaluatorConfig
  which holds abstract types, not concrete classes.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from abc import ABC, abstractmethod
from dataclasses import dataclass

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


# ---------------------------------------------------------------------------
# Lazy import helper
# ---------------------------------------------------------------------------

def _import_pahm_estimator():
    """Return PAHMEstimatorModel, importing it on first call.

    Keeps the module importable in test environments where pahm_model is
    not on PYTHONPATH.
    """
    # pylint: disable=import-outside-toplevel
    from pahm_estimator import PAHMEstimatorModel  # noqa: PLC0415
    return PAHMEstimatorModel


# ============================================================================
# Module-level threshold constants (NFR-6f)
# ============================================================================

PEARSON_THRESHOLD: float = 0.70
NRMSE_THRESHOLD: float = 0.60


# ============================================================================
# O/L — Abstract wind pattern base (Open/Closed + Liskov)
# ============================================================================

class WindPatternBase(ABC):
    """Abstract base class for synthetic wind torque generators.

    Subclasses implement ``generate``; ``summary`` is provided for free
    and gives callers a human-readable description without extra coupling.

    Design notes
    ------------
    Using an ABC (rather than a Protocol) satisfies Liskov: every subclass
    is substitutable for WindPatternBase.  The ABC also enforces the
    interface at class-definition time rather than at call time, catching
    missing implementations early.
    """

    @property
    @abstractmethod
    def name(self) -> str:
        """Human-readable identifier used in reports and file names."""

    @abstractmethod
    def generate(self, seq_len: int, dt: float) -> np.ndarray:
        """Return a 1-D array of shape ``(seq_len,)`` with tau_w values [rad]."""

    def summary(self) -> str:
        """One-line human-readable description of this pattern.

        Concrete subclasses may override this to add parameter details.
        """
        return f"WindPattern({self.name})"


# ============================================================================
# O — Concrete patterns (subclass to add new ones; never edit evaluator)
# ============================================================================

@dataclass
class StepPattern(WindPatternBase):
    """Constant torque that switches on at ``onset_frac`` of the trajectory.

    Parameters
    ----------
    amplitude:
        Torque magnitude in [rad/s^2] equivalent units.
    onset_frac:
        Fraction of the sequence at which the step turns on (0 to 1).
    """

    amplitude: float = 5.0
    onset_frac: float = 0.25

    @property
    def name(self) -> str:
        """Pattern identifier."""
        return f"step_amp{self.amplitude}"

    def summary(self) -> str:
        """Description including amplitude and onset."""
        return (
            f"Step torque: amplitude={self.amplitude}, "
            f"onset={self.onset_frac * 100:.0f}% of trajectory"
        )

    def generate(self, seq_len: int, dt: float) -> np.ndarray:
        """Generate step wind torque profile.

        Parameters
        ----------
        seq_len:
            Number of time steps.
        dt:
            Time-step duration in seconds (present for interface; unused
            because the step shape depends on fractional position, not time).
        """
        del dt  # step is index-based; dt not used
        onset = int(seq_len * self.onset_frac)
        tau = np.zeros(seq_len)
        tau[onset:] = self.amplitude
        return tau


@dataclass
class RampPattern(WindPatternBase):
    """Linearly increasing torque from 0 to ``amplitude``.

    Parameters
    ----------
    amplitude:
        Final torque value at the last time step.
    """

    amplitude: float = 8.0

    @property
    def name(self) -> str:
        """Pattern identifier."""
        return f"ramp_amp{self.amplitude}"

    def summary(self) -> str:
        """Description including final amplitude."""
        return f"Linear ramp: 0 -> {self.amplitude} over full trajectory"

    def generate(self, seq_len: int, dt: float) -> np.ndarray:
        """Generate ramp wind torque profile.

        Parameters
        ----------
        seq_len:
            Number of time steps.
        dt:
            Time-step duration in seconds (present for interface; ramp is
            defined by index position, not absolute time).
        """
        del dt  # ramp is index-based
        return np.linspace(0.0, self.amplitude, seq_len)


@dataclass
class SinePattern(WindPatternBase):
    """Sinusoidal wind gust with configurable frequency.

    Parameters
    ----------
    amplitude:
        Peak torque magnitude.
    freq_hz:
        Oscillation frequency in Hz.
    """

    amplitude: float = 4.0
    freq_hz: float = 0.1

    @property
    def name(self) -> str:
        """Pattern identifier."""
        return f"sine_amp{self.amplitude}_f{self.freq_hz}Hz"

    def summary(self) -> str:
        """Description including amplitude and frequency."""
        return (
            f"Sinusoidal: amplitude={self.amplitude}, "
            f"frequency={self.freq_hz} Hz"
        )

    def generate(self, seq_len: int, dt: float) -> np.ndarray:
        """Generate sinusoidal wind torque profile.

        Parameters
        ----------
        seq_len:
            Number of time steps.
        dt:
            Time-step duration in seconds (needed to build time axis).
        """
        time = np.arange(seq_len) * dt
        return self.amplitude * np.sin(2 * math.pi * self.freq_hz * time)


@dataclass
class GustPattern(WindPatternBase):
    """Short high-amplitude Gaussian gust centred mid-trajectory.

    Parameters
    ----------
    amplitude:
        Peak torque magnitude.
    width_sec:
        Standard deviation of the Gaussian envelope in seconds.
    """

    amplitude: float = 10.0
    width_sec: float = 2.0

    @property
    def name(self) -> str:
        """Pattern identifier."""
        return f"gust_amp{self.amplitude}_w{self.width_sec}s"

    def summary(self) -> str:
        """Description including amplitude and width."""
        return (
            f"Gaussian gust: peak={self.amplitude}, "
            f"sigma={self.width_sec} s"
        )

    def generate(self, seq_len: int, dt: float) -> np.ndarray:
        """Generate Gaussian gust wind torque profile.

        Parameters
        ----------
        seq_len:
            Number of time steps.
        dt:
            Time-step duration in seconds (needed to build time axis).
        """
        time = np.arange(seq_len) * dt
        centre = time[-1] / 2.0
        return self.amplitude * np.exp(
            -0.5 * ((time - centre) / self.width_sec) ** 2
        )


# ============================================================================
# S — Trajectory configuration value object
# ============================================================================

@dataclass
class TrajectoryConfig:
    """Immutable parameters that define a synthetic trajectory.

    Attributes
    ----------
    seq_len:
        Number of integration steps.
    dt:
        Integration time-step in seconds.
    u_constant:
        Constant normalised PWM control input (0 to 1).
    initial_theta:
        Initial angle in radians.
    initial_theta_dot:
        Initial angular velocity in rad/s.
    """

    seq_len: int = 3000
    dt: float = 0.02
    u_constant: float = 0.45
    initial_theta: float = 0.0
    initial_theta_dot: float = 0.0

    def duration_sec(self) -> float:
        """Return the total duration of the trajectory in seconds."""
        return self.seq_len * self.dt


# ============================================================================
# S — ODE-based trajectory generator (Single Responsibility)
# ============================================================================

class TrajectoryGenerator:
    """Integrates the PAHM ODE with an injected wind torque.

    Uses the same RK4 scheme as ``PAHMFastModel`` so the synthetic data
    is consistent with what the estimator was trained on.

    Parameters
    ----------
    alpha:
        Thrust-to-inertia ratio (physical parameter alpha).
    beta:
        Damping-to-inertia ratio (physical parameter beta).
    gamma:
        Gravity-to-inertia ratio (physical parameter gamma).
    cfg:
        Trajectory configuration (length, dt, control signal).
    """

    def __init__(
        self,
        alpha: float,
        beta: float,
        gamma: float,
        cfg: TrajectoryConfig,
    ) -> None:
        self._alpha = alpha
        self._beta = beta
        self._gamma = gamma
        self._cfg = cfg

    # ------------------------------------------------------------------
    # Public interface
    # ------------------------------------------------------------------

    def generate(self, tau_w: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Integrate the ODE with the given wind torque profile.

        Parameters
        ----------
        tau_w:
            Wind torque array of shape ``(seq_len,)`` [rad equivalent].

        Returns
        -------
        theta : np.ndarray, shape (seq_len,)
            Angle trajectory in radians.
        u_seq : np.ndarray, shape (seq_len, 1)
            Constant control signal used during integration.
        """
        cfg = self._cfg
        theta = np.zeros(cfg.seq_len)
        theta_dot = np.zeros(cfg.seq_len)
        theta[0] = cfg.initial_theta
        theta_dot[0] = cfg.initial_theta_dot
        u_val = cfg.u_constant

        for k in range(cfg.seq_len - 1):
            state = np.array([theta[k], theta_dot[k]])
            next_state = self._rk4_step(state, u_val, float(tau_w[k]), cfg.dt)
            theta[k + 1] = next_state[0]
            theta_dot[k + 1] = next_state[1]

        u_seq = np.full((cfg.seq_len, 1), u_val)
        return theta, u_seq

    def config(self) -> TrajectoryConfig:
        """Return the trajectory configuration used by this generator."""
        return self._cfg

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _ode(
        self,
        state: np.ndarray,
        u_val: float,
        tau_w_val: float,
    ) -> np.ndarray:
        """PAHM ODE: theta'' = alpha*u^2 - beta*theta' - gamma*sin(theta) + tau_w."""
        theta, theta_dot = state
        theta_ddot = (
            self._alpha * u_val ** 2
            - self._beta * theta_dot
            - self._gamma * math.sin(theta)
            + tau_w_val
        )
        return np.array([theta_dot, theta_ddot])

    def _rk4_step(
        self,
        state: np.ndarray,
        u_val: float,
        tau_w_val: float,
        dt_val: float,
    ) -> np.ndarray:
        """Single RK4 integration step."""
        k1 = self._ode(state, u_val, tau_w_val)
        k2 = self._ode(state + 0.5 * dt_val * k1, u_val, tau_w_val)
        k3 = self._ode(state + 0.5 * dt_val * k2, u_val, tau_w_val)
        k4 = self._ode(state + dt_val * k3, u_val, tau_w_val)
        return state + (dt_val / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)


# ============================================================================
# S — Estimator runner (Single Responsibility)
# ============================================================================

class EstimatorRunner:
    """Runs a loaded ``PAHMEstimatorModel`` on a synthetic trajectory.

    Parameters
    ----------
    model:
        Loaded and eval-mode PAHMEstimatorModel.
    device:
        Torch device string (e.g. ``"cpu"`` or ``"cuda"``).
    dt:
        Integration time-step (must match training).
    """

    def __init__(
        self,
        model: torch.nn.Module,
        device: str,
        dt: float,
    ) -> None:
        self._model = model
        self._device = device
        self._dt = dt

    def run(self, theta: np.ndarray, u_seq: np.ndarray) -> np.ndarray:
        """Feed a trajectory through the model and return tau_hat_w.

        Parameters
        ----------
        theta:
            ``(seq_len,)`` observed angle in radians.
        u_seq:
            ``(seq_len, 1)`` control signal.

        Returns
        -------
        np.ndarray of shape ``(seq_len - 1,)``
            Estimated wind torque per integration step.
        """
        seq_len = len(theta)
        u_tensor = (
            torch.tensor(u_seq, dtype=torch.float32)
            .unsqueeze(0)
            .to(self._device)
        )
        initial_state = torch.tensor(
            [[theta[0], 0.0]],
            dtype=torch.float32,
            device=self._device,
        )
        time_tensor = torch.linspace(
            0.0,
            (seq_len - 1) * self._dt,
            seq_len,
            device=self._device,
        )

        with torch.no_grad():
            self._model(time_tensor, u_tensor, initial_state)

        tau_w_hat: np.ndarray = (
            self._model._last_tau_w  # pylint: disable=protected-access
            .squeeze()
            .cpu()
            .numpy()
        )
        return tau_w_hat

    def device(self) -> str:
        """Return the device this runner targets."""
        return self._device


# ============================================================================
# S — Recovery metrics value object and computer
# ============================================================================

@dataclass
class RecoveryMetrics:
    """Scalar quality metrics for one pattern evaluation.

    Attributes
    ----------
    pattern_name:
        Identifier of the wind pattern.
    pearson_r:
        Pearson correlation between tau_w_true and tau_hat_w.
    nrmse:
        RMSE normalised by std(tau_w_true). 0 = perfect; 1 = useless.
    rmse:
        Raw RMSE in the same units as tau_w.
    tau_w_std:
        Standard deviation of the injected signal (sanity check).
    passes:
        True if the recovery is within the project tolerance thresholds.
    """

    pattern_name: str
    pearson_r: float
    nrmse: float
    rmse: float
    tau_w_std: float
    passes: bool

    def as_dict(self) -> dict:
        """Serialise to a plain dictionary (used by JsonReporter)."""
        return {
            "pattern": self.pattern_name,
            "pearson_r": self.pearson_r,
            "nrmse": self.nrmse,
            "rmse": self.rmse,
            "tau_w_std": self.tau_w_std,
            "passes": self.passes,
        }


class MetricsComputer:
    """Computes recovery quality between true and estimated wind torques.

    Parameters
    ----------
    pearson_threshold:
        Minimum Pearson r for a successful recovery (default: 0.70).
    nrmse_threshold:
        Maximum normalised RMSE for a successful recovery (default: 0.60).
    """

    def __init__(
        self,
        pearson_threshold: float = PEARSON_THRESHOLD,
        nrmse_threshold: float = NRMSE_THRESHOLD,
    ) -> None:
        self._pearson_threshold = pearson_threshold
        self._nrmse_threshold = nrmse_threshold

    def compute(
        self,
        pattern_name: str,
        tau_w_true: np.ndarray,
        tau_w_hat: np.ndarray,
    ) -> RecoveryMetrics:
        """Compute all recovery metrics for one (true, estimated) pair.

        Parameters
        ----------
        pattern_name:
            Identifier forwarded to the result object.
        tau_w_true:
            Ground-truth injected torque.
        tau_w_hat:
            Estimator output (may differ in length by 1 step).

        Returns
        -------
        RecoveryMetrics
        """
        min_len = min(len(tau_w_true), len(tau_w_hat))
        true_a = tau_w_true[:min_len]
        hat_a = tau_w_hat[:min_len]

        rmse = float(np.sqrt(np.mean((true_a - hat_a) ** 2)))
        std_true = float(np.std(true_a))
        nrmse = rmse / std_true if std_true > 1e-6 else float("inf")
        pearson_r = self._pearson(true_a, hat_a)

        passes = (
            pearson_r >= self._pearson_threshold
            and nrmse <= self._nrmse_threshold
        )
        return RecoveryMetrics(
            pattern_name=pattern_name,
            pearson_r=round(pearson_r, 4),
            nrmse=round(nrmse, 4),
            rmse=round(rmse, 4),
            tau_w_std=round(std_true, 4),
            passes=passes,
        )

    def thresholds(self) -> dict[str, float]:
        """Return the configured pass/fail thresholds as a dict."""
        return {
            "pearson_r_min": self._pearson_threshold,
            "nrmse_max": self._nrmse_threshold,
        }

    @staticmethod
    def _pearson(arr_a: np.ndarray, arr_b: np.ndarray) -> float:
        """Pearson correlation; returns 0 if either signal is constant."""
        std_a, std_b = float(np.std(arr_a)), float(np.std(arr_b))
        if std_a < 1e-9 or std_b < 1e-9:
            return 0.0
        return float(np.corrcoef(arr_a, arr_b)[0, 1])


# ============================================================================
# I — Reporter interface (Interface Segregation)
# ============================================================================

class Reporter(ABC):
    """Abstract base for result reporters."""

    @abstractmethod
    def report(self, results: list[RecoveryMetrics]) -> None:
        """Output the evaluation results."""

    @abstractmethod
    def supports_format(self) -> str:
        """Return a short string describing the output format."""


class ConsoleReporter(Reporter):
    """Prints a human-readable summary table to stdout."""

    _COLS = 75

    def supports_format(self) -> str:
        """Return format label."""
        return "console"

    def report(self, results: list[RecoveryMetrics]) -> None:
        """Print results table to stdout."""
        passed = sum(1 for r in results if r.passes)
        total = len(results)
        header = (
            f"\n{'Pattern':<30} {'Pearson r':>10} {'NRMSE':>7} "
            f"{'RMSE':>7} {'tau std':>8} {'Pass':>5}"
        )
        print("=" * self._COLS)
        print("Synthetic wind recovery — evaluation report")
        print("=" * self._COLS)
        print(header)
        print("-" * self._COLS)
        for res in results:
            mark = "OK" if res.passes else "FAIL"
            print(
                f"{res.pattern_name:<30} {res.pearson_r:>10.4f} "
                f"{res.nrmse:>7.4f} {res.rmse:>7.4f} "
                f"{res.tau_w_std:>8.4f} {mark:>5}"
            )
        print("-" * self._COLS)
        print(f"Passed: {passed}/{total}")
        print(
            f"Thresholds: Pearson >= {PEARSON_THRESHOLD} "
            f"| NRMSE <= {NRMSE_THRESHOLD}\n"
        )


class JsonReporter(Reporter):
    """Saves results as a JSON file for W&B and downstream consumption."""

    def __init__(self, output_path: str) -> None:
        self._output_path = output_path

    def supports_format(self) -> str:
        """Return format label."""
        return "json"

    def report(self, results: list[RecoveryMetrics]) -> None:
        """Write results to JSON at the configured output path."""
        os.makedirs(os.path.dirname(self._output_path) or ".", exist_ok=True)
        payload = {
            "summary": {
                "total": len(results),
                "passed": sum(1 for r in results if r.passes),
            },
            "thresholds": {
                "pearson_r_min": PEARSON_THRESHOLD,
                "nrmse_max": NRMSE_THRESHOLD,
            },
            "results": [r.as_dict() for r in results],
        }
        with open(self._output_path, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, indent=2)
        print(f"Results saved to {self._output_path}")


class CompositeReporter(Reporter):
    """Delegates to multiple reporters in order (e.g. Console + JSON)."""

    def __init__(self, reporters: list[Reporter]) -> None:
        self._reporters = reporters

    def supports_format(self) -> str:
        """Return comma-separated list of delegate formats."""
        return ", ".join(r.supports_format() for r in self._reporters)

    def report(self, results: list[RecoveryMetrics]) -> None:
        """Delegate to all contained reporters."""
        for rep in self._reporters:
            rep.report(results)


# ============================================================================
# D — Evaluator configuration and orchestrator (Dependency Inversion)
# ============================================================================

@dataclass
class EvaluatorConfig:
    """Groups all collaborators for ``SyntheticEvaluator`` construction.

    Attributes
    ----------
    generator:
        Configured ``TrajectoryGenerator``.
    runner:
        Configured ``EstimatorRunner``.
    metrics_computer:
        ``MetricsComputer`` instance.
    reporter:
        ``Reporter`` that handles output.
    patterns:
        List of ``WindPatternBase`` instances to evaluate.
    """

    generator: TrajectoryGenerator
    runner: EstimatorRunner
    metrics_computer: MetricsComputer
    reporter: Reporter
    patterns: list

    def pattern_names(self) -> list[str]:
        """Return the names of all configured patterns."""
        return [p.name for p in self.patterns]


class SyntheticEvaluator:
    """Coordinates generation, estimation, and metric computation.

    Depends only on ``EvaluatorConfig`` which holds abstract types,
    never on concrete pattern implementations directly.

    Parameters
    ----------
    config:
        ``EvaluatorConfig`` grouping all collaborators.
    """

    def __init__(self, config: EvaluatorConfig) -> None:
        self._generator = config.generator
        self._runner = config.runner
        self._metrics = config.metrics_computer
        self._reporter = config.reporter
        self._patterns = config.patterns

    def evaluate(self) -> list[RecoveryMetrics]:
        """Run evaluation over all patterns and return results list."""
        results: list[RecoveryMetrics] = []
        cfg = self._generator.config()

        for pattern in self._patterns:
            tau_w_true = pattern.generate(cfg.seq_len, cfg.dt)
            theta, u_seq = self._generator.generate(tau_w_true)
            tau_w_hat = self._runner.run(theta, u_seq)
            metrics = self._metrics.compute(pattern.name, tau_w_true, tau_w_hat)
            results.append(metrics)

        self._reporter.report(results)
        return results

    def pattern_count(self) -> int:
        """Return the number of patterns registered in this evaluator."""
        return len(self._patterns)


# ============================================================================
# Checkpoint loader
# ============================================================================

def load_model_from_checkpoint(
    checkpoint_path: str,
    device: str,
    dt: float,
) -> torch.nn.Module:
    """Load a ``PAHMEstimatorModel`` from a training checkpoint.

    Parameters
    ----------
    checkpoint_path:
        Path to ``best_model.pt`` produced by ``train_wind_estimator.py``.
    device:
        Target torch device string.
    dt:
        ODE integration time-step (must match training config).

    Returns
    -------
    torch.nn.Module
        Model in eval mode placed on ``device``.
    """
    model_cls = _import_pahm_estimator()
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    cfg = ckpt.get("config", {})

    model = model_cls(
        dt=dt,
        hidden_size=cfg.get("hidden_size", 64),
        num_layers=cfg.get("num_layers", 1),
        cell_type=cfg.get("cell_type", "GRU"),
        freeze_physics=True,
        use_residual=False,
        device=device,
    )
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    return model


# ============================================================================
# Default pattern suite (NFR-6f coverage)
# ============================================================================

def default_patterns() -> list[WindPatternBase]:
    """Return the standard evaluation suite required by NFR-6f.

    Covers step (sudden gust onset), ramp (gradual build), sine (oscillating
    draught), and Gaussian gust (localised turbulence).
    """
    return [
        StepPattern(amplitude=5.0),
        StepPattern(amplitude=10.0),
        RampPattern(amplitude=8.0),
        SinePattern(amplitude=4.0, freq_hz=0.05),
        SinePattern(amplitude=4.0, freq_hz=0.20),
        GustPattern(amplitude=10.0, width_sec=2.0),
        GustPattern(amplitude=6.0, width_sec=5.0),
    ]


# ============================================================================
# CLI helpers
# ============================================================================

def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Evaluate wind estimator recovery on synthetic data (Issue #19)."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--checkpoint",
        default="results/stage1/checkpoints/best_model.pt",
        help="Path to the trained model checkpoint.",
    )
    parser.add_argument(
        "--config",
        default="configs/stage1_config.json",
        help="Path to stage1_config.json (provides dt and device).",
    )
    parser.add_argument(
        "--output",
        default="results/stage1/synthetic_eval.json",
        help="Path to save the JSON report.",
    )
    parser.add_argument(
        "--seq-len",
        type=int,
        default=3000,
        help="Number of time steps per synthetic trajectory.",
    )
    parser.add_argument(
        "--device",
        default=None,
        help="Override device (cpu or cuda). Defaults to config value.",
    )
    return parser.parse_args()


def _resolve_device(cfg_device: str, override: str | None) -> str:
    """Pick the torch device, respecting the CLI override."""
    if override:
        return override
    if cfg_device == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    return cfg_device


@dataclass
class _BuilderParams:
    """Internal value object grouping parameters for evaluator construction."""

    model: torch.nn.Module
    phys: dict
    device: str
    dt: float
    seq_len: int
    output_path: str


def _build_evaluator(params: _BuilderParams) -> SyntheticEvaluator:
    """Construct the SyntheticEvaluator from its dependencies."""
    traj_cfg = TrajectoryConfig(seq_len=params.seq_len, dt=params.dt)
    generator = TrajectoryGenerator(
        alpha=params.phys["alpha"],
        beta=params.phys["beta"],
        gamma=params.phys["gamma"],
        cfg=traj_cfg,
    )
    runner = EstimatorRunner(
        model=params.model, device=params.device, dt=params.dt
    )
    reporters: list[Reporter] = [ConsoleReporter()]
    if params.output_path:
        reporters.append(JsonReporter(params.output_path))
    evaluator_cfg = EvaluatorConfig(
        generator=generator,
        runner=runner,
        metrics_computer=MetricsComputer(),
        reporter=CompositeReporter(reporters),
        patterns=default_patterns(),
    )
    return SyntheticEvaluator(evaluator_cfg)


# ============================================================================
# Entry point
# ============================================================================

def main() -> None:
    """CLI entry point for synthetic wind recovery evaluation."""
    args = _parse_args()

    with open(args.config, encoding="utf-8") as fh:
        raw_cfg = json.load(fh)

    dt = raw_cfg.get("dt", 0.02)
    device = _resolve_device(raw_cfg.get("device", "auto"), args.device)

    print(f"Loading checkpoint: {args.checkpoint}")
    print(f"Device:             {device}")

    model = load_model_from_checkpoint(args.checkpoint, device, dt)
    # get_physical_parameters() devuelve claves descriptivas ("alpha (gain)",
    # "beta (friction)", "gamma (gravity)"); normalizamos a alpha/beta/gamma para
    # que tanto el print como _build_evaluator las usen sin chocar.
    raw_phys = model.get_physical_parameters()
    phys = {
        letter: next((v for k, v in raw_phys.items() if k.startswith(letter)), float("nan"))
        for letter in ("alpha", "beta", "gamma")
    }
    print(
        f"Physical params — alpha={phys['alpha']:.4f}  "
        f"beta={phys['beta']:.4f}  gamma={phys['gamma']:.4f}"
    )

    evaluator = _build_evaluator(
        _BuilderParams(
            model=model,
            phys=phys,
            device=device,
            dt=dt,
            seq_len=args.seq_len,
            output_path=args.output,
        )
    )
    results = evaluator.evaluate()

    failed = [r for r in results if not r.passes]
    if failed:
        print(
            f"WARNING: {len(failed)} pattern(s) did not pass the recovery "
            "threshold."
        )
        print(
            "  If most fail, lambda_1 is still too high — "
            "re-check training convergence."
        )
        sys.exit(1)

    print("All patterns passed recovery threshold.")


if __name__ == "__main__":
    main()