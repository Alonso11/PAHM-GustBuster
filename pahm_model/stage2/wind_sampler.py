#!/usr/bin/env python3
# Copyright (C) 2024-2026 Team GLMPV
# EL5857 Aprendizaje Automático — Proyecto 2 · Etapa 2
"""
=============================================================================
Autores: Equipo py2-glmpv
         (Bajo la dirección del Prof. Pablo Alvarado Moya)
Curso: EL 5857 Aprendizaje Automático — I Semestre 2026

Auditoría de IA: Generado con asistencia de Claude (Anthropic), revisión manual
de los autores.
=============================================================================
Perturbation sampler — the *consumer* of the Stage-2 representation (E2-07).

The course statement requires the learned representation to feed at least one
downstream consumer (FR-11). This module is that consumer: a generative
sampler that draws **wind regimes** from the fitted GMM over τ̂_w feature
vectors (E2-04) and synthesises realistic, temporally-smooth ``τ_w(t)`` time
series to perturb the Stage-3 RL controller.

Design (SOLID)
--------------
Two responsibilities are split into two collaborating classes so neither is
forced to change for the other's reasons (SRP), and so either can be replaced
without touching the other (OCP / DIP):

  * ``WindPerturbationSampler`` — *what regime*. Draws a component and a
    feature vector from the representation, un-standardises it and reads three
    interpretable targets (bias, amplitude, dominant frequency). It depends on
    two abstractions, both duck-typed: a ``gmm`` exposing ``sample(n)`` and a
    ``synthesizer`` exposing ``synthesize(...)``.
  * ``OUWaveformSynthesizer`` — *what waveform*. Turns those targets into a
    smooth segment with a discrete Ornstein-Uhlenbeck / AR(1) process. Any
    object with the same ``synthesize`` signature (e.g. a VAE decoder) can be
    injected instead.

Why GMM features → OU synthesis
-------------------------------
E2-06 reports the VAE as the best representation by ARI. This sampler keeps a
GMM-based consumer as a functional baseline because the fitted GMM exposes a
direct, stable ``sample`` contract over feature vectors. The interface remains
strategy-based, so a VAE decoder can replace the GMM source later without
changing the Stage-3 consumer contract.

The GMM (and the VAE) live in **feature space**: a draw yields a 17-D summary
of a ~2 s window of τ̂_w (mean, std, dominant frequency, band energies, …), not
a signal. To obtain a usable disturbance we read the three low-variance,
physically interpretable targets — bias (``mean``), amplitude (``std``) and
time scale (``dominant_freq``) — and let the OU process reconstruct a smooth
waveform that honours them. AR(1) correlates successive samples, so the output
looks like real gusts rather than white noise (E2-07 "temporally smooth"
criterion).

Coupling to Stage 3 (gym_wrapper)
---------------------------------
``WindProcess`` (the analytic generator used by the RL env) returns a
normalised magnitude ``mag ∈ [0, 1]`` that the env scales by
``max_wind_torque``; this sampler is a **drop-in, data-driven alternative**:

  * Replay mode: pre-generate ``tau = sampler.sample(n, length)`` and feed each
    row as the per-step exogenous torque during an episode.
  * Online mode: convert to the env's contract with
    ``to_wind_magnitude(tau, max_wind_torque)`` → ``mag ∈ [0, 1]`` (the sign /
    direction is carried by the env's ``phi``).

All randomness flows through a single injected ``numpy`` Generator (NFR-4):
same seed ⇒ same perturbations.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

# Default names of the interpretable targets the sampler reads from a feature
# vector. They are *defaults*, overridable in the constructor, so the sampler
# does not break if the feature catalogue is renamed or reordered.
DEFAULT_BIAS_FEATURE = "mean"
DEFAULT_AMP_FEATURE = "std"
DEFAULT_FREQ_FEATURE = "dominant_freq"


# =============================================================================
# S — OUWaveformSynthesizer: single responsibility = waveform synthesis
# =============================================================================

class OUWaveformSynthesizer:
    """Synthesise a smooth ``τ_w`` segment from (bias, amplitude, freq) targets.

    Discrete Ornstein-Uhlenbeck / AR(1):
    ``x_t = a · x_{t-1} + e_t`` with ``a = exp(-dt / tau_c)``, correlation time
    ``tau_c = 1 / (2π · f)`` tied to the regime's dominant frequency, and the
    innovation variance chosen so the stationary std equals the target
    amplitude. The constant bias is added last.

    All clamps are constructor parameters (no magic numbers in the body), so the
    physical guardrails are explicit and tunable.

    Parameters
    ----------
    fs               : sampling frequency [Hz] (dt = 1/fs).
    min_freq_hz      : lower clamp for the dominant frequency [Hz].
    nyquist_fraction : upper clamp as a fraction of Nyquist (fs/2).
    amp_floor        : minimum amplitude (std) to keep the process non-degenerate.
    """

    def __init__(
        self,
        fs: float,
        min_freq_hz: float = 0.05,
        nyquist_fraction: float = 0.98,
        amp_floor: float = 1e-4,
    ) -> None:
        if fs <= 0:
            raise ValueError(f"fs must be > 0, got {fs}")
        self.fs = float(fs)
        self.dt = 1.0 / float(fs)
        self.min_freq_hz = float(min_freq_hz)
        self.max_freq_hz = float(nyquist_fraction) * 0.5 * float(fs)
        self.amp_floor = float(amp_floor)

    def synthesize(
        self,
        length: int,
        bias: float,
        amp: float,
        freq: float,
        rng: np.random.Generator,
    ) -> np.ndarray:
        """Return a ``(length,)`` float32 smooth segment for one regime."""
        amp = max(abs(amp), self.amp_floor)
        f = float(np.clip(freq, self.min_freq_hz, self.max_freq_hz))
        tau_c = 1.0 / (2.0 * np.pi * f)
        a = float(np.exp(-self.dt / tau_c))             # AR(1) coeff in (0, 1)
        sigma_e = amp * np.sqrt(max(1.0 - a * a, 1e-8))  # ⇒ stationary std = amp

        x = np.empty(length, dtype=np.float64)
        x[0] = rng.normal(0.0, amp)                     # start at steady state
        noise = rng.normal(0.0, sigma_e, size=length)
        for t in range(1, length):
            x[t] = a * x[t - 1] + noise[t]
        return (x + bias).astype(np.float32)


# =============================================================================
# S — WindPerturbationSampler: single responsibility = regime sampling
# =============================================================================

class WindPerturbationSampler:
    """Generative ``τ_w(t)`` sampler driven by the Stage-2 GMM (E2-07).

    Parameters
    ----------
    gmm
        Fitted representation exposing ``sample(n) -> (features, components)``
        — e.g. ``GMMWindModel`` (E2-04) or any object with the same contract
        (keeps the sampler testable without sklearn).
    scaler_mean, scaler_std
        Per-feature z-score parameters used to fit ``gmm``, shape ``(F,)``.
    feature_names
        Ordered feature names matching the GMM/scaler columns.
    fs
        Sampling frequency of τ_w in Hz (default 50 ⇒ dt = 0.02 s). Sourced from
        ``stage2_config.feature_extraction.fs``.
    seed
        Seed for the internal RNG (NFR-4).
    synthesizer
        Waveform strategy (DIP). Defaults to ``OUWaveformSynthesizer(fs)``.
    bias_feature, amp_feature, freq_feature
        Names of the interpretable targets to read from each sampled vector.
    """

    def __init__(
        self,
        gmm,
        scaler_mean: np.ndarray,
        scaler_std: np.ndarray,
        feature_names,
        fs: float = 50.0,
        seed: int = 42,
        synthesizer: OUWaveformSynthesizer | None = None,
        bias_feature: str = DEFAULT_BIAS_FEATURE,
        amp_feature: str = DEFAULT_AMP_FEATURE,
        freq_feature: str = DEFAULT_FREQ_FEATURE,
    ) -> None:
        self._gmm = gmm
        self._mean = np.asarray(scaler_mean, dtype=np.float64).ravel()
        self._std = np.asarray(scaler_std, dtype=np.float64).ravel()
        self._names = [str(n) for n in feature_names]
        self.fs = float(fs)
        self.dt = 1.0 / float(fs)
        self._rng = np.random.default_rng(seed)
        self._synth = synthesizer if synthesizer is not None else OUWaveformSynthesizer(fs)

        if not (len(self._mean) == len(self._std) == len(self._names)):
            raise ValueError(
                "scaler_mean, scaler_std and feature_names must have equal length."
            )
        # Resolve the role → column index map; fail loudly if a target is absent.
        self._idx = {}
        for role, name in (
            ("bias", bias_feature),
            ("amp", amp_feature),
            ("freq", freq_feature),
        ):
            if name not in self._names:
                raise ValueError(
                    f"{role} feature {name!r} not in feature_names {self._names}"
                )
            self._idx[role] = self._names.index(name)

    # ── Constructors ──────────────────────────────────────────────────────────

    @classmethod
    def from_artifacts(
        cls,
        gmm_path: str | Path,
        scaler_path: str | Path,
        fs: float = 50.0,
        seed: int = 42,
        synthesizer: OUWaveformSynthesizer | None = None,
    ) -> WindPerturbationSampler:
        """Build a sampler from the on-disk Stage-2 artifacts.

        Parameters
        ----------
        gmm_path    : pickled ``GMMWindModel`` (e.g. results/stage2/gmm/gmm_k4.pkl).
        scaler_path : scaler ``.npz`` with ``scaler_mean``, ``scaler_std`` and
                      ``feature_names`` (results/stage2/gmm/scaler.npz).
        """
        try:
            from pahm_model import stage2 as stage2_pkg
            from pahm_model.stage2 import gmm_model
        except ModuleNotFoundError:  # pragma: no cover - direct script fallback
            import stage2 as stage2_pkg
            from stage2 import gmm_model
        sys.modules.setdefault("stage2", stage2_pkg)
        sys.modules.setdefault("stage2.gmm_model", gmm_model)

        gmm = gmm_model.GMMWindModel.load(Path(gmm_path))
        sc = np.load(Path(scaler_path), allow_pickle=True)
        return cls(
            gmm=gmm,
            scaler_mean=sc["scaler_mean"],
            scaler_std=sc["scaler_std"],
            feature_names=list(sc["feature_names"]),
            fs=fs,
            seed=seed,
            synthesizer=synthesizer,
        )

    # ── Sampling ──────────────────────────────────────────────────────────────

    def sample(
        self,
        n: int,
        length: int,
        return_labels: bool = False,
    ):
        """Draw ``n`` smooth ``τ_w(t)`` sequences of ``length`` samples each.

        One regime (GMM component) is drawn per sequence, so each sequence is a
        coherent gust of a single type — mirroring the labelled synthetic
        trajectories (one pattern per file).

        Parameters
        ----------
        n             : number of sequences.
        length        : samples per sequence (duration = length · dt seconds).
        return_labels : if True, also return the originating component index.

        Returns
        -------
        tau : (n, length) float32 — exogenous wind torque in τ̂_w units.
        labels : (n,) int32 — only if ``return_labels`` (GMM component per row).
        """
        if n < 1 or length < 1:
            raise ValueError(f"n and length must be >= 1, got n={n}, length={length}")

        # Draw an advancing seed from the sampler's RNG so successive calls
        # sample *different* GMM components. The GMM's own random_state is
        # fixed (for fit-reproducibility per NFR-4); overriding per-call with
        # a seed drawn from self._rng keeps the stream reproducible for a
        # given sampler seed while ensuring regime diversity across episodes.
        gmm_seed = int(self._rng.integers(0, 2**31 - 1))
        feats, comps = self._gmm.sample(n, random_state=gmm_seed)
        real = np.asarray(feats, dtype=np.float64) * self._std + self._mean

        tau = np.empty((n, length), dtype=np.float32)
        for i in range(n):
            tau[i] = self._synth.synthesize(
                length,
                bias=float(real[i, self._idx["bias"]]),
                amp=float(real[i, self._idx["amp"]]),
                freq=float(real[i, self._idx["freq"]]),
                rng=self._rng,
            )

        if return_labels:
            return tau, np.asarray(comps, dtype=np.int32).ravel()
        return tau

    def __repr__(self) -> str:
        return (
            f"WindPerturbationSampler(K={getattr(self._gmm, 'n_components', '?')}, "
            f"fs={self.fs:g}Hz, F={len(self._names)})"
        )


# =============================================================================
# Stage-3 coupling helper (free function — no shared state, ISP)
# =============================================================================

def to_wind_magnitude(tau: np.ndarray, max_wind_torque: float) -> np.ndarray:
    """Map a τ_w series to the env's normalised magnitude ``mag ∈ [0, 1]``.

    Matches the ``WindProcess`` contract (gym_wrapper): the RL env scales
    ``mag`` by ``max_wind_torque`` and applies the angular coupling. The sign of
    ``τ_w`` is conveyed by the env's direction ``phi``; this returns the
    saturated magnitude only.
    """
    if max_wind_torque <= 0:
        raise ValueError("max_wind_torque must be > 0.")
    return np.clip(np.abs(tau) / float(max_wind_torque), 0.0, 1.0)


# =============================================================================
# Demo (E2-07): sampled τ_w vs real τ̂_w  —  python -m stage2.wind_sampler
# =============================================================================

def _demo() -> None:  # pragma: no cover - thin plotting wrapper
    import glob

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    root = Path(__file__).resolve().parents[2]          # repo root
    gmm_path = root / "results/stage2/gmm/gmm_k4.pkl"
    scaler_path = root / "results/stage2/gmm/scaler.npz"
    out_dir = root / "results/stage2/figures"
    out_dir.mkdir(parents=True, exist_ok=True)

    sampler = WindPerturbationSampler.from_artifacts(gmm_path, scaler_path, seed=0)
    tau, labels = sampler.sample(n=4, length=400, return_labels=True)

    real_files = sorted(glob.glob(str(root / "results/stage2/synthetic_labeled/*.npz")))
    real = [np.load(f)["tau_w"] for f in real_files[:4]]

    t = np.arange(tau.shape[1]) * sampler.dt
    fig, axes = plt.subplots(2, 1, figsize=(10, 6), sharex=True)
    for i in range(tau.shape[0]):
        axes[0].plot(t, tau[i], lw=1.0, label=f"comp {labels[i]}")
    axes[0].set_title("Muestras τ_w(t) del WindPerturbationSampler (desde GMM K=4)")
    axes[0].set_ylabel("τ_w [unid. τ̂_w]")
    axes[0].legend(fontsize=8)
    axes[0].grid(alpha=.3)
    for i, r in enumerate(real):
        axes[1].plot(np.arange(len(r)) * sampler.dt, r, lw=1.0,
                     label=Path(real_files[i]).stem)
    axes[1].set_title("τ̂_w(t) reales (sintéticos etiquetados, referencia)")
    axes[1].set_xlabel("t [s]")
    axes[1].set_ylabel("τ̂_w")
    axes[1].legend(fontsize=8)
    axes[1].grid(alpha=.3)
    fig.tight_layout()
    out = out_dir / "wind_sampler_demo.png"
    fig.savefig(out, dpi=110)
    print(f"✅ Demo guardada en {out}")
    print(f"   muestras: shape={tau.shape}, rango=[{tau.min():.2f},{tau.max():.2f}], "
          f"std≈{tau.std():.2f}; componentes={labels.tolist()}")


if __name__ == "__main__":  # pragma: no cover
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # expose stage2
    _demo()
