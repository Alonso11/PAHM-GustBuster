#!/usr/bin/env python3
# Copyright (C) 2024-2026 Team GLMPV
# EL5857 Aprendizaje Automático — Proyecto 2 · Etapa 2
"""
=============================================================================
Autores: David Leiton 
         (Bajo la dirección del Prof. Pablo Alvarado Moya)
Curso: EL 5857 Aprendizaje Automático — I Semestre 2026

Auditoría de IA: Generado con asistencia de Claude (Anthropic) revisión manual de los autores.
=============================================================================
Pure GMM model for wind-perturbation representation  (FR-9, E2-04).

This module exposes a single class ``GMMWindModel`` that wraps
sklearn's GaussianMixture with a stable, reusable interface consumed by:

* E2-06 (validation)  — ``predict`` for ARI/NMI computation.
* E2-07 (sampler)     — ``sample`` to generate realistic perturbations.
* train_gmm.py        — ``fit``, ``bic``, ``aic`` for model selection.

All methods are pure (no logging, no file I/O except ``save``/``load``).
This makes the class trivially unit-testable (NFR-6).
"""

from __future__ import annotations
 
import pickle
from pathlib import Path
from typing import Optional
 
import numpy as np
from sklearn.mixture import GaussianMixture
 
 
# =============================================================================
# S  — GMMWindModel: single responsibility = GMM fitting and inference
# =============================================================================
 
 
class GMMWindModel:
    """Gaussian Mixture Model over wind-torque feature vectors.
 
    Wraps sklearn's GaussianMixture with a stable interface that is
    independent of the sklearn API version (OCP via delegation).
 
    Parameters
    ----------
    n_components    : number of Gaussian components (K).
    covariance_type : one of 'full', 'tied', 'diag', 'spherical'.
    n_init          : number of EM restarts (best result is kept).
    random_state    : seed for reproducibility (NFR-4).
    max_iter        : maximum EM iterations.
    """
 
    def __init__(
        self,
        n_components: int,
        covariance_type: str = "full",
        n_init: int = 5,
        random_state: int = 42,
        max_iter: int = 300,
    ) -> None:
        self.n_components    = n_components
        self.covariance_type = covariance_type
        self.n_init          = n_init
        self.random_state    = random_state
        self.max_iter        = max_iter
 
        self._gmm: Optional[GaussianMixture] = None
 
    # ── Fitting ───────────────────────────────────────────────────────────────
 
    def fit(self, x_mat: np.ndarray) -> "GMMWindModel":
        """Fit the GMM to a feature matrix using the EM algorithm.
 
        Parameters
        ----------
        x_mat : (N, F) float array — feature matrix (z-scored).
 
        Returns
        -------
        self  — enables chaining: ``model.fit(X).predict(X)``.
        """
        self._gmm = GaussianMixture(
            n_components    = self.n_components,
            covariance_type = self.covariance_type,
            n_init          = self.n_init,
            random_state    = self.random_state,
            max_iter        = self.max_iter,
        )
        self._gmm.fit(x_mat)
        return self
 
    # ── Inference ─────────────────────────────────────────────────────────────
 
    def predict(self, x_mat: np.ndarray) -> np.ndarray:
        """Assign each sample to its most probable component.
 
        Parameters
        ----------
        x_mat : (N, F) float array
 
        Returns
        -------
        np.ndarray  (N,) int — component index in [0, K-1].
        """
        self._require_fitted()
        return self._gmm.predict(x_mat)
 
    def predict_proba(self, x_mat: np.ndarray) -> np.ndarray:
        """Return soft component responsibilities.
 
        Parameters
        ----------
        x_mat : (N, F) float array
 
        Returns
        -------
        np.ndarray  (N, K) float — posterior probability per component.
        """
        self._require_fitted()
        return self._gmm.predict_proba(x_mat)
 
    def score_samples(self, x_mat: np.ndarray) -> np.ndarray:
        """Return per-sample log-likelihood under the fitted GMM.
 
        Parameters
        ----------
        x_mat : (N, F) float array
 
        Returns
        -------
        np.ndarray  (N,) float — log p(x_i).
        """
        self._require_fitted()
        return self._gmm.score_samples(x_mat)
 
    # ── Sampling ──────────────────────────────────────────────────────────────
 
    def sample(
        self,
        n_samples: int,
        random_state: Optional[int] = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Draw samples from the fitted GMM.
 
        Used by E2-07 (perturbation sampler) to generate realistic
        wind-feature vectors for RL training (FR-11).
 
        Parameters
        ----------
        n_samples    : number of samples to draw.
        random_state : optional seed override for this call.
 
        Returns
        -------
        samples    : (n_samples, F) float array — feature vectors.
        components : (n_samples,) int array   — originating component.
        """
        self._require_fitted()
        rng = random_state if random_state is not None else self.random_state
        # sklearn's GaussianMixture.sample() reads self._gmm.random_state
        # fresh on every call (via check_random_state). The seed MUST be set
        # before sampling, not after — otherwise this call uses whatever
        # random_state was left over from fit() / a previous sample() call,
        # and the override only takes effect starting from the *next* call.
        # We also restore the original value afterwards so calling sample()
        # never leaves a permanent side effect on the fitted model.
        original_random_state = self._gmm.random_state
        self._gmm.random_state = rng
        try:
            samples, components = self._gmm.sample(n_samples)
        finally:
            self._gmm.random_state = original_random_state
        return samples.astype(np.float32), components.astype(np.int32)
 
    # ── Model-selection criteria ──────────────────────────────────────────────
 
    def bic(self, x_mat: np.ndarray) -> float:
        """Bayesian Information Criterion on x_mat.
 
        BIC = -2 * log(L) + p * log(n).
        Lower is better.  BIC penalises complexity more than AIC.
        """
        self._require_fitted()
        return float(self._gmm.bic(x_mat))
 
    def aic(self, x_mat: np.ndarray) -> float:
        """Akaike Information Criterion on x_mat.
 
        AIC = -2 * log(L) + 2 * p.
        Lower is better.  Less conservative than BIC.
        """
        self._require_fitted()
        return float(self._gmm.aic(x_mat))
 
    def log_likelihood(self, x_mat: np.ndarray) -> float:
        """Mean per-sample log-likelihood on x_mat."""
        self._require_fitted()
        return float(self._gmm.score(x_mat))
 
    # ── Persistence ───────────────────────────────────────────────────────────
 
    def save(self, path: Path) -> Path:
        """Serialise the fitted model to disk using pickle.
 
        Parameters
        ----------
        path : destination file (e.g. results/stage2/gmm/gmm_k4.pkl).
 
        Returns
        -------
        Path — the saved file path.
        """
        self._require_fitted()
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as fhd:
            pickle.dump(self, fhd, protocol=pickle.HIGHEST_PROTOCOL)
        return path
 
    @classmethod
    def load(cls, path: Path) -> "GMMWindModel":
        """Deserialise a model previously saved with ``save``.
 
        Parameters
        ----------
        path : path to the .pkl file.
 
        Returns
        -------
        GMMWindModel — ready for ``predict`` and ``sample``.
        """
        with open(Path(path), "rb") as fhd:
            model = pickle.load(fhd)
        if not isinstance(model, cls):
            raise TypeError(
                f"Loaded object is {type(model).__name__}, expected {cls.__name__}."
            )
        return model
 
    # ── Properties ────────────────────────────────────────────────────────────
 
    @property
    def is_fitted(self) -> bool:
        """True if the model has been fitted."""
        return self._gmm is not None and hasattr(self._gmm, "means_")
 
    @property
    def weights(self) -> np.ndarray:
        """Component mixing weights π_k  shape (K,)."""
        self._require_fitted()
        return self._gmm.weights_.copy()
 
    @property
    def means(self) -> np.ndarray:
        """Component means μ_k  shape (K, F)."""
        self._require_fitted()
        return self._gmm.means_.copy()
 
    @property
    def converged(self) -> bool:
        """True if the EM algorithm converged."""
        self._require_fitted()
        return bool(self._gmm.converged_)
 
    # ── Helpers ───────────────────────────────────────────────────────────────
 
    def _require_fitted(self) -> None:
        if not self.is_fitted:
            raise RuntimeError(
                "GMMWindModel is not fitted. Call fit(X) first."
            )
 
    def __repr__(self) -> str:
        status = "fitted" if self.is_fitted else "unfitted"
        return (
            f"GMMWindModel("
            f"K={self.n_components}, "
            f"cov={self.covariance_type}, "
            f"n_init={self.n_init}, "
            f"status={status})"
        )
 
 
# =============================================================================
# S  — BICSweep: single responsibility = sweep K and collect criteria
# =============================================================================
 
 
class BICSweep:
    """Sweeps a range of n_components and records BIC and AIC for each.
 
    Separating the sweep logic from GMMWindModel keeps both classes
    focused on a single responsibility (SRP) and makes the sweep
    independently testable.
 
    Parameters
    ----------
    n_range         : iterable of K values to evaluate.
    covariance_type : passed to GMMWindModel.
    n_init          : passed to GMMWindModel.
    random_state    : seed for reproducibility.
    """
 
    def __init__(
        self,
        n_range: tuple | list | range,
        covariance_type: str = "full",
        n_init:          int = 5,
        random_state:    int = 42,
    ) -> None:
        self.n_range         = list(n_range)
        self.covariance_type = covariance_type
        self.n_init          = n_init
        self.random_state    = random_state
 
        self._results: list[dict] = []
 
    def run(self, x_mat: np.ndarray) -> "BICSweep":
        """Fit one GMM per K value and record BIC, AIC, log-likelihood.
 
        Parameters
        ----------
        x_mat : (N, F) float array — z-scored feature matrix.
 
        Returns
        -------
        self — enables chaining.
        """
        self._results = []
        for k_val in self.n_range:
            model = GMMWindModel(
                n_components    = k_val,
                covariance_type = self.covariance_type,
                n_init          = self.n_init,
                random_state    = self.random_state,
            ).fit(x_mat)
            self._results.append({
                "k":          k_val,
                "bic":        model.bic(x_mat),
                "aic":        model.aic(x_mat),
                "log_lik":    model.log_likelihood(x_mat),
                "converged":  model.converged,
            })
        return self
 
    def optimal_k(self, criterion: str = "bic") -> int:
        """Return K with the lowest BIC (or AIC).
 
        Parameters
        ----------
        criterion : 'bic' (default) or 'aic'.
 
        Returns
        -------
        int — optimal number of components.
        """
        self._require_run()
        values = [r[criterion] for r in self._results]
        idx    = int(np.argmin(values))
        return int(self._results[idx]["k"])
 
    def results_as_dict(self) -> list[dict]:
        """Return a list of per-K result dicts (k, bic, aic, log_lik)."""
        self._require_run()
        return list(self._results)
 
    def elbow_k(self, threshold_pct: float = 0.15) -> int:
        """Return K at the ΔBIC elbow — where marginal improvement drops sharply.
 
        The elbow is defined as the first K where ΔBIC falls below
        ``threshold_pct`` of the total BIC range (BIC_max - BIC_min).
        This detects the point of diminishing returns without requiring
        an absolute minimum, which may lie outside the tested range.
 
        Parameters
        ----------
        threshold_pct : fraction of total BIC range below which ΔBIC
                        is considered negligible.  Default 0.15 (15 %).
 
        Returns
        -------
        int — K at the elbow, or the last K if no elbow is detected.
        """
        self._require_run()
        bics       = [r["bic"] for r in self._results]
        k_vals     = [r["k"]   for r in self._results]
        total_range = abs(bics[-1] - bics[0])
        threshold   = threshold_pct * total_range
 
        for i in range(1, len(bics)):
            delta = abs(bics[i] - bics[i - 1])
            if delta < threshold:
                return int(k_vals[i])
        return int(k_vals[-1])
 
    def delta_bic(self) -> list[dict]:
        """Return list of marginal BIC improvements between consecutive K values.
 
        Returns
        -------
        list of {k_from, k_to, delta_bic, pct_of_range} dicts.
        """
        self._require_run()
        bics  = [r["bic"] for r in self._results]
        k_vals = [r["k"]  for r in self._results]
        total_range = abs(bics[-1] - bics[0]) or 1.0
        return [
            {
                "k_from":       k_vals[i - 1],
                "k_to":         k_vals[i],
                "delta_bic":    round(abs(bics[i] - bics[i - 1]), 2),
                "pct_of_range": round(abs(bics[i] - bics[i - 1]) / total_range * 100, 1),
            }
            for i in range(1, len(bics))
        ]
 
    def _require_run(self) -> None:
        if not self._results:
            raise RuntimeError("BICSweep has not been run yet. Call run(X) first.")
 
    def __repr__(self) -> str:
        return (
            f"BICSweep(n_range={self.n_range}, "
            f"cov={self.covariance_type}, "
            f"n_init={self.n_init})"
        )
 