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
Pure feature-extraction module for τ̂_w(t) windows  (FR-9, E2-02).

All public functions are **pure**: no file I/O, no global state, no random
numbers.  This makes them trivially unit-testable (NFR-6).

Feature catalogue
-----------------
Statistical (12 features):
    mean            Arithmetic mean of the window.
    std             Standard deviation (population).
    min             Minimum value.
    max             Maximum value.
    abs_mean        Mean of the absolute value.
    rms             Root-mean-square (energy proxy).
    energy          Sum of squared values.
    zero_crossings  Number of sign changes (freq. content proxy).
    skewness        Fisher skewness (0 = symmetric).
    kurtosis        Excess kurtosis (0 = Gaussian tails).
    peak_to_peak    max − min (amplitude range).
    iqr             Interquartile range (robust spread).

Spectral (5 features, require sampling frequency fs):
    fft_energy_low      Squared FFT magnitude sum  0 – 1 Hz (slow drift).
    fft_energy_mid      Squared FFT magnitude sum  1 – 5 Hz (gusts).
    fft_energy_high     Squared FFT magnitude sum  5 – fs/2 Hz (turbulence).
    dominant_freq       Frequency with highest FFT magnitude (non-DC).
    spectral_centroid   Magnitude-weighted mean frequency.

Usage example
-------------
    from pahm_model.stage2.features import compute_feature_matrix, standardize

    X, starts = compute_feature_matrix(
        tau_w, window_size=100, hop_size=25,
        fs=50.0, feature_names=ALL_FEATURES,
    )
    X_scaled, mean_, std_ = standardize(X)
"""

 
from __future__ import annotations
 
import numpy as np
 
# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------
 
#: All available feature names in canonical order.
STATISTICAL_FEATURES: tuple = (
    "mean", "std", "min", "max",
    "abs_mean", "rms", "energy", "zero_crossings",
    "skewness", "kurtosis", "peak_to_peak", "iqr",
)
 
SPECTRAL_FEATURES: tuple = (
    "fft_energy_low",
    "fft_energy_mid",
    "fft_energy_high",
    "dominant_freq",
    "spectral_centroid",
)
 
ALL_FEATURES: tuple = STATISTICAL_FEATURES + SPECTRAL_FEATURES
 
 
# ---------------------------------------------------------------------------
# Window slicing
# ---------------------------------------------------------------------------
 
def extract_windows(
    signal: np.ndarray,
    window_size: int,
    hop_size: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Slice a 1-D signal into overlapping fixed-size windows.
 
    Parameters
    ----------
    signal      : (T,) float array
    window_size : samples per window (>= 2)
    hop_size    : step between consecutive window starts (>= 1)
 
    Returns
    -------
    windows       : (N_windows, window_size) float32 array
    start_indices : (N_windows,) int64 array
    """
    if window_size < 2:
        raise ValueError(f"window_size must be >= 2, got {window_size}")
    if hop_size < 1:
        raise ValueError(f"hop_size must be >= 1, got {hop_size}")
 
    n_signal = len(signal)
    starts   = np.arange(0, n_signal - window_size + 1, hop_size, dtype=np.int64)
 
    if len(starts) == 0:
        empty = np.empty((0, window_size), dtype=np.float32)
        return empty, np.empty(0, dtype=np.int64)
 
    windows = np.stack(
        [signal[s: s + window_size] for s in starts]
    ).astype(np.float32)
    return windows, starts
 
 
# ---------------------------------------------------------------------------
# Per-window feature computation
# ---------------------------------------------------------------------------
 
def compute_features(
    window: np.ndarray,
    feature_names: tuple | list,
    fs: float = 50.0,
) -> np.ndarray:
    """Compute a feature vector for one window.
 
    Parameters
    ----------
    window       : (W,) float array
    feature_names: ordered list of feature names to compute
    fs           : sampling frequency [Hz] (needed for spectral features)
 
    Returns
    -------
    np.ndarray  shape (len(feature_names),)  float32
    """
    feats = np.empty(len(feature_names), dtype=np.float32)
    for i, name in enumerate(feature_names):
        feats[i] = _DISPATCH[name](window, fs)
    return feats
 
 
def compute_feature_matrix(
    signal: np.ndarray,
    window_size: int,
    hop_size: int,
    fs: float,
    feature_names: tuple | list,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute the full feature matrix for one signal.
 
    Parameters
    ----------
    signal        : (T,) float array
    window_size   : samples per window
    hop_size      : hop between windows
    fs            : sampling frequency [Hz]
    feature_names : feature names to extract (see ALL_FEATURES)
 
    Returns
    -------
    X       : (N_windows, n_features) float32 — feature matrix
    starts  : (N_windows,) int64 — window start sample indices
    """
    windows, starts = extract_windows(signal, window_size, hop_size)
    if len(windows) == 0:
        n_feat = len(feature_names)
        return np.empty((0, n_feat), dtype=np.float32), starts
 
    rows = [compute_features(w, feature_names, fs) for w in windows]
    return np.vstack(rows).astype(np.float32), starts
 
 
# ---------------------------------------------------------------------------
# Scaler (pure — returns parameters, does not mutate input)
# ---------------------------------------------------------------------------
 
def standardize(
    x_mat: np.ndarray,
    eps: float = 1e-8,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Z-score standardise a feature matrix column-wise.
 
    Compute mean and std on *this* matrix only (typically the training split).
    Use ``apply_scaler`` to transform val/test splits with the same params.
 
    Parameters
    ----------
    x_mat : (N, F) float array
    eps   : small constant to avoid division by zero
 
    Returns
    -------
    x_scaled : (N, F) float32 — standardised matrix
    mean_    : (F,) float32  — per-feature mean
    std_     : (F,) float32  — per-feature std (>= eps)
    """
    mean_ = x_mat.mean(axis=0).astype(np.float32)
    std_  = x_mat.std(axis=0).astype(np.float32)
    std_  = np.where(std_ < eps, eps, std_)
    x_scaled = ((x_mat - mean_) / std_).astype(np.float32)
    return x_scaled, mean_, std_
 
 
def apply_scaler(
    x_mat: np.ndarray,
    mean_: np.ndarray,
    std_: np.ndarray,
) -> np.ndarray:
    """Apply a pre-computed scaler to a feature matrix.
 
    Parameters
    ----------
    x_mat  : (N, F) float array
    mean_  : (F,) — from ``standardize``
    std_   : (F,) — from ``standardize``
 
    Returns
    -------
    (N, F) float32 — standardised matrix
    """
    return ((x_mat - mean_) / std_).astype(np.float32)
 
 
# ---------------------------------------------------------------------------
# Feature implementations (private)
# ---------------------------------------------------------------------------
# Each function signature is (window: np.ndarray, fs: float) -> float.
# Statistical features ignore fs; spectral features use it.
 
def _stat_mean(w: np.ndarray, _fs: float) -> float:
    return float(np.mean(w))
 
 
def _stat_std(w: np.ndarray, _fs: float) -> float:
    return float(np.std(w))
 
 
def _stat_min(w: np.ndarray, _fs: float) -> float:
    return float(np.min(w))
 
 
def _stat_max(w: np.ndarray, _fs: float) -> float:
    return float(np.max(w))
 
 
def _stat_abs_mean(w: np.ndarray, _fs: float) -> float:
    return float(np.mean(np.abs(w)))
 
 
def _stat_rms(w: np.ndarray, _fs: float) -> float:
    return float(np.sqrt(np.mean(w ** 2)))
 
 
def _stat_energy(w: np.ndarray, _fs: float) -> float:
    return float(np.sum(w ** 2))
 
 
def _stat_zero_crossings(w: np.ndarray, _fs: float) -> float:
    return float(np.sum(np.diff(np.sign(w)) != 0))
 
 
def _stat_skewness(w: np.ndarray, _fs: float) -> float:
    """Fisher skewness: E[(x-mu)^3] / sigma^3.  Returns 0 if sigma < 1e-8."""
    mu, sigma = np.mean(w), np.std(w)
    if sigma < 1e-8:
        return 0.0
    return float(np.mean(((w - mu) / sigma) ** 3))
 
 
def _stat_kurtosis(w: np.ndarray, _fs: float) -> float:
    """Excess kurtosis: E[(x-mu)^4]/sigma^4 - 3.  Returns 0 if sigma < 1e-8."""
    mu, sigma = np.mean(w), np.std(w)
    if sigma < 1e-8:
        return 0.0
    return float(np.mean(((w - mu) / sigma) ** 4) - 3.0)
 
 
def _stat_peak_to_peak(w: np.ndarray, _fs: float) -> float:
    return float(np.max(w) - np.min(w))
 
 
def _stat_iqr(w: np.ndarray, _fs: float) -> float:
    return float(np.percentile(w, 75) - np.percentile(w, 25))
 
 
# ── Spectral helpers ─────────────────────────────────────────────────────────
 
def _rfft_magnitude(w: np.ndarray, fs: float) -> tuple[np.ndarray, np.ndarray]:
    """Return (freqs_hz, fft_magnitude) for a real-valued window."""
    mag   = np.abs(np.fft.rfft(w.astype(np.float64)))
    freqs = np.fft.rfftfreq(len(w), d=1.0 / fs)
    return freqs, mag
 
 
def _spec_energy_low(w: np.ndarray, fs: float) -> float:
    """Squared FFT energy in  0 – 1 Hz  (slow drift / bias)."""
    freqs, mag = _rfft_magnitude(w, fs)
    mask = freqs < 1.0
    return float(np.sum(mag[mask] ** 2))
 
 
def _spec_energy_mid(w: np.ndarray, fs: float) -> float:
    """Squared FFT energy in  1 – 5 Hz  (gust-rate fluctuations)."""
    freqs, mag = _rfft_magnitude(w, fs)
    mask = (freqs >= 1.0) & (freqs < 5.0)
    return float(np.sum(mag[mask] ** 2))
 
 
def _spec_energy_high(w: np.ndarray, fs: float) -> float:
    """Squared FFT energy in  5 – fs/2 Hz  (turbulence / noise)."""
    freqs, mag = _rfft_magnitude(w, fs)
    mask = freqs >= 5.0
    return float(np.sum(mag[mask] ** 2))
 
 
def _spec_dominant_freq(w: np.ndarray, fs: float) -> float:
    """Frequency with the highest FFT magnitude, excluding DC (0 Hz)."""
    freqs, mag = _rfft_magnitude(w, fs)
    non_dc = mag[1:] if len(mag) > 1 else mag
    idx    = int(np.argmax(non_dc))
    return float(freqs[idx + 1])
 
 
def _spec_centroid(w: np.ndarray, fs: float) -> float:
    """Magnitude-weighted mean frequency (spectral centroid) in Hz."""
    freqs, mag = _rfft_magnitude(w, fs)
    total = np.sum(mag)
    if total < 1e-12:
        return 0.0
    return float(np.sum(freqs * mag) / total)
 
 
# ---------------------------------------------------------------------------
# Dispatch table  (name -> callable)
# ---------------------------------------------------------------------------
 
_DISPATCH: dict = {
    "mean":             _stat_mean,
    "std":              _stat_std,
    "min":              _stat_min,
    "max":              _stat_max,
    "abs_mean":         _stat_abs_mean,
    "rms":              _stat_rms,
    "energy":           _stat_energy,
    "zero_crossings":   _stat_zero_crossings,
    "skewness":         _stat_skewness,
    "kurtosis":         _stat_kurtosis,
    "peak_to_peak":     _stat_peak_to_peak,
    "iqr":              _stat_iqr,
    "fft_energy_low":   _spec_energy_low,
    "fft_energy_mid":   _spec_energy_mid,
    "fft_energy_high":  _spec_energy_high,
    "dominant_freq":    _spec_dominant_freq,
    "spectral_centroid": _spec_centroid,
}
 
 
def available_features() -> tuple:
    """Return names of all registered features in canonical order."""
    return ALL_FEATURES