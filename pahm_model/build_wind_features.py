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
E2-02: Sliding-window feature extraction from tau_w(t) signals  (FR-9).

Converts variable-length wind-torque time series into fixed-size feature
vectors suitable for unsupervised models (GMM in E2-04, VAE in E2-05).

Two output datasets are produced:

real_features.npz
    Features extracted from the WindEstimator output on real trajectories.
    No ground-truth labels.  Used to train/fit the unsupervised model.

synthetic_features.npz
    Features extracted from ground-truth tau_w in synthetic trajectories.
    Includes pattern labels (calm=0, gust=1, sustained=2, turbulent=3).
    Used for ARI/NMI validation in E2-06.

Usage
-----
    python pahm_model/build_wind_features.py
    python pahm_model/build_wind_features.py --config configs/stage2_config.json -v

Output
------
    data/wind_features/real_features.npz
    data/wind_features/synthetic_features.npz
    data/wind_features/summary.json
"""

from __future__ import annotations
 
import argparse
import json
import logging
import sys
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Optional
 
import numpy as np
import pandas as pd
 
# pylint: disable=wrong-import-position
from stage2.features import (  # noqa: E402
    compute_feature_matrix,
    standardize,
    ALL_FEATURES,
)
 
# ── project root on sys.path ─────────────────────────────────────────────────
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
_MODULE_DIR   = Path(__file__).resolve().parent   # pahm_model/
sys.path.insert(0, str(_PROJECT_ROOT))
sys.path.insert(0, str(_MODULE_DIR))              # makes stage2 importable
 
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("E2-02")
 
_DEFAULT_CONFIG: str = "configs/stage2_config.json"
_PATTERN_NAMES: tuple = ("calm", "gust", "sustained", "turbulent")
_PATTERN_TO_INT: dict = {p: i for i, p in enumerate(_PATTERN_NAMES)}
 
 
# =============================================================================
# S — FeatureConfig: single responsibility = hold feature-extraction params
# =============================================================================
 
 
class FeatureConfig:  # pylint: disable=too-few-public-methods
    """Holds all parameters for the windowing and feature-extraction pipeline.
 
    All values are read from the JSON config file (NFR-1).
    """
 
    def __init__(self, cfg_path: str) -> None:
        path = Path(cfg_path)
        if not path.exists():
            raise FileNotFoundError(f"Config not found: {cfg_path}")
 
        with open(path, encoding="utf-8") as fh:
            full: dict = json.load(fh)
 
        if "stage2" not in full:
            raise KeyError("Key 'stage2' missing in config.")
 
        s2 = full["stage2"]
        fe = s2.get("feature_extraction", {})
        out = s2["output"]
 
        self.window_size: int = int(fe.get("window_size", 100))
        self.hop_size: int = int(fe.get("hop_size", 25))
        self.fs: float = float(fe.get("fs", 50.0))          # sampling frequency [Hz]
        self.feature_names: list = list(fe.get("features", _DEFAULT_FEATURES))
 
        self.wind_signals_dir: Path = Path(s2["output"]["wind_signals_dir"])
        self.synthetic_dir: Path = Path(
            s2.get("data", {}).get("synthetic_dir",
                                   "data/stage1_synthetic")
        )
        self.output_dir: Path = Path(out["features_dir"])
        self.seed: int = int(s2.get("seed", 42))
 
    def __repr__(self) -> str:
        return (
            f"FeatureConfig(window={self.window_size}, "
            f"hop={self.hop_size}, "
            f"n_features={len(self.feature_names)})"
        )
 
 
_DEFAULT_FEATURES = list(ALL_FEATURES)  # 12 statistical + 5 spectral = 17 total
 
 
# =============================================================================
# S — WindowExtractor: only knows how to slice a signal into windows
# =============================================================================
 
 
class WindowExtractor:  # pylint: disable=too-few-public-methods
    """Slices a 1-D signal into overlapping fixed-size windows.
 
    Parameters
    ----------
    window_size : int
        Number of samples per window.
    hop_size : int
        Step between consecutive window starts (< window_size => overlap).
    """
 
    def __init__(self, window_size: int, hop_size: int) -> None:
        if window_size < 2:
            raise ValueError(f"window_size must be >= 2, got {window_size}")
        if hop_size < 1:
            raise ValueError(f"hop_size must be >= 1, got {hop_size}")
        self.window_size = window_size
        self.hop_size = hop_size
 
    def extract(self, signal: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Slice signal into windows.
 
        Parameters
        ----------
        signal : np.ndarray  shape (T,)
 
        Returns
        -------
        windows : np.ndarray  shape (N_windows, window_size)
        start_indices : np.ndarray  shape (N_windows,)  int64
        """
        n = len(signal)
        starts = np.arange(0, n - self.window_size + 1, self.hop_size, dtype=np.int64)
        if len(starts) == 0:
            return np.empty((0, self.window_size), dtype=np.float32), starts
        windows = np.stack(
            [signal[s: s + self.window_size] for s in starts]
        ).astype(np.float32)
        return windows, starts
 
    def __repr__(self) -> str:
        return f"WindowExtractor(window={self.window_size}, hop={self.hop_size})"
 
 
# =============================================================================
# S — FeatureComputer: single responsibility = compute features from a window
# =============================================================================
 
 
class FeatureComputer:
    """Computes a fixed feature vector from a 1-D signal window.
 
    All feature functions are pure, stateless static methods.
    New features can be registered without modifying callers (OCP).
    """
 
    _REGISTRY: dict = {}
 
    @classmethod
    def register(cls, name: str):
        """Decorator to register a feature function by name."""
        def decorator(func):
            cls._REGISTRY[name] = func
            return func
        return decorator
 
    def compute(self, window: np.ndarray, names: list) -> np.ndarray:
        """Return a feature vector for the given window and feature names.
 
        Parameters
        ----------
        window : np.ndarray  shape (W,)
        names  : list of str  — ordered list of feature names to compute
 
        Returns
        -------
        np.ndarray  shape (len(names),)  float32
        """
        feats = np.empty(len(names), dtype=np.float32)
        for i, name in enumerate(names):
            if name not in self._REGISTRY:
                raise KeyError(
                    f"Unknown feature '{name}'. "
                    f"Registered: {sorted(self._REGISTRY)}"
                )
            feats[i] = float(self._REGISTRY[name](window))
        return feats
 
    def __repr__(self) -> str:
        return f"FeatureComputer(registered={sorted(self._REGISTRY)})"
 
 
# ── Feature implementations (registered via decorator) ───────────────────────
 
@FeatureComputer.register("mean")
def _feat_mean(w: np.ndarray) -> float:
    return float(np.mean(w))
 
 
@FeatureComputer.register("std")
def _feat_std(w: np.ndarray) -> float:
    return float(np.std(w))
 
 
@FeatureComputer.register("min")
def _feat_min(w: np.ndarray) -> float:
    return float(np.min(w))
 
 
@FeatureComputer.register("max")
def _feat_max(w: np.ndarray) -> float:
    return float(np.max(w))
 
 
@FeatureComputer.register("abs_mean")
def _feat_abs_mean(w: np.ndarray) -> float:
    return float(np.mean(np.abs(w)))
 
 
@FeatureComputer.register("rms")
def _feat_rms(w: np.ndarray) -> float:
    return float(np.sqrt(np.mean(w ** 2)))
 
 
@FeatureComputer.register("energy")
def _feat_energy(w: np.ndarray) -> float:
    return float(np.sum(w ** 2))
 
 
@FeatureComputer.register("zero_crossings")
def _feat_zero_crossings(w: np.ndarray) -> float:
    return float(np.sum(np.diff(np.sign(w)) != 0))
 
 
@FeatureComputer.register("skewness")
def _feat_skewness(w: np.ndarray) -> float:
    """Fisher skewness: E[(x-mu)^3] / sigma^3.  Returns 0 if sigma < 1e-8."""
    mu = np.mean(w)
    sigma = np.std(w)
    if sigma < 1e-8:
        return 0.0
    return float(np.mean(((w - mu) / sigma) ** 3))
 
 
@FeatureComputer.register("kurtosis")
def _feat_kurtosis(w: np.ndarray) -> float:
    """Excess kurtosis: E[(x-mu)^4]/sigma^4 - 3.  Returns 0 if sigma < 1e-8."""
    mu = np.mean(w)
    sigma = np.std(w)
    if sigma < 1e-8:
        return 0.0
    return float(np.mean(((w - mu) / sigma) ** 4) - 3.0)
 
 
@FeatureComputer.register("peak_to_peak")
def _feat_peak_to_peak(w: np.ndarray) -> float:
    return float(np.max(w) - np.min(w))
 
 
@FeatureComputer.register("iqr")
def _feat_iqr(w: np.ndarray) -> float:
    return float(np.percentile(w, 75) - np.percentile(w, 25))
 
 
# =============================================================================
# O/L/I — SignalSource: abstract source of (signal, metadata) tuples
#          Concrete sources are interchangeable (LSP) and add behaviour (OCP)
# =============================================================================
 
 
class SignalSource(ABC):  # pylint: disable=too-few-public-methods
    """Abstract source of tau_w signals and optional metadata.
 
    Implementing classes provide signals from different origins
    (real trajectories or synthetic CSVs) without changing consumers (OCP).
    All subclasses are substitutable for this base (LSP).
    """
 
    @abstractmethod
    def signals(self) -> list[dict]:
        """Return a list of signal dicts, each containing at minimum:
 
        - "name"    (str)       source identifier
        - "tau_w"   (np.ndarray shape (T,))  wind torque signal
        - "time"    (np.ndarray shape (T,))  time vector [s]
 
        Optional keys (present in synthetic sources only):
        - "label"   (int)       pattern integer label
        """
 
 
class RealSignalSource(SignalSource):
    """Loads estimated tau_w signals from E2-01 .npz files."""
 
    def __init__(self, wind_signals_dir: Path) -> None:
        self._dir = wind_signals_dir
 
    def signals(self) -> list[dict]:
        npz_files = sorted(self._dir.glob("*.npz"))
        if not npz_files:
            raise FileNotFoundError(f"No .npz files in {self._dir}")
        result = []
        for path in npz_files:
            data = np.load(path, allow_pickle=True)
            result.append({
                "name":  path.stem,
                "tau_w": data["tau_w"].astype(np.float32),
                "time":  data["time"].astype(np.float32),
            })
        logger.info("RealSignalSource: loaded %d trajectories", len(result))
        return result
 
    def __repr__(self) -> str:
        return f"RealSignalSource(dir={self._dir})"
 
 
class SyntheticSignalSource(SignalSource):
    """Loads ground-truth tau_w signals from synthetic CSV files.
 
    Synthetic CSVs have columns: time, pwm, angle_deg, tau_w.
    Pattern labels are read from the accompanying metadata.json.
    """
 
    _TAU_W_COL = 3
    _TIME_COL = 0
 
    def __init__(self, synthetic_dir: Path) -> None:
        self._dir = synthetic_dir
 
    def signals(self) -> list[dict]:
        meta_path = self._dir / "metadata.json"
        if not meta_path.exists():
            logger.warning(
                "Synthetic metadata not found: %s. "
                "Run generate_synthetic_wind.py first.",
                meta_path,
            )
            return []
 
        with open(meta_path, encoding="utf-8") as fh:
            meta = json.load(fh)
 
        result = []
        for entry in meta.get("files", []):
            csv_path = self._dir / entry["csv"]
            if not csv_path.exists():
                logger.warning("Synthetic CSV not found: %s", csv_path)
                continue
            arr = pd.read_csv(csv_path, header=0).values.astype(np.float32)
            result.append({
                "name":  Path(entry["csv"]).stem,
                "tau_w": arr[:, self._TAU_W_COL],
                "time":  arr[:, self._TIME_COL],
                "label": int(_PATTERN_TO_INT[entry["pattern"]]),
            })
 
        logger.info("SyntheticSignalSource: loaded %d trajectories", len(result))
        return result
 
    def __repr__(self) -> str:
        return f"SyntheticSignalSource(dir={self._dir})"
 
 
# =============================================================================
# S — FeatureDatasetSaver: only knows how to persist feature matrices
# =============================================================================
 
 
class FeatureDatasetSaver:  # pylint: disable=too-few-public-methods
    """Saves feature matrices and a human-readable summary to disk."""
 
    def __init__(self, output_dir: Path) -> None:
        self._out = output_dir
        self._out.mkdir(parents=True, exist_ok=True)
 
    def save(  # pylint: disable=too-many-arguments,too-many-positional-arguments
        self,
        filename: str,
        features: np.ndarray,
        traj_ids: np.ndarray,
        window_starts: np.ndarray,
        traj_names: list,
        feature_names: list,
        extra: Optional[dict] = None,
    ) -> Path:
        """Save one feature dataset as a compressed .npz archive.
 
        Parameters
        ----------
        filename : str       e.g. 'real_features.npz'
        features : (N, F)    feature matrix
        traj_ids : (N,)      trajectory index per window
        window_starts : (N,) window start index per window
        traj_names : list    name of each trajectory (indexed by traj_ids)
        feature_names : list name of each feature column
        extra : dict         additional arrays to store (e.g. labels)
        """
        path = self._out / filename
        save_kwargs: dict = {
            "features":      features,
            "traj_ids":      traj_ids,
            "window_starts": window_starts,
            "traj_names":    np.array(traj_names),
            "feature_names": np.array(feature_names),
        }
        if extra:
            save_kwargs.update(extra)
        np.savez_compressed(path, **save_kwargs)
        logger.info("Saved %s  shape=%s → %s", filename, features.shape, path)
        return path
 
    def save_summary(self, summary: dict) -> Path:
        """Write summary.json."""
        path = self._out / "summary.json"
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(summary, fh, indent=2, ensure_ascii=False)
        return path
 
    def __repr__(self) -> str:
        return f"FeatureDatasetSaver(output_dir={self._out})"
 
 
# =============================================================================
# S + D — FeatureDatasetBuilder: orchestration only (DIP via injection)
# =============================================================================
 
 
class FeatureDatasetBuilder:
    """Orchestrates the E2-02 feature-extraction pipeline.
 
    Depends on injected collaborators (DIP).
    Each collaborator has a single well-defined responsibility (SRP).
    """
 
    def __init__(
        self,
        config: FeatureConfig,
        extractor: WindowExtractor,
        computer: FeatureComputer,
        saver: FeatureDatasetSaver,
    ) -> None:
        self._cfg = config
        self._extractor = extractor
        self._computer = computer
        self._saver = saver
 
    def build_from_source(  # pylint: disable=too-many-locals
        self,
        source: SignalSource,
        filename: str,
        has_labels: bool = False,
    ) -> dict:
        """Extract features from all signals in a source and save the dataset.
 
        Parameters
        ----------
        source      : SignalSource subclass (injected — DIP)
        filename    : output .npz filename
        has_labels  : True for synthetic sources (includes label array)
 
        Returns
        -------
        dict — per-trajectory statistics
        """
        raw_signals = source.signals()
        if not raw_signals:
            logger.warning("Source %r returned no signals. Skipping.", source)
            return {}
 
        all_features: list = []
        all_traj_ids: list = []
        all_starts: list = []
        all_labels: list = []
        traj_names: list = []
        stats: dict = {}
 
        for traj_idx, sig in enumerate(raw_signals):
            feat_mat, starts = compute_feature_matrix(
                sig["tau_w"],
                window_size=self._cfg.window_size,
                hop_size=self._cfg.hop_size,
                fs=self._cfg.fs,
                feature_names=self._cfg.feature_names,
            )
            if len(feat_mat) == 0:
                logger.warning("Trajectory '%s' too short to extract windows.", sig["name"])
                continue
 
            all_features.append(feat_mat)
            all_traj_ids.extend([traj_idx] * len(starts))
            all_starts.extend(starts.tolist())
            traj_names.append(sig["name"])
 
            if has_labels and "label" in sig:
                all_labels.extend([sig["label"]] * len(starts))
 
            stats[sig["name"]] = {
                "n_windows": int(len(starts)),
                "tau_w_std": round(float(sig["tau_w"].std()), 4),
            }
            if "label" in sig:
                stats[sig["name"]]["pattern"] = _PATTERN_NAMES[sig["label"]]
 
        if not all_features:
            logger.error("No windows extracted from source %r.", source)
            return {}
 
        features = np.vstack(all_features).astype(np.float32)
        traj_ids = np.array(all_traj_ids, dtype=np.int32)
        win_starts = np.array(all_starts, dtype=np.int32)
 
        extra: dict = {}
        if has_labels and all_labels:
            extra["labels"] = np.array(all_labels, dtype=np.int32)
            extra["label_names"] = np.array(_PATTERN_NAMES)
        _, scaler_mean, scaler_std = standardize(features)
        extra["scaler_mean"] = scaler_mean
        extra["scaler_std"]  = scaler_std
 
        self._saver.save(
            filename, features, traj_ids, win_starts,
            traj_names, self._cfg.feature_names, extra,
        )
        logger.info(
            "%s: %d trajectories -> %d windows x %d features",
            filename, len(traj_names), len(features), features.shape[1],
        )
        return stats
 
    def run(self, verbose: bool = False) -> dict:  # pylint: disable=unused-argument
        """Run the full E2-02 pipeline: real + synthetic datasets."""
        logger.info("E2-02 · Build wind feature datasets")
        logger.info("Config: %r", self._cfg)
        logger.info("Extractor: %r", self._extractor)
 
        real_source = RealSignalSource(self._cfg.wind_signals_dir)
        syn_source = SyntheticSignalSource(self._cfg.synthetic_dir)
 
        real_stats = self.build_from_source(real_source, "real_features.npz", has_labels=False)
        syn_stats = self.build_from_source(syn_source, "synthetic_features.npz", has_labels=True)
 
        summary = {
            "window_size":  self._cfg.window_size,
            "hop_size":     self._cfg.hop_size,
            "feature_names": self._cfg.feature_names,
            "real":      real_stats,
            "synthetic": syn_stats,
        }
        summary_path = self._saver.save_summary(summary)
        logger.info("Summary → %s", summary_path)
        logger.info("E2-02 complete. Outputs in %s", self._cfg.output_dir)
        return summary
 
 
# =============================================================================
# Composition root
# =============================================================================
 
 
def _build_pipeline(cfg_path: str) -> FeatureDatasetBuilder:
    """Assemble the pipeline by injecting all collaborators (DIP)."""
    config = FeatureConfig(cfg_path)
    return FeatureDatasetBuilder(
        config=config,
        extractor=WindowExtractor(config.window_size, config.hop_size),
        computer=FeatureComputer(),
        saver=FeatureDatasetSaver(config.output_dir),
    )
 
 
def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="E2-02: Build wind feature datasets from tau_w signals (FR-9)",
    )
    parser.add_argument(
        "--config",
        default=_DEFAULT_CONFIG,
        help=f"Stage-2 config JSON (default: {_DEFAULT_CONFIG})",
    )
    parser.add_argument(
        "--verbose", "-v",
        action="store_true",
        help="Enable verbose logging",
    )
    return parser.parse_args()
 
 
def main() -> None:
    """Entry point for E2-02."""
    args = _parse_args()
    if args.verbose:
        logging.getLogger().setLevel(logging.DEBUG)
    pipeline = _build_pipeline(args.config)
    pipeline.run(verbose=args.verbose)
 
 
if __name__ == "__main__":
    main()