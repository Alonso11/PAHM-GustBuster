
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
E2-01: Extract tau_w(t) for all CSV trajectories (FR-8).

Loads the Stage-1 WindEstimator checkpoint and runs every CSV trajectory
through the recurrent estimator to produce wind-torque signals tau_w(t).

Usage
-----
    python pahm_model/extract_wind_signals.py
    python pahm_model/extract_wind_signals.py --config config/stage2_config.json -v

Output per trajectory  (data/wind_signals/<stem>.npz)
------------------------------------------------------
    tau_w      (T,)  estimated wind torque  [N m]
    theta      (T,)  pendulum angle         [rad]
    theta_dot  (T,)  angular velocity       [rad/s]
    u          (T,)  PWM control input      [0-1]
    time       (T,)  time vector            [s]
    filename   ()    source CSV filename

Summary  (data/wind_signals/summary.json)
-----------------------------------------
    Per-trajectory stats: samples, duration, min/max/std/abs_mean of tau_w.
"""

from __future__ import annotations
 
import argparse
import json
import logging
import sys
import time as time_module
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Optional
 
import numpy as np
import pandas as pd
import torch
 
# ── project root on sys.path ─────────────────────────────────────────────────
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_PROJECT_ROOT))
 
# pylint: disable=wrong-import-position
from pahm_model.wind_estimator import WindEstimator  # noqa: E402
 
# ── module logger ─────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("E2-01")
 
# ── constants ─────────────────────────────────────────────────────────────────
_DEG2RAD: float = float(np.pi / 180.0)
_MIN_DT: float = 1e-6
_DEFAULT_CONFIG: str = "configs/stage2_config.json"
 
 
# =============================================================================
# S  - Single Responsibility: one class per concern
# =============================================================================
 
 
class ExtractionConfig:  # pylint: disable=too-many-instance-attributes,too-few-public-methods
    """Parses and validates Stage-2 configuration from a JSON file.
 
    Single responsibility: be the authoritative source of config values.
    All calibratable parameters are read exclusively from JSON (NFR-1).
    Config containers legitimately need more than 7 attributes.
    """
 
    def __init__(self, cfg_path: str) -> None:
        path = Path(cfg_path)
        if not path.exists():
            raise FileNotFoundError(f"Config file not found: {cfg_path}")
 
        with open(path, encoding="utf-8") as fh:
            full: dict = json.load(fh)
 
        self._validate_keys(full)
        stage2 = full["stage2"]
        data_s = stage2["data"]
        ckpt_s = stage2["checkpoint"]
        out_s = stage2["output"]
        we_s = stage2.get("wind_estimator", {})
 
        self.data_dir: Path = Path(data_s["data_dir"])
        self.time_col: int = int(data_s.get("time_col", 0))
        self.pwm_col: int = int(data_s.get("pwm_col", 2))
        self.angle_col: int = int(data_s.get("angle_col", 3))
        self.angle_unit: str = str(data_s.get("angle_unit", "degrees"))
        self.dt_fallback: float = float(data_s.get("dt_fallback", 0.02))
 
        self.stage1_ckpt: Path = Path(ckpt_s["stage1_path"])
        self.output_dir: Path = Path(out_s["wind_signals_dir"])
 
        self.we_hidden_size: int = int(we_s.get("hidden_size", 64))
        self.we_num_layers: int = int(we_s.get("num_layers", 1))
        self.we_cell_type: str = str(we_s.get("cell_type", "GRU"))
 
    def __repr__(self) -> str:
        return (
            f"ExtractionConfig(data_dir={self.data_dir}, "
            f"output_dir={self.output_dir})"
        )
 
    @staticmethod
    def _validate_keys(cfg: dict) -> None:
        if "stage2" not in cfg:
            raise KeyError(
                "Key 'stage2' missing. "
                "Ensure config/stage2_config.json has the correct structure."
            )
 
 
# =============================================================================
# S  - TrajectoryLoader: only knows how to read one CSV
# =============================================================================
 
 
class TrajectoryLoader:
    """Loads a single CSV trajectory and converts it to SI units.
 
    Responsibilities
    ----------------
    - Read raw CSV columns (time, PWM, angle).
    - Build a consistent time vector (handles index-based time columns).
    - Convert angle to radians.
    - Estimate angular velocity via central differences.
    """
 
    def __init__(self, config: ExtractionConfig) -> None:
        self._cfg = config
 
    def __repr__(self) -> str:
        return f"TrajectoryLoader(data_dir={self._cfg.data_dir})"
 
    def load(self, csv_path: Path) -> dict:
        """Load one CSV and return a dict of float32 numpy arrays.
 
        Returns
        -------
        dict with keys: time [s], u [0-1], theta [rad], theta_dot [rad/s]
        """
        arr = pd.read_csv(csv_path, header=0).values.astype(np.float64)
 
        t_raw = arr[:, self._cfg.time_col]
        u_raw = arr[:, self._cfg.pwm_col]
        angle_raw = arr[:, self._cfg.angle_col]
 
        time_vec = self._build_time_vector(t_raw)
        theta = self._to_radians(angle_raw)
        theta_dot = np.gradient(theta, time_vec)
 
        return {
            "time": time_vec.astype(np.float32),
            "u": u_raw.astype(np.float32),
            "theta": theta.astype(np.float32),
            "theta_dot": theta_dot.astype(np.float32),
        }
 
    def _build_time_vector(self, t_raw: np.ndarray) -> np.ndarray:
        """Return time in seconds; reconstructs from dt_fallback if needed."""
        if len(t_raw) < 2:
            return np.array([0.0])
        median_step = float(np.median(np.diff(t_raw)))
        if median_step > 0.5 or median_step <= _MIN_DT:
            return np.arange(len(t_raw), dtype=np.float64) * self._cfg.dt_fallback
        return t_raw.copy()
 
    def _to_radians(self, angle_raw: np.ndarray) -> np.ndarray:
        """Convert angle to radians according to config unit setting."""
        if self._cfg.angle_unit.lower() == "degrees":
            return angle_raw * _DEG2RAD
        return angle_raw.copy()
 
 
# =============================================================================
# O  - Open/Closed: extend checkpoint formats via new handlers, no modification
# I  - Interface Segregation: handler interface is minimal (2 methods)
# L  - Liskov: all concrete handlers are fully interchangeable
# =============================================================================
 
 
class CheckpointFormatHandler(ABC):
    """Abstract handler for one checkpoint serialisation format.
 
    New formats are supported by subclassing without modifying
    existing handlers (OCP).  All concrete handlers are substitutable
    for this base (LSP).
    """
 
    @abstractmethod
    def can_handle(self, ckpt: dict) -> bool:
        """Return True if this handler recognises the checkpoint layout."""
 
    @abstractmethod
    def extract(self, ckpt: dict) -> tuple[dict, Optional[dict]]:
        """Return (wind_estimator_state_dict, arch_config_or_None)."""
 
 
class ExplicitKeyHandler(CheckpointFormatHandler):
    """Format A: state_dict under an explicit top-level key.
 
    Example::
 
        {"wind_estimator_state_dict": {...}, "epoch": 42}
    """
 
    _CANDIDATE_KEYS = (
        "wind_estimator_state_dict",
        "estimator_state_dict",
        "wind_estimator",
        "estimator",
    )
 
    def can_handle(self, ckpt: dict) -> bool:
        return any(
            self._valid_state_dict(ckpt.get(k)) for k in self._CANDIDATE_KEYS
        )
 
    def extract(self, ckpt: dict) -> tuple[dict, Optional[dict]]:
        for key in self._CANDIDATE_KEYS:
            candidate = ckpt.get(key)
            if self._valid_state_dict(candidate):
                arch = ckpt.get("wind_estimator_config") or ckpt.get("estimator_config")
                logger.info("[Format A] Weights under key '%s'", key)
                return candidate, arch
        raise ValueError("ExplicitKeyHandler: no matching key found")
 
    @staticmethod
    def _valid_state_dict(value: object) -> bool:
        if not isinstance(value, dict):
            return False
        return any(isinstance(v, torch.Tensor) for v in value.values())
 
 
class NestedModelHandler(CheckpointFormatHandler):
    """Format B: WindEstimator nested under a model wrapper.
 
    Example::
 
        {"model": {"wind_estimator": {...}}}
    """
 
    _OUTER_KEYS = ("model", "models")
    _INNER_KEYS = ("wind_estimator", "estimator")
 
    def can_handle(self, ckpt: dict) -> bool:
        return any(
            outer in ckpt
            and isinstance(ckpt[outer], dict)
            and any(inner in ckpt[outer] for inner in self._INNER_KEYS)
            for outer in self._OUTER_KEYS
        )
 
    def extract(self, ckpt: dict) -> tuple[dict, Optional[dict]]:
        for outer in self._OUTER_KEYS:
            inner_dict = ckpt.get(outer, {})
            if not isinstance(inner_dict, dict):
                continue
            for inner in self._INNER_KEYS:
                if inner in inner_dict:
                    logger.info("[Format B] Weights under '%s.%s'", outer, inner)
                    return inner_dict[inner], None
        raise ValueError("NestedModelHandler: no valid nested key found")
 
 
class PrefixedStateDictHandler(CheckpointFormatHandler):
    """Format C: combined state_dict with a WindEstimator prefix.
 
    Example::
 
        {"state_dict": {"wind_estimator.rnn.weight_ih_l0": ...}}
    """
 
    _PREFIXES = ("wind_estimator.", "estimator.")
 
    def can_handle(self, ckpt: dict) -> bool:
        flat = ckpt.get("state_dict")
        if not isinstance(flat, dict):
            return False
        return any(any(k.startswith(p) for k in flat) for p in self._PREFIXES)
 
    def extract(self, ckpt: dict) -> tuple[dict, Optional[dict]]:
        flat = ckpt["state_dict"]
        for prefix in self._PREFIXES:
            stripped = {k[len(prefix):]: v for k, v in flat.items() if k.startswith(prefix)}
            if stripped:
                logger.info("[Format C] Weights extracted with prefix '%s'", prefix)
                return stripped, None
        raise ValueError("PrefixedStateDictHandler: no prefix matched")
 
 
class FlatStateDictHandler(CheckpointFormatHandler):
    """Format D: 'state_dict' is directly the WindEstimator.
 
    Example::
 
        {"state_dict": {"rnn.weight_ih_l0": ..., "output_proj.weight": ...}}
    """
 
    _RNN_PREFIXES = ("rnn.", "output_proj.")
 
    def can_handle(self, ckpt: dict) -> bool:
        flat = ckpt.get("state_dict")
        if not isinstance(flat, dict):
            return False
        return any(k.startswith(self._RNN_PREFIXES) for k in flat)
 
    def extract(self, ckpt: dict) -> tuple[dict, Optional[dict]]:
        logger.info("[Format D] 'state_dict' is directly the WindEstimator")
        return ckpt["state_dict"], None
 
 
# =============================================================================
 
class ModelStateDictHandler(CheckpointFormatHandler):
    """Format E: standard PyTorch training checkpoint with 'model_state_dict'.
 
    This is the canonical format produced by most training loops::
 
        {
            "epoch": 42,
            "model_state_dict": {"wind_estimator.rnn.weight_ih_l0": ..., ...},
            "optimizer_state_dict": ...,
            "config": {...}
        }
 
    Architecture config is read from the nested ``config`` key when present.
    """
 
    _PREFIXES = ("wind_estimator.", "estimator.")
    _RNN_PREFIXES = ("rnn.", "output_proj.")
 
    def can_handle(self, ckpt: dict) -> bool:
        return "model_state_dict" in ckpt and isinstance(
            ckpt["model_state_dict"], dict
        )
 
    def extract(self, ckpt: dict) -> tuple[dict, Optional[dict]]:
        flat = ckpt["model_state_dict"]
        arch = self._arch_from_config(ckpt.get("config"))
 
        # Try prefixed sub-model keys first
        for prefix in self._PREFIXES:
            stripped = {
                k[len(prefix):]: v
                for k, v in flat.items()
                if k.startswith(prefix)
            }
            if stripped:
                logger.info(
                    "[Format E] Weights from 'model_state_dict' prefix '%s'", prefix
                )
                return stripped, arch
 
        # Fallback: model_state_dict IS the WindEstimator (flat RNN keys)
        if any(k.startswith(self._RNN_PREFIXES) for k in flat):
            logger.info("[Format E] 'model_state_dict' is directly the WindEstimator")
            return flat, arch
 
        sample = list(flat.keys())[:8]
        raise ValueError(
            f"ModelStateDictHandler: no WindEstimator weights found.\n"
            f"Key sample: {sample}\n"
            "Expected prefix 'wind_estimator.' or flat RNN keys."
        )
 
    @staticmethod
    def _arch_from_config(config_val: object) -> Optional[dict]:
        """Extract wind_estimator arch dict from checkpoint config if present."""
        if not isinstance(config_val, dict):
            return None
        # Support both flat and nested config layouts
        for key in ("wind_estimator", "wind_estimator_config", "estimator"):
            if key in config_val and isinstance(config_val[key], dict):
                return config_val[key]
        return None
 
 
# D  - CheckpointLoader depends on CheckpointFormatHandler abstraction (DIP)
# =============================================================================
 
 
class CheckpointLoader:
    """Selects the correct format handler and extracts WindEstimator weights.
 
    Depends on the CheckpointFormatHandler abstraction, not on concrete
    handler classes (Dependency Inversion Principle).
    New formats are supported by registering a handler (OCP).
    """
 
    def __init__(self) -> None:
        self._handlers: list[CheckpointFormatHandler] = [
            ExplicitKeyHandler(),
            NestedModelHandler(),
            PrefixedStateDictHandler(),
            FlatStateDictHandler(),
            ModelStateDictHandler(),
        ]
 
    def register_handler(self, handler: CheckpointFormatHandler) -> None:
        """Register a custom format handler (OCP extension point)."""
        self._handlers.append(handler)
 
    def load(
        self,
        ckpt_path: Path,
        device: torch.device,
    ) -> tuple[dict, Optional[dict]]:
        """Load checkpoint and return (we_state_dict, arch_config_or_None).
 
        Raises
        ------
        FileNotFoundError
            If the checkpoint file does not exist.
        KeyError
            If no registered handler recognises the checkpoint format.
        """
        if not ckpt_path.exists():
            raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")
 
        ckpt = torch.load(str(ckpt_path), map_location=device, weights_only=False)
        logger.info("Checkpoint top-level keys: %s", list(ckpt.keys()))
 
        for handler in self._handlers:
            if handler.can_handle(ckpt):
                return handler.extract(ckpt)
 
        raise KeyError(
            "No registered handler recognised the checkpoint format.\n"
            f"Top-level keys: {list(ckpt.keys())}\n"
            "Subclass CheckpointFormatHandler and register it to add support."
        )
 
 
# =============================================================================
# S  - WindEstimatorFactory: single responsibility = build a ready estimator
# =============================================================================
 
 
class WindEstimatorFactory:
    """Builds and returns a WindEstimator in eval mode."""
 
    def __repr__(self) -> str:
        return "WindEstimatorFactory()"
 
    @staticmethod
    def build(
        config: ExtractionConfig,
        we_state: dict,
        arch_override: Optional[dict],
        device: torch.device,
    ) -> WindEstimator:
        """Instantiate WindEstimator from config + optional arch override.
 
        The checkpoint architecture (if present) takes priority over config
        values to ensure training/inference consistency.
        """
        override = arch_override or {}
        hidden = int(override.get("hidden_size", config.we_hidden_size))
        layers = int(override.get("num_layers", config.we_num_layers))
        cell = str(override.get("cell_type", config.we_cell_type))
 
        estimator = WindEstimator(
            input_size=4,
            hidden_size=hidden,
            num_layers=layers,
            cell_type=cell,
        ).to(device)
        estimator.load_state_dict(we_state, strict=True)
        estimator.eval()
 
        n_params = sum(p.numel() for p in estimator.parameters())
        logger.info(
            "WindEstimator ready — %s | %d params",
            estimator.extra_repr(),
            n_params,
        )
        return estimator
 
 
# =============================================================================
# S  - FeatureBuilder: builds [sin theta, cos theta, theta_dot, u] (CON-2)
# =============================================================================
 
 
class FeatureBuilder:
    """Builds the 4-feature input tensor required by WindEstimator (CON-2).
 
    Features per time step: [sin theta, cos theta, theta_dot, u].
    The ODE residual r(t) is intentionally excluded (CON-2).
    """
 
    FEATURE_NAMES = ("sin_theta", "cos_theta", "theta_dot", "u")
 
    def __repr__(self) -> str:
        return f"FeatureBuilder(features={self.FEATURE_NAMES})"
 
    @staticmethod
    def build(traj: dict) -> torch.Tensor:
        """Return float32 tensor of shape (1, T, 4) ready for WindEstimator."""
        features = np.stack(
            [
                np.sin(traj["theta"]),
                np.cos(traj["theta"]),
                traj["theta_dot"],
                traj["u"],
            ],
            axis=-1,
        ).astype(np.float32)
        return torch.from_numpy(features).unsqueeze(0)  # (1, T, 4)
 
 
 
class SplitResolver:  # pylint: disable=too-few-public-methods
    """Resolves the train/val/test split label for each trajectory.
 
    Replicates PAHMDataset / get_dataloaders split logic exactly:
    - File order: os.listdir (filesystem, NOT alphabetical — matches dataloader)
    - random_split() in get_dataloaders discards its result; splits are
      therefore sequential in os.listdir order (60 / 20 / 20 %).
    """
 
    _TRAIN_SPLIT: float = 0.6
    _VAL_SPLIT:   float = 0.2
 
    def __init__(self, data_dir: Path) -> None:
        self._dir = data_dir
 
    def resolve(self) -> dict:
        """Return {stem: split_name} for all CSV files in data_dir."""
        import os as _os  # pylint: disable=import-outside-toplevel
        csv_files = [f for f in _os.listdir(self._dir) if f.endswith(".csv")]
        n_total   = len(csv_files)
        train_end = int(self._TRAIN_SPLIT * n_total)
        val_end   = train_end + int(self._VAL_SPLIT * n_total)
 
        mapping: dict = {}
        for idx, fname in enumerate(csv_files):
            stem = Path(fname).stem
            if idx < train_end:
                mapping[stem] = "train"
            elif idx < val_end:
                mapping[stem] = "val"
            else:
                mapping[stem] = "test"
        return mapping
 
    def __repr__(self) -> str:
        return f"SplitResolver(data_dir={self._dir})"
 
 
# =============================================================================
# S  - ResultSaver: single responsibility = persist results to disk
# =============================================================================
 
 
class ResultSaver:
    """Saves per-trajectory .npz files and a global summary.json."""
 
    def __init__(self, output_dir: Path) -> None:
        self._out = output_dir
        self._out.mkdir(parents=True, exist_ok=True)
 
    def save_trajectory(
        self,
        stem: str,
        tau_w: np.ndarray,
        traj: dict,
        split: str = "unknown",
    ) -> dict:
        """Persist one trajectory archive and return its statistics dict."""
        np.savez_compressed(
            self._out / f"{stem}.npz",
            tau_w=tau_w,
            theta=traj["theta"],
            theta_dot=traj["theta_dot"],
            u=traj["u"],
            time=traj["time"],
            filename=str(stem),
        )
        duration = float(traj["time"][-1] - traj["time"][0])
        return {
            "n_samples":      int(len(tau_w)),
            "duration_s":     round(duration, 3),
            "split":          split,
            "tau_w_min":      round(float(tau_w.min()),          6),
            "tau_w_max":      round(float(tau_w.max()),          6),
            "tau_w_mean":     round(float(tau_w.mean()),         6),
            "tau_w_std":      round(float(tau_w.std()),          6),
            "tau_w_abs_mean": round(float(np.abs(tau_w).mean()), 6),
        }
 
    def save_index(
        self,
        summary: dict,
        ckpt_path: Path,
    ) -> Path:
        """Write wind_signals_index.csv with file, split, length, checkpoint.
 
        Satisfies E2-01 acceptance criterion: index of all 38 signals
        with split origin, length, and checkpoint provenance.
        """
        import csv as _csv  # pylint: disable=import-outside-toplevel
        import datetime     # pylint: disable=import-outside-toplevel
        index_path = self._out / "wind_signals_index.csv"
        date_str   = datetime.date.today().isoformat()
        fieldnames = ["archivo", "split", "longitud", "checkpoint", "fecha"]
        rows = [
            {
                "archivo":    f"{stem}.npz",
                "split":      v["split"],
                "longitud":   v["n_samples"],
                "checkpoint": str(ckpt_path),
                "fecha":      date_str,
            }
            for stem, v in summary.items()
            if stem != "__global__"
        ]
        with open(index_path, "w", newline="", encoding="utf-8") as fhd:
            writer = _csv.DictWriter(fhd, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)
        logger.info("Index CSV -> %s  (%d rows)", index_path, len(rows))
        return index_path
 
    def save_summary(self, summary: dict) -> Path:
        """Write summary.json and return its path."""
        summary_path = self._out / "summary.json"
        with open(summary_path, "w", encoding="utf-8") as fhd:
            json.dump(summary, fhd, indent=2, ensure_ascii=False)
        return summary_path
 
 
# =============================================================================
# S + D  - WindSignalExtractor: orchestration only (high-level policy)
#           collaborators are injected, not created internally (DIP)
# =============================================================================
 
 
class WindSignalExtractor:  # pylint: disable=too-few-public-methods
    """Orchestrates the E2-01 extraction pipeline.
 
    Depends on injected collaborators rather than creating them internally
    (Dependency Inversion Principle).  Each collaborator has a single
    well-defined responsibility (Single Responsibility Principle).
    """
 
    def __init__(
        self,
        config: ExtractionConfig,
        traj_loader: TrajectoryLoader,
        ckpt_loader: CheckpointLoader,
        saver: ResultSaver,
    ) -> None:
        self._cfg = config
        self._loader = traj_loader
        self._ckpt = ckpt_loader
        self._saver = saver
 
    def run(self, verbose: bool = False) -> dict:
        """Execute the full extraction pipeline and return the summary dict."""
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        logger.info("Device: %s", device)
 
        estimator  = self._load_estimator(device)
        csv_files  = self._discover_trajectories()
        split_map  = SplitResolver(self._cfg.data_dir).resolve()
        summary    = self._process_all(csv_files, estimator, device, verbose, split_map)
        summary["__global__"] = self._global_stats(summary, len(csv_files))
 
        self._saver.save_index(summary, self._cfg.stage1_ckpt)
        summary_path = self._saver.save_summary(summary)
        logger.info("Summary saved to %s", summary_path)
        logger.info(
            "E2-01 complete: %d trajectories -> %s",
            len(csv_files),
            self._cfg.output_dir,
        )
        return summary
 
    def _load_estimator(self, device: torch.device) -> WindEstimator:
        we_state, arch_override = self._ckpt.load(self._cfg.stage1_ckpt, device)
        return WindEstimatorFactory.build(self._cfg, we_state, arch_override, device)
 
    def _discover_trajectories(self) -> list[Path]:
        if not self._cfg.data_dir.exists():
            raise FileNotFoundError(f"Data directory not found: {self._cfg.data_dir}")
        csv_files = sorted(self._cfg.data_dir.glob("*.csv"))
        if not csv_files:
            raise FileNotFoundError(f"No CSV files found in {self._cfg.data_dir}")
        logger.info("Trajectories found: %d", len(csv_files))
        return csv_files
 
    def _process_all(
        self,
        csv_files: list[Path],
        estimator: WindEstimator,
        device: torch.device,
        verbose: bool,
        split_map: dict,
    ) -> dict:
        summary: dict = {}
        total = len(csv_files)
        for idx, csv_path in enumerate(csv_files, 1):
            stem  = csv_path.stem
            split = split_map.get(stem, "unknown")
            traj  = self._loader.load(csv_path)
            tau_w = self._infer(estimator, traj, device)
            stats = self._saver.save_trajectory(stem, tau_w, traj, split)
            summary[stem] = stats
            self._log_progress(idx, total, stem, stats, verbose)
        return summary
 
    @staticmethod
    @torch.no_grad()
    def _infer(
        estimator: WindEstimator,
        traj: dict,
        device: torch.device,
    ) -> np.ndarray:
        """Run WindEstimator on one trajectory. Returns (T,) float32 array."""
        x = FeatureBuilder.build(traj).to(device)   # (1, T, 4)
        tau_hat = estimator(x)                       # (1, T, 1)
        return np.atleast_1d(tau_hat.squeeze().cpu().numpy())
 
    @staticmethod
    def _log_progress(
        idx: int,
        total: int,
        stem: str,
        stats: dict,
        verbose: bool,
    ) -> None:
        if verbose:
            logger.info(
                "[%02d/%02d] %-30s T=%5d  dur=%6.1fs  "
                "tau_w=[%+.4f, %+.4f]  std=%.4f",
                idx, total, stem,
                stats["n_samples"], stats["duration_s"],
                stats["tau_w_min"], stats["tau_w_max"],
                stats["tau_w_std"],
            )
        else:
            bar_len = 30
            filled = int(bar_len * idx / total)
            progress_bar = "█" * filled + "░" * (bar_len - filled)
            print(
                f"\r  [{progress_bar}] {100*idx/total:5.1f}%  {idx}/{total}  {stem:<30s}",
                end="",
                flush=True,
            )
            if idx == total:
                print()
 
    @staticmethod
    def _global_stats(summary: dict, n_traj: int) -> dict:
        tau_stds = [v["tau_w_std"]      for k, v in summary.items() if k != "__global__"]
        tau_abs  = [v["tau_w_abs_mean"] for k, v in summary.items() if k != "__global__"]
        return {
            "n_trajectories":        n_traj,
            "global_tau_w_std_mean": round(float(np.mean(tau_stds)), 6) if tau_stds else 0.0,
            "global_tau_w_abs_mean": round(float(np.mean(tau_abs)),  6) if tau_abs  else 0.0,
        }
 
 
# =============================================================================
# Composition root (DIP: assemble from outside, not inside the classes)
# =============================================================================
 
 
def _build_extractor(cfg_path: str) -> WindSignalExtractor:
    """Assemble the extractor by injecting all collaborators."""
    config = ExtractionConfig(cfg_path)
    return WindSignalExtractor(
        config=config,
        traj_loader=TrajectoryLoader(config),
        ckpt_loader=CheckpointLoader(),
        saver=ResultSaver(config.output_dir),
    )
 
 
def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="E2-01: Extract tau_w(t) for all trajectories (FR-8)",
    )
    parser.add_argument(
        "--config",
        default=_DEFAULT_CONFIG,
        help=f"Path to Stage-2 config JSON (default: {_DEFAULT_CONFIG})",
    )
    parser.add_argument(
        "--verbose", "-v",
        action="store_true",
        help="Log per-trajectory stats instead of a progress bar",
    )
    return parser.parse_args()
 
 
def main() -> None:
    """Entry point for E2-01."""
    args = _parse_args()
    t_start = time_module.time()
    extractor = _build_extractor(args.config)
    summary = extractor.run(verbose=args.verbose)
    elapsed = time_module.time() - t_start
    n_traj = summary.get("__global__", {}).get("n_trajectories", 1)
    logger.info(
        "Total time: %.1fs  (%.1fms/trajectory)",
        elapsed,
        1000 * elapsed / max(n_traj, 1),
    )
 
 
if __name__ == "__main__":
    main()
