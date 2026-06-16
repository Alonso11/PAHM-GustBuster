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
E2-03: Build labeled synthetic dataset for quantitative validation  (FR-10).

Passes each synthetic trajectory through the Stage-1 observer (WindEstimator)
to obtain estimated wind-torque signals τ̂_w(t), stored together with their
ground-truth pattern label.

Why estimate instead of using ground-truth directly?
-----------------------------------------------------
The unsupervised models (E2-04/05) and the validation (E2-06) operate on
*estimated* τ̂_w signals (same pipeline as real data).  Using ground-truth
directly would create a train/validate mismatch.  This script bridges E2-01
(observer) and E2-06 (ARI/NMI) by producing estimated signals with known labels.

Usage
-----
    python pahm_model/build_synthetic_labeled.py
    python pahm_model/build_synthetic_labeled.py --config configs/stage2_config.json -v

Output
------
    results/stage2/synthetic_labeled/<stem>.npz   one file per trajectory
    results/stage2/synthetic_labeled/index.csv    archivo, patrón, semilla
    results/stage2/synthetic_labeled/params.json  pattern params + checkpoint

Each .npz contains (same keys as E2-01 output, plus label fields):
    tau_w      (T,)  estimated wind torque from observer   [N·m]
    tau_w_gt   (T,)  ground-truth wind torque from CSV     [N·m]
    theta      (T,)  pendulum angle                        [rad]
    theta_dot  (T,)  angular velocity                      [rad/s]
    u          (T,)  PWM control input                     [0-1]
    time       (T,)  time vector                           [s]
    filename   ()    source CSV filename
    label      ()    pattern name (calm/gust/sustained/turbulent)
    seed       ()    trajectory index used as reproducibility reference
"""

from __future__ import annotations
 
import argparse
import csv
import json
import logging
import sys
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Optional
 
import numpy as np
import pandas as pd
import torch
 
# ── project root and pahm_model on sys.path ──────────────────────────────────
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
_MODULE_DIR   = Path(__file__).resolve().parent
sys.path.insert(0, str(_PROJECT_ROOT))
sys.path.insert(0, str(_MODULE_DIR))
 
# pylint: disable=wrong-import-position
from pahm_model.wind_estimator import WindEstimator  # noqa: E402
 
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("E2-03")
 
_DEFAULT_CONFIG: str = "configs/stage2_config.json"
_DEG2RAD: float      = float(np.pi / 180.0)
 
# Synthetic CSV column indices (from generate_synthetic_wind.py header)
_COL_TIME:     int = 0
_COL_PWM:      int = 1
_COL_ANGLE:    int = 2
_COL_TAU_W_GT: int = 3
 
 
# =============================================================================
# S — SyntheticConfig: single responsibility = read E2-03 config values
# =============================================================================
 
 
class SyntheticConfig:  # pylint: disable=too-few-public-methods,too-many-instance-attributes
    """Reads and validates all E2-03 parameters from the JSON config (NFR-1)."""
 
    def __init__(self, cfg_path: str) -> None:
        path = Path(cfg_path)
        if not path.exists():
            raise FileNotFoundError(f"Config not found: {cfg_path}")
 
        with open(path, encoding="utf-8") as fhd:
            full: dict = json.load(fhd)
 
        if "stage2" not in full:
            raise KeyError("Key 'stage2' missing in config.")
 
        s2   = full["stage2"]
        data = s2.get("data", {})
        ckpt = s2["checkpoint"]
        out  = s2["output"]
        we   = s2.get("wind_estimator", {})
 
        self.synthetic_src_dir: Path = Path(
            data.get("synthetic_dir", "data/stage1_synthetic")
        )
        self.output_dir: Path = Path(
            out.get("synthetic_labeled_dir", "results/stage2/synthetic_labeled")
        )
        self.stage1_ckpt: Path  = Path(ckpt["stage1_path"])
        self.dt_fallback: float = float(data.get("dt_fallback", 0.02))
 
        self.we_hidden_size: int = int(we.get("hidden_size", 64))
        self.we_num_layers:  int = int(we.get("num_layers",  1))
        self.we_cell_type:   str = str(we.get("cell_type",   "GRU"))
 
    def __repr__(self) -> str:
        return (
            f"SyntheticConfig(src={self.synthetic_src_dir}, "
            f"out={self.output_dir})"
        )
 
 
# =============================================================================
# S — SyntheticTrajectoryLoader: loads one synthetic CSV
# =============================================================================
 
 
class SyntheticTrajectoryLoader:  # pylint: disable=too-few-public-methods
    """Loads a synthetic CSV and converts it to SI units.
 
    Synthetic CSVs (from generate_synthetic_wind.py) have columns:
        time [s] | pwm [0-1] | angle_deg [°] | tau_w_gt [N·m]
    """
 
    def __init__(self, dt_fallback: float = 0.02) -> None:
        self._dt = dt_fallback
 
    def load(self, csv_path: Path) -> dict:
        """Return physical signals from one synthetic CSV.
 
        Returns
        -------
        dict with keys: time, u, theta [rad], theta_dot [rad/s], tau_w_gt
        """
        arr = pd.read_csv(csv_path, header=0).values.astype(np.float64)
 
        time_raw = arr[:, _COL_TIME]
        time_vec = self._build_time(time_raw)
        theta    = arr[:, _COL_ANGLE] * _DEG2RAD
 
        return {
            "time":      time_vec.astype(np.float32),
            "u":         arr[:, _COL_PWM].astype(np.float32),
            "theta":     theta.astype(np.float32),
            "theta_dot": np.gradient(theta, time_vec).astype(np.float32),
            "tau_w_gt":  arr[:, _COL_TAU_W_GT].astype(np.float32),
        }
 
    def _build_time(self, t_raw: np.ndarray) -> np.ndarray:
        if len(t_raw) < 2:
            return np.array([0.0])
        step = float(np.median(np.diff(t_raw)))
        if step > 0.5 or step <= 1e-6:
            return np.arange(len(t_raw), dtype=np.float64) * self._dt
        return t_raw.copy()
 
    def __repr__(self) -> str:
        return f"SyntheticTrajectoryLoader(dt_fallback={self._dt})"
 
 
# =============================================================================
# O/L/I — CheckpointFormatHandler hierarchy (reused pattern from E2-01)
# =============================================================================
 
 
class CheckpointFormatHandler(ABC):
    """Abstract handler for one checkpoint serialisation format (OCP/LSP)."""
 
    @abstractmethod
    def can_handle(self, ckpt: dict) -> bool:
        """Return True if this handler recognises the checkpoint layout."""
 
    @abstractmethod
    def extract(self, ckpt: dict) -> tuple[dict, Optional[dict]]:
        """Return (wind_estimator_state_dict, arch_config_or_None)."""
 
 
class ModelStateDictHandler(CheckpointFormatHandler):
    """Format E: standard training checkpoint with model_state_dict key.
 
    Matches the format of results/stage1/run_supervised_final/pretrained.pt::
 
        {"model_state_dict": {"wind_estimator.rnn.*": ...}, "config": {...}}
    """
 
    _PREFIXES = ("wind_estimator.", "estimator.")
 
    def can_handle(self, ckpt: dict) -> bool:
        return "model_state_dict" in ckpt and isinstance(
            ckpt["model_state_dict"], dict
        )
 
    def extract(self, ckpt: dict) -> tuple[dict, Optional[dict]]:
        flat = ckpt["model_state_dict"]
        arch = self._arch_config(ckpt.get("config"))
        for prefix in self._PREFIXES:
            stripped = {
                k[len(prefix):]: v
                for k, v in flat.items()
                if k.startswith(prefix)
            }
            if stripped:
                logger.info("[Format E] Weights with prefix '%s'", prefix)
                return stripped, arch
        raise ValueError(
            f"ModelStateDictHandler: no WindEstimator keys found. "
            f"Sample keys: {list(flat.keys())[:5]}"
        )
 
    @staticmethod
    def _arch_config(config_val: object) -> Optional[dict]:
        if not isinstance(config_val, dict):
            return None
        for key in ("wind_estimator", "wind_estimator_config", "estimator"):
            if key in config_val and isinstance(config_val[key], dict):
                return config_val[key]
        return None
 
 
# =============================================================================
# S — CheckpointLoader: single responsibility = load WindEstimator weights
# =============================================================================
 
 
class CheckpointLoader:
    """Loads WindEstimator weights from a Stage-1 checkpoint."""
 
    def __init__(self) -> None:
        self._handler = ModelStateDictHandler()
 
    def load(
        self, ckpt_path: Path, device: torch.device
    ) -> tuple[dict, Optional[dict]]:
        """Return (state_dict, arch_override_or_None)."""
        if not ckpt_path.exists():
            raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")
        ckpt = torch.load(str(ckpt_path), map_location=device, weights_only=False)
        logger.info("Checkpoint keys: %s", list(ckpt.keys()))
        if not self._handler.can_handle(ckpt):
            raise KeyError(
                f"Checkpoint format not recognised. Keys: {list(ckpt.keys())}"
            )
        return self._handler.extract(ckpt)
 
    def __repr__(self) -> str:
        return "CheckpointLoader(handler=ModelStateDictHandler)"
 
 
# =============================================================================
# S — LabeledSignalSaver: persists .npz files + index + params
# =============================================================================
 
 
class LabeledSignalSaver:
    """Saves labeled synthetic signals and audit metadata."""
 
    def __init__(self, output_dir: Path) -> None:
        self._out = output_dir
        self._out.mkdir(parents=True, exist_ok=True)
 
    def save_signal(
        self,
        stem: str,
        tau_w: np.ndarray,
        traj: dict,
        label: str,
        seed: int,
    ) -> dict:
        """Persist one labeled .npz file and return its stats."""
        np.savez_compressed(
            self._out / f"{stem}.npz",
            tau_w     = tau_w,
            tau_w_gt  = traj["tau_w_gt"],
            theta     = traj["theta"],
            theta_dot = traj["theta_dot"],
            u         = traj["u"],
            time      = traj["time"],
            filename  = stem,
            label     = label,
            seed      = seed,
        )
        return {
            "n_samples":       int(len(tau_w)),
            "label":           label,
            "seed":            seed,
            "tau_w_est_std":   round(float(tau_w.std()),          4),
            "tau_w_gt_std":    round(float(traj["tau_w_gt"].std()), 4),
            "corr_est_gt":     round(
                float(np.corrcoef(tau_w, traj["tau_w_gt"])[0, 1]), 4
            ),
        }
 
    def save_index(self, summary: dict) -> Path:
        """Write index.csv with archivo, patrón, semilla columns."""
        index_path = self._out / "index.csv"
        fieldnames = ["archivo", "patron", "semilla", "n_samples",
                      "corr_est_gt"]
        with open(index_path, "w", newline="", encoding="utf-8") as fhd:
            writer = csv.DictWriter(fhd, fieldnames=fieldnames)
            writer.writeheader()
            for stem, stats in summary.items():
                if stem.startswith("__"):
                    continue
                writer.writerow({
                    "archivo":    f"{stem}.npz",
                    "patron":     stats["label"],
                    "semilla":    stats["seed"],
                    "n_samples":  stats["n_samples"],
                    "corr_est_gt": stats["corr_est_gt"],
                })
        logger.info("Index → %s  (%d rows)", index_path, len(summary) - 1)
        return index_path
 
    def save_params(self, params: dict) -> Path:
        """Write params.json with pattern parameters and checkpoint info."""
        params_path = self._out / "params.json"
        with open(params_path, "w", encoding="utf-8") as fhd:
            json.dump(params, fhd, indent=2, ensure_ascii=False)
        logger.info("Params → %s", params_path)
        return params_path
 
    def __repr__(self) -> str:
        return f"LabeledSignalSaver(output_dir={self._out})"
 
 
# =============================================================================
# S — MetadataReader: single responsibility = read synthetic metadata.json
# =============================================================================
 
 
class MetadataReader:  # pylint: disable=too-few-public-methods
    """Reads the metadata.json produced by generate_synthetic_wind.py."""
 
    def __init__(self, src_dir: Path) -> None:
        self._meta_path = src_dir / "metadata.json"
        self._src = src_dir
 
    def entries(self) -> list[dict]:
        """Return list of {csv, pattern, index} dicts."""
        if not self._meta_path.exists():
            raise FileNotFoundError(
                "metadata.json not found: "
                f"{self._meta_path}. "
                "Run generate_synthetic_wind.py first."
            )
        with open(self._meta_path, encoding="utf-8") as fhd:
            meta = json.load(fhd)
        entries = meta.get("files", [])
        logger.info("MetadataReader: %d synthetic trajectories found", len(entries))
        return entries
 
    def __repr__(self) -> str:
        return f"MetadataReader(meta={self._meta_path})"
 
 
# =============================================================================
# S + D — SyntheticDatasetBuilder: orchestration only (DIP via injection)
# =============================================================================
 
 
class SyntheticDatasetBuilder:  # pylint: disable=too-few-public-methods
    """Orchestrates the E2-03 pipeline.
 
    Runs the observer WindEstimator on each synthetic trajectory and
    saves the estimated signals with ground-truth labels.
    """
 
    def __init__(
        self,
        config: SyntheticConfig,
        loader: SyntheticTrajectoryLoader,
        ckpt_loader: CheckpointLoader,
        saver: LabeledSignalSaver,
        meta_reader: MetadataReader,
    ) -> None:
        self._cfg    = config
        self._loader = loader
        self._ckpt   = ckpt_loader
        self._saver  = saver
        self._meta   = meta_reader
 
    def run(self, verbose: bool = False) -> dict:  # pylint: disable=unused-argument
        """Execute the full E2-03 pipeline."""
        device    = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        logger.info("Device: %s", device)
        logger.info("Config: %r", self._cfg)
 
        estimator = self._load_estimator(device)
        entries   = self._meta.entries()
        summary   = self._process_all(entries, estimator, device)
        summary["__global__"] = self._global_stats(summary, len(entries))
 
        self._saver.save_index(summary)
        self._saver.save_params(self._build_params(entries))
        logger.info(
            "E2-03 complete: %d labeled trajectories → %s",
            len(entries), self._cfg.output_dir,
        )
        return summary
 
    # ── private helpers ───────────────────────────────────────────────────────
 
    def _load_estimator(self, device: torch.device) -> WindEstimator:
        we_state, arch_override = self._ckpt.load(self._cfg.stage1_ckpt, device)
        override  = arch_override or {}
        estimator = WindEstimator(
            input_size=4,
            hidden_size=int(override.get("hidden_size", self._cfg.we_hidden_size)),
            num_layers=int(override.get("num_layers",  self._cfg.we_num_layers)),
            cell_type=str(override.get("cell_type",   self._cfg.we_cell_type)),
        ).to(device)
        estimator.load_state_dict(we_state, strict=True)
        estimator.eval()
        n_params = sum(p.numel() for p in estimator.parameters())
        logger.info("WindEstimator ready — %d params", n_params)
        return estimator
 
    def _process_all(
        self,
        entries: list[dict],
        estimator: WindEstimator,
        device: torch.device,
    ) -> dict:
        summary: dict = {}
        total = len(entries)
        for idx, entry in enumerate(entries, 1):
            stem  = Path(entry["csv"]).stem
            label = entry["pattern"]
            seed  = entry.get("index", idx)
 
            csv_path = self._cfg.synthetic_src_dir / entry["csv"]
            traj     = self._loader.load(csv_path)
            tau_w    = self._infer(estimator, traj, device)
            stats    = self._saver.save_signal(stem, tau_w, traj, label, seed)
            summary[stem] = stats
 
            logger.info(
                "[%02d/%02d] %-25s  pattern=%-10s  corr(est,gt)=%.3f",
                idx, total, stem, label, stats["corr_est_gt"],
            )
        return summary
 
    @staticmethod
    @torch.no_grad()
    def _infer(
        estimator: WindEstimator,
        traj: dict,
        device: torch.device,
    ) -> np.ndarray:
        """Run observer in filter mode on observed state (same as E2-01)."""
        features = np.stack(
            [
                np.sin(traj["theta"]),
                np.cos(traj["theta"]),
                traj["theta_dot"],
                traj["u"],
            ],
            axis=-1,
        ).astype(np.float32)
        x       = torch.from_numpy(features).unsqueeze(0).to(device)  # (1,T,4)
        tau_hat = estimator(x)                                          # (1,T,1)
        return np.atleast_1d(tau_hat.squeeze().cpu().numpy())
 
    @staticmethod
    def _global_stats(summary: dict, n_traj: int) -> dict:
        corrs = [
            v["corr_est_gt"]
            for k, v in summary.items()
            if not k.startswith("__")
        ]
        by_pattern: dict = {}
        for stats in summary.values():
            if isinstance(stats, dict) and "label" in stats:
                pat = stats["label"]
                by_pattern.setdefault(pat, []).append(stats["corr_est_gt"])
 
        return {
            "n_trajectories":  n_traj,
            "mean_corr_est_gt": round(float(np.mean(corrs)), 4) if corrs else 0.0,
            "corr_by_pattern": {
                pat: round(float(np.mean(vals)), 4)
                for pat, vals in by_pattern.items()
            },
        }
 
    def _build_params(self, entries: list[dict]) -> dict:
        """Build reproducibility document for params.json.
 
        Includes wind pattern parameters from gym_wrapper/config.json
        so the dataset is fully reproducible without external references.
        """
        import datetime  # pylint: disable=import-outside-toplevel
        patterns = sorted({e["pattern"] for e in entries})
        counts   = {p: sum(1 for e in entries if e["pattern"] == p)
                    for p in patterns}
        wind_params = self._load_wind_pattern_params()
        return {
            "date":            datetime.date.today().isoformat(),
            "checkpoint":      str(self._cfg.stage1_ckpt),
            "source_dir":      str(self._cfg.synthetic_src_dir),
            "output_dir":      str(self._cfg.output_dir),
            "n_trajectories":  len(entries),
            "patterns":        patterns,
            "per_pattern":     counts,
            "mode":            "filter (observer on observed state)",
            "features_fed":    "[sin_theta, cos_theta, theta_dot, u]",
            "wind_pattern_params": wind_params,
        }
 
    def _load_wind_pattern_params(self) -> dict:
        """Read wind pattern parameters from gym_wrapper/config.json."""
        # Search for config.json relative to project root
        candidates = [
            _PROJECT_ROOT / "gym_wrapper" / "config.json",
            _PROJECT_ROOT / "config.json",
            _PROJECT_ROOT / "configs" / "config.json",
        ]
        for path in candidates:
            if path.exists():
                with open(path, encoding="utf-8") as fhd:
                    cfg = json.load(fhd)
                wind = cfg.get("wind_patterns", {})
                logger.info("Wind pattern params loaded from %s", path)
                return wind
        logger.warning("gym_wrapper/config.json not found — params not documented")
        return {}
 
 
# =============================================================================
# Composition root
# =============================================================================
 
 
def _build_pipeline(cfg_path: str) -> SyntheticDatasetBuilder:
    """Assemble the pipeline by injecting all collaborators (DIP)."""
    config = SyntheticConfig(cfg_path)
    return SyntheticDatasetBuilder(
        config     = config,
        loader     = SyntheticTrajectoryLoader(config.dt_fallback),
        ckpt_loader = CheckpointLoader(),
        saver      = LabeledSignalSaver(config.output_dir),
        meta_reader = MetadataReader(config.synthetic_src_dir),
    )
 
 
def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="E2-03: Build labeled synthetic dataset for validation (FR-10)",
    )
    parser.add_argument(
        "--config", default=_DEFAULT_CONFIG,
        help=f"Stage-2 config JSON (default: {_DEFAULT_CONFIG})",
    )
    parser.add_argument("--verbose", "-v", action="store_true")
    return parser.parse_args()
 
 
def main() -> None:
    """Entry point for E2-03."""
    args     = _parse_args()
    pipeline = _build_pipeline(args.config)
    pipeline.run(verbose=args.verbose)
 
 
if __name__ == "__main__":
    main()
 