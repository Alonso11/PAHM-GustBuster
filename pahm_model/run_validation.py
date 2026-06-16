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
E2-06: Clustering validation — ARI/NMI on synthetic labeled data  (FR-10).

Pipeline
--------
1. Load synthetic features + ground-truth labels (from E2-02 / E2-03).
2. Load GMM (E2-04) and VAE (E2-05) models.
3. Apply z-score scaler (fitted on real data in E2-02).
4. Evaluate clustering quality:
   - GMM  : predict() → ARI / NMI vs true pattern labels.
   - VAE  : encode_mean() → KMeans(4) → ARI / NMI.
5. Exploratory analysis on real data (no labels).
6. Save results table, confusion matrices, latent scatter plots.

Usage
-----
    python pahm_model/run_validation.py
    python pahm_model/run_validation.py --config configs/stage2_config.json -v
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import torch
import wandb

matplotlib.use("Agg")

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
_MODULE_DIR   = Path(__file__).resolve().parent
sys.path.insert(0, str(_PROJECT_ROOT))
sys.path.insert(0, str(_MODULE_DIR))

# pylint: disable=wrong-import-position
from stage2.validate_clustering import (  # noqa: E402
    clustering_metrics,
    predict_gmm,
    predict_vae_kmeans,
    align_labels,
    confusion_matrix_counts,
    cluster_stats,
    pca_2d,
)
from stage2.gmm_model import GMMWindModel    # noqa: E402
from stage2.vae_model import WindVAE         # noqa: E402

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("E2-06")

_DEFAULT_CONFIG: str = "configs/stage2_config.json"
_PATTERN_NAMES: tuple = ("calm", "gust", "sustained", "turbulent")


# =============================================================================
# S — ValidationConfig
# =============================================================================


class ValidationConfig:  # pylint: disable=too-few-public-methods,too-many-instance-attributes
    """Reads all E2-06 parameters from the JSON config (NFR-1)."""

    def __init__(self, cfg_path: str) -> None:
        path = Path(cfg_path)
        if not path.exists():
            raise FileNotFoundError(f"Config not found: {cfg_path}")
        with open(path, encoding="utf-8") as fhd:
            full: dict = json.load(fhd)
        if "stage2" not in full:
            raise KeyError("Key 'stage2' missing.")

        s2  = full["stage2"]
        out = s2["output"]

        self.features_dir:  Path = Path(out["features_dir"])
        self.gmm_dir:       Path = Path(out.get("gmm_dir",  "results/stage2/gmm"))
        self.vae_dir:       Path = Path(out.get("vae_dir",  "results/stage2/vae"))
        self.val_dir:       Path = Path(out.get("val_dir",  "results/stage2/validation"))

        gmm = s2.get("gmm", {})
        vae = s2.get("vae", {})
        self.gmm_k:       int = int(gmm.get("physical_k",   4))
        self.vae_dim:     int = int(vae.get("physical_dim",  4))
        self.seed:        int = int(s2.get("seed", 42))
        self.n_patterns:  int = 4

        wb = s2.get("wandb", {})
        self.wb_project: str  = str(wb.get("project", "pahm-stage2"))
        self.wb_entity        = wb.get("entity", None)
        self.wb_tags:    list = list(wb.get("tags", ["stage2"]))

    def __repr__(self) -> str:
        return f"ValidationConfig(gmm_k={self.gmm_k}, vae_dim={self.vae_dim})"


# =============================================================================
# S — DataLoader: loads feature matrices and labels
# =============================================================================


class ValidationDataLoader:  # pylint: disable=too-few-public-methods
    """Loads feature matrices, scaler, and labels for validation."""

    def __init__(self, config: ValidationConfig) -> None:
        self._cfg = config

    def load_synthetic(self) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Return (X_scaled, y_true, scaler_mean, scaler_std) for synthetic data."""
        npz  = np.load(self._cfg.features_dir / "synthetic_features.npz",
                       allow_pickle=True)
        scaler = np.load(self._cfg.features_dir / "real_features.npz",
                         allow_pickle=True)

        x_raw  = npz["features"].astype(np.float32)
        labels = npz["labels"].astype(np.int32)
        mean_  = scaler["scaler_mean"].astype(np.float32)
        std_   = scaler["scaler_std"].astype(np.float32)
        x_sc   = (x_raw - mean_) / std_

        logger.info("Synthetic: %s  labels=%s", x_sc.shape, np.bincount(labels))
        return x_sc, labels, mean_, std_

    def load_real(self) -> tuple[np.ndarray, np.ndarray, list]:
        """Return (X_scaled, traj_ids, traj_names) for real data."""
        npz    = np.load(self._cfg.features_dir / "real_features.npz",
                         allow_pickle=True)
        x_raw  = npz["features"].astype(np.float32)
        mean_  = npz["scaler_mean"].astype(np.float32)
        std_   = npz["scaler_std"].astype(np.float32)
        x_sc   = (x_raw - mean_) / std_
        traj_ids   = npz["traj_ids"].astype(np.int32)
        traj_names = list(npz["traj_names"])
        logger.info("Real: %s  trajectories=%d", x_sc.shape, len(traj_names))
        return x_sc, traj_ids, traj_names

    def __repr__(self) -> str:
        return f"ValidationDataLoader(features_dir={self._cfg.features_dir})"


# =============================================================================
# S — ModelLoader: loads GMM and VAE from disk
# =============================================================================


class ModelLoader:  # pylint: disable=too-few-public-methods
    """Loads trained GMM and VAE models."""

    def __init__(self, config: ValidationConfig) -> None:
        self._cfg = config

    def load_gmm(self) -> GMMWindModel:
        """Load the K=4 GMM from disk."""
        path = self._cfg.gmm_dir / f"gmm_k{self._cfg.gmm_k}.pkl"
        if not path.exists():
            raise FileNotFoundError(f"GMM not found: {path}. Run train_gmm.py first.")
        model = GMMWindModel.load(path)
        logger.info("GMM loaded: %r", model)
        return model

    def load_vae(self, device: torch.device) -> WindVAE:
        """Load the best VAE (from best_config.json or physical_dim fallback)."""
        best_cfg_path = self._cfg.vae_dir / "best_config.json"
        if best_cfg_path.exists():
            with open(best_cfg_path, encoding="utf-8") as fhd:
                best = json.load(fhd)
            dim  = best["latent_dim"]
            path = Path(best["model_path"])
        else:
            dim  = self._cfg.vae_dim
            path = self._cfg.vae_dir / f"vae_d{dim}.pt"

        if not path.exists():
            raise FileNotFoundError(f"VAE not found: {path}. Run train_vae.py first.")

        model = WindVAE.load(path, device)
        logger.info("VAE loaded: %r  from %s", model, path)
        return model

    def __repr__(self) -> str:
        return f"ModelLoader(gmm_dir={self._cfg.gmm_dir})"


# =============================================================================
# S — ValidationPlotter: creates all visual outputs
# =============================================================================


class ValidationPlotter:
    """Creates confusion-matrix and latent-scatter plots."""

    def __init__(self, output_dir: Path) -> None:
        self._out = output_dir
        self._out.mkdir(parents=True, exist_ok=True)

    def confusion_heatmap(
        self,
        mat:         np.ndarray,
        model_name:  str,
        pattern_names: tuple,
    ) -> Path:
        """Save a confusion-matrix heatmap (rows=true, cols=predicted)."""
        fig, axis = plt.subplots(figsize=(6, 5))
        im = axis.imshow(mat, cmap="Blues")
        plt.colorbar(im, ax=axis)

        n = len(pattern_names)
        axis.set_xticks(range(n))
        axis.set_xticklabels(pattern_names, rotation=30, ha="right", fontsize=10)
        axis.set_yticks(range(n))
        axis.set_yticklabels(pattern_names, fontsize=10)
        axis.set_xlabel("Cluster asignado", fontsize=11)
        axis.set_ylabel("Patrón real",       fontsize=11)
        axis.set_title(f"Matriz de confusión — {model_name}", fontsize=12)

        for row in range(n):
            for col in range(n):
                axis.text(col, row, str(mat[row, col]),
                          ha="center", va="center", fontsize=11,
                          color="white" if mat[row, col] > mat.max() * 0.5 else "black")

        fig.tight_layout()
        path = self._out / f"confusion_{model_name.lower()}.png"
        fig.savefig(path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        logger.info("Confusion matrix → %s", path)
        return path

    def ari_nmi_barplot(self, results: dict) -> Path:
        """Save a grouped bar chart comparing ARI and NMI for all models."""
        models  = list(results.keys())
        aris    = [results[m]["ari"] for m in models]
        nmis    = [results[m]["nmi"] for m in models]

        x_pos = np.arange(len(models))
        width = 0.35
        fig, axis = plt.subplots(figsize=(7, 4))
        axis.bar(x_pos - width/2, aris, width, label="ARI", color="#1f77b4")
        axis.bar(x_pos + width/2, nmis, width, label="NMI", color="#ff7f0e")

        axis.set_xticks(x_pos)
        axis.set_xticklabels(models, fontsize=11)
        axis.set_ylabel("Score (0-1)", fontsize=11)
        axis.set_title("ARI y NMI — GMM vs VAE sobre sintéticos etiquetados", fontsize=12)
        axis.legend(fontsize=11)
        axis.set_ylim(0, 1.1)
        axis.axhline(0.3, color="gray", linestyle="--", linewidth=1,
                     label="umbral ARI ≥ 0.3")
        axis.grid(axis="y", alpha=0.3)

        fig.tight_layout()
        path = self._out / "ari_nmi_comparison.png"
        fig.savefig(path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        logger.info("ARI/NMI chart → %s", path)
        return path

    def latent_scatter(
        self,
        z_2d:    np.ndarray,
        labels:  np.ndarray,
        title:   str,
        label_names: tuple,
        filename: str,
    ) -> Path:
        """Save a 2D latent-space scatter coloured by label."""
        colors = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728"]
        fig, axis = plt.subplots(figsize=(7, 5))

        for cls_idx, cls_name in enumerate(label_names):
            mask = labels == cls_idx
            axis.scatter(
                z_2d[mask, 0], z_2d[mask, 1],
                c=colors[cls_idx % len(colors)],
                label=cls_name, alpha=0.6, s=20,
            )

        axis.set_title(title, fontsize=12)
        axis.set_xlabel("Dim 1", fontsize=10)
        axis.set_ylabel("Dim 2", fontsize=10)
        axis.legend(fontsize=9, markerscale=1.5)
        axis.grid(alpha=0.2)

        fig.tight_layout()
        path = self._out / filename
        fig.savefig(path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        logger.info("Scatter → %s", path)
        return path

    def __repr__(self) -> str:
        return f"ValidationPlotter(output_dir={self._out})"


# =============================================================================
# S — ReportWriter: saves JSON + CSV + markdown
# =============================================================================


class ReportWriter:  # pylint: disable=too-few-public-methods
    """Saves validation results as JSON, CSV, and markdown."""

    def __init__(self, output_dir: Path) -> None:
        self._out = output_dir
        self._out.mkdir(parents=True, exist_ok=True)

    def save_synthetic_metrics(self, results: dict, real_stats: dict) -> Path:
        """Write validation_results.json with all metrics."""
        payload = {"synthetic": results, "real_exploratory": real_stats}
        path    = self._out / "validation_results.json"
        with open(path, "w", encoding="utf-8") as fhd:
            json.dump(payload, fhd, indent=2, ensure_ascii=False)
        logger.info("Results → %s", path)
        return path

    def save_summary_md(self, results: dict) -> Path:
        """Write a human-readable summary markdown."""
        rows = "\n".join(
            f"| {name} | {m['ari']:.4f} | {m['nmi']:.4f} | "
            f"{'✓' if m['ari'] >= 0.3 else '✗'} |"
            for name, m in results.items()
        )
        winner = max(results, key=lambda k: results[k]["ari"])
        note = f"""# Resumen de validación — E2-06

## Métricas sobre datos sintéticos etiquetados

| Modelo | ARI | NMI | ARI ≥ 0.3 |
|--------|-----|-----|-----------|
{rows}

## Modelo ganador: {winner}

ARI = {results[winner]["ari"]:.4f}  |  NMI = {results[winner]["nmi"]:.4f}

## Interpretación

- **ARI ≥ 0.3**: la representación recupera estructura no trivial de los
  patrones de viento conocidos (FR-10 satisfecho).
- **ARI < 0.3**: la representación no discrimina los patrones con esta
  configuración de clustering.
- El procedimiento idéntico aplicado a datos reales (sin etiqueta) produce
  el análisis exploratorio en `validation_results.json`.

## Implicaciones para E2-07

El modelo con mayor ARI/NMI se recomienda como muestreador en E2-07 (FR-11),
ya que su espacio latente / componentes se alinean mejor con los regímenes
físicos de perturbación.
"""
        path = self._out / "validation_summary.md"
        path.write_text(note, encoding="utf-8")
        logger.info("Summary → %s", path)
        return path

    def __repr__(self) -> str:
        return f"ReportWriter(output_dir={self._out})"


# =============================================================================
# S + D — ValidationRunner: orchestration only (DIP)
# =============================================================================


class ValidationRunner:  # pylint: disable=too-few-public-methods
    """Orchestrates the E2-06 validation pipeline."""

    def __init__(
        self,
        config:  ValidationConfig,
        loader:  ValidationDataLoader,
        models:  ModelLoader,
        plotter: ValidationPlotter,
        writer:  ReportWriter,
    ) -> None:
        self._cfg     = config
        self._loader  = loader
        self._models  = models
        self._plotter = plotter
        self._writer  = writer

    def run(self) -> dict:
        """Execute E2-06 and return the metrics dict."""
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        logger.info("Device: %s | %r", device, self._cfg)

        x_syn, y_true, _, _ = self._loader.load_synthetic()
        gmm = self._models.load_gmm()
        vae = self._models.load_vae(device)

        results = self._evaluate_synthetic(x_syn, y_true, gmm, vae, device)
        real_stats = self._explore_real(gmm, vae, device)

        plot_paths = self._make_plots(x_syn, y_true, results, vae, device)
        summary_path = self._writer.save_summary_md(
            {k: v for k, v in results.items() if "ari" in v}
        )
        self._writer.save_synthetic_metrics(results, real_stats)

        self._log_wandb(results, plot_paths)

        logger.info("E2-06 complete → %s", self._cfg.val_dir)
        logger.info("GMM  ARI=%.4f  NMI=%.4f", results["GMM"]["ari"], results["GMM"]["nmi"])
        logger.info("VAE  ARI=%.4f  NMI=%.4f", results["VAE"]["ari"], results["VAE"]["nmi"])
        logger.info("Summary → %s", summary_path)
        return results

    def _evaluate_synthetic(
        self,
        x_syn:  np.ndarray,
        y_true: np.ndarray,
        gmm,
        vae,
        device: torch.device,
    ) -> dict:
        """Compute ARI/NMI and confusion matrices for GMM and VAE."""
        # GMM
        y_gmm = predict_gmm(x_syn, gmm)
        y_gmm_aligned = align_labels(y_true, y_gmm, self._cfg.n_patterns)
        gmm_cm = confusion_matrix_counts(y_true, y_gmm_aligned, self._cfg.n_patterns)

        # VAE
        y_vae = predict_vae_kmeans(
            x_syn, vae, n_clusters=self._cfg.n_patterns,
            device=device, seed=self._cfg.seed,
        )
        y_vae_aligned = align_labels(y_true, y_vae, self._cfg.n_patterns)
        vae_cm = confusion_matrix_counts(y_true, y_vae_aligned, self._cfg.n_patterns)

        return {
            "GMM": {**clustering_metrics(y_true, y_gmm),
                    "confusion_matrix": gmm_cm.tolist()},
            "VAE": {**clustering_metrics(y_true, y_vae),
                    "confusion_matrix": vae_cm.tolist()},
        }

    def _explore_real(self, gmm, vae, device: torch.device) -> dict:
        """Exploratory clustering of real data (no labels)."""
        x_real, traj_ids, traj_names = self._loader.load_real()

        y_gmm_real = predict_gmm(x_real, gmm)
        gmm_stats  = cluster_stats(y_gmm_real, traj_ids, traj_names,
                                   self._cfg.n_patterns)

        y_vae_real = predict_vae_kmeans(
            x_real, vae, n_clusters=self._cfg.n_patterns,
            device=device, seed=self._cfg.seed,
        )
        vae_stats  = cluster_stats(y_vae_real, traj_ids, traj_names,
                                   self._cfg.n_patterns)

        return {"GMM_real": gmm_stats, "VAE_real": vae_stats}

    def _make_plots(
        self,
        x_syn:   np.ndarray,
        y_true:  np.ndarray,
        results: dict,
        vae,
        device:  torch.device,
    ) -> list:
        """Generate and save all validation plots."""
        paths = []
        n_pat = self._cfg.n_patterns

        # Confusion matrices
        for name in ("GMM", "VAE"):
            mat  = np.array(results[name]["confusion_matrix"])
            path = self._plotter.confusion_heatmap(mat, name, _PATTERN_NAMES[:n_pat])
            paths.append(path)

        # ARI/NMI comparison
        metrics_only = {k: v for k, v in results.items() if "ari" in v}
        paths.append(self._plotter.ari_nmi_barplot(metrics_only))

        # Latent scatter: VAE encode → 2D
        x_tensor = torch.tensor(x_syn, dtype=torch.float32).to(device)
        z_mu     = vae.encode_mean(x_tensor).cpu().numpy()
        z_2d     = z_mu if z_mu.shape[1] == 2 else pca_2d(z_mu)
        paths.append(
            self._plotter.latent_scatter(
                z_2d, y_true,
                title=f"Espacio latente VAE (d={z_mu.shape[1]}) — sintéticos",
                label_names=_PATTERN_NAMES[:n_pat],
                filename="latent_scatter_synthetic.png",
            )
        )
        return paths

    def _log_wandb(self, results: dict, plot_paths: list) -> None:
        """Log metrics and plots to W&B."""
        run = wandb.init(
            project = self._cfg.wb_project,
            entity  = self._cfg.wb_entity,
            tags    = self._cfg.wb_tags + ["validation", "ari", "nmi"],
            name    = "clustering_validation",
        )
        metrics_flat = {}
        for model, vals in results.items():
            for key, val in vals.items():
                if isinstance(val, float):
                    metrics_flat[f"{model}/{key}"] = val
        run.log(metrics_flat)

        for path in plot_paths:
            run.log({path.stem: wandb.Image(str(path))})

        run.finish()


# =============================================================================
# Composition root
# =============================================================================


def _build_runner(cfg_path: str) -> ValidationRunner:
    """Assemble the runner by injecting all collaborators (DIP)."""
    config = ValidationConfig(cfg_path)
    config.val_dir.mkdir(parents=True, exist_ok=True)
    return ValidationRunner(
        config  = config,
        loader  = ValidationDataLoader(config),
        models  = ModelLoader(config),
        plotter = ValidationPlotter(config.val_dir),
        writer  = ReportWriter(config.val_dir),
    )


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="E2-06: ARI/NMI validation of GMM and VAE (FR-10)",
    )
    parser.add_argument("--config", default=_DEFAULT_CONFIG,
                        help=f"Stage-2 config JSON (default: {_DEFAULT_CONFIG})")
    parser.add_argument("--verbose", "-v", action="store_true")
    return parser.parse_args()


def main() -> None:
    """Entry point for E2-06."""
    args   = _parse_args()
    if args.verbose:
        logging.getLogger().setLevel(logging.DEBUG)
    runner = _build_runner(args.config)
    runner.run()


if __name__ == "__main__":
    main()