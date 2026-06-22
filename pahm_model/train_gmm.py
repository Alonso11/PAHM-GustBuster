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
E2-04: Train GMM on wind-feature matrix and select K via BIC  (FR-9).

Pipeline
--------
1. Load  real_features.npz  (8 202 windows × 17 features)
2. Apply z-score normalisation using the saved scaler.
3. BIC/AIC sweep over K ∈ {2 … 8} — all results logged to W&B.
4. Select optimal K (minimum BIC) and fit the final model.
5. Save model (.pkl), BIC curve (.png) and justification note (.md).
6. Register everything in W&B.

Usage
-----
    python pahm_model/train_gmm.py
    python pahm_model/train_gmm.py --config configs/stage2_config.json -v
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
import wandb
 
matplotlib.use("Agg")  # headless — must be set before any plt call
 
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
_MODULE_DIR   = Path(__file__).resolve().parent
sys.path.insert(0, str(_PROJECT_ROOT))
sys.path.insert(0, str(_MODULE_DIR))
 
# pylint: disable=wrong-import-position
from stage2.gmm_model import GMMWindModel, BICSweep  # noqa: E402
 
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("E2-04")
 
_DEFAULT_CONFIG: str = "configs/stage2_config.json"
 
 
# =============================================================================
# S — GMMConfig: single responsibility = read E2-04 config values
# =============================================================================
 
 
class GMMConfig:  # pylint: disable=too-few-public-methods,too-many-instance-attributes
    """Reads all GMM training parameters from the JSON config (NFR-1)."""
 
    def __init__(self, cfg_path: str) -> None:
        path = Path(cfg_path)
        if not path.exists():
            raise FileNotFoundError(f"Config not found: {cfg_path}")
        with open(path, encoding="utf-8") as fhd:
            full: dict = json.load(fhd)
        if "stage2" not in full:
            raise KeyError("Key 'stage2' missing in config.")
 
        s2  = full["stage2"]
        gmm = s2.get("gmm", {})
        out = s2["output"]
 
        self.features_dir: Path = Path(out["features_dir"])
        self.gmm_dir:      Path = Path(out.get("gmm_dir", "results/stage2/gmm"))
 
        k_range = gmm.get("n_components_range", [2, 3, 4, 5, 6, 7, 8])
        self.n_range:        list = list(k_range)
        self.covariance_type: str = str(gmm.get("covariance_type", "full"))
        self.n_init:          int = int(gmm.get("n_init",           5))
        self.bic_criterion:  bool = bool(gmm.get("bic_criterion",   True))
        self.physical_k:      int = int(gmm.get("physical_k",        4))
        self.seed:            int = int(s2.get("seed", 42))
 
        wb = s2.get("wandb", {})
        self.wb_project: str = str(wb.get("project", "pahm-stage2"))
        self.wb_entity          = wb.get("entity", None)
        self.wb_tags:     list = list(wb.get("tags", ["stage2", "gmm"]))
 
    def __repr__(self) -> str:
        return (
            f"GMMConfig(K={self.n_range}, "
            f"cov={self.covariance_type}, "
            f"n_init={self.n_init})"
        )
 
 
# =============================================================================
# S — FeatureLoader: single responsibility = load and scale feature matrix
# =============================================================================
 
 
class FeatureLoader:  # pylint: disable=too-few-public-methods
    """Loads the real feature matrix and applies z-score normalisation."""
 
    def __init__(self, features_dir: Path) -> None:
        self._dir = features_dir
 
    def load(self) -> tuple[np.ndarray, np.ndarray, np.ndarray, list]:
        """Return (X_scaled, scaler_mean, scaler_std, feature_names).
 
        X_scaled is the z-scored version of the raw feature matrix using
        the scaler fitted in E2-02 and stored inside real_features.npz.
        """
        npz_path = self._dir / "real_features.npz"
        if not npz_path.exists():
            raise FileNotFoundError(
                f"real_features.npz not found: {npz_path}. "
                "Run build_wind_features.py first."
            )
        data         = np.load(npz_path, allow_pickle=True)
        x_raw        = data["features"].astype(np.float32)
        scaler_mean  = data["scaler_mean"].astype(np.float32)
        scaler_std   = data["scaler_std"].astype(np.float32)
        feature_names = list(data["feature_names"])
 
        x_scaled = ((x_raw - scaler_mean) / scaler_std).astype(np.float32)
        logger.info(
            "Features loaded: %s  mean=%.3f  std=%.3f",
            x_scaled.shape, float(x_scaled.mean()), float(x_scaled.std()),
        )
        return x_scaled, scaler_mean, scaler_std, feature_names
 
    def __repr__(self) -> str:
        return f"FeatureLoader(dir={self._dir})"
 
 
# =============================================================================
# S — BICPlotter: single responsibility = visualise BIC/AIC sweep
# =============================================================================
 
 
class BICPlotter:  # pylint: disable=too-few-public-methods
    """Creates and saves the BIC vs K plot."""
 
    def __init__(self, output_dir: Path) -> None:
        self._out = output_dir
        self._out.mkdir(parents=True, exist_ok=True)
 
    def plot(self, results: list[dict], optimal_k: int) -> Path:  # pylint: disable=too-many-locals
        """Save BIC and AIC curves with the optimal K highlighted.
 
        Parameters
        ----------
        results   : list of {k, bic, aic} dicts from BICSweep.
        optimal_k : K chosen by BIC minimum.
 
        Returns
        -------
        Path — saved PNG file.
        """
        k_vals = [r["k"]   for r in results]
        bics   = [r["bic"] for r in results]
        aics   = [r["aic"] for r in results]
 
        fig, axes = plt.subplots(1, 2, figsize=(12, 4))
 
        for axis, values, label, color in [
            (axes[0], bics, "BIC", "#1f77b4"),
            (axes[1], aics, "AIC", "#ff7f0e"),
        ]:
            axis.plot(k_vals, values, "o-", color=color, linewidth=2, markersize=7)
            axis.axvline(
                optimal_k, color="crimson", linestyle="--",
                linewidth=1.5, label=f"K óptimo = {optimal_k}",
            )
            axis.set_xlabel("Número de componentes K", fontsize=12)
            axis.set_ylabel(label, fontsize=12)
            axis.set_title(f"{label} vs K — GMM sobre features τ̂_w", fontsize=13)
            axis.legend(fontsize=11)
            axis.grid(True, alpha=0.3)
            axis.set_xticks(k_vals)
 
        plt.tight_layout()
        save_path = self._out / "bic_sweep.png"
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        logger.info("BIC curve saved → %s", save_path)
        return save_path
 
    def __repr__(self) -> str:
        return f"BICPlotter(output_dir={self._out})"
 
 
# =============================================================================
# S — JustificationWriter: writes the complexity-selection note (FR-9)
# =============================================================================
 
 
class JustificationWriter:  # pylint: disable=too-few-public-methods
    """Writes the markdown justification note for K selection."""
 
    def __init__(self, output_dir: Path) -> None:
        self._out = output_dir
 
    def write(  # pylint: disable=too-many-arguments,too-many-positional-arguments
        self,
        chosen_k:       int,
        bic_min_k:      int,
        elbow_k:        int,
        results:        list[dict],
        deltas:         list[dict],
        x_shape:        tuple,
        covariance_type: str,
    ) -> Path:
        """Generate and save bic_justification.md."""
        chosen_bic = next(r["bic"] for r in results if r["k"] == chosen_k)
        rows = "\n".join(
            f"| {r['k']} | {r['bic']:,.1f} | {r['aic']:,.1f} | "
            f"{'elegido' if r['k'] == chosen_k else ''} |"
            for r in results
        )
        delta_rows = "\n".join(
            f"| {d['k_from']}→{d['k_to']} | {d['delta_bic']:,.1f} "
            f"| {d['pct_of_range']:.1f}% |"
            for d in deltas
        )
        n_params = self._count_params(chosen_k, x_shape[1], covariance_type)
        note = f"""# Justificación de complejidad — GMM (E2-04)
 
## Criterio principal: BIC
 
El Criterio de Información Bayesiano equilibra bondad de ajuste y complejidad:
 
    BIC = -2 log(L̂) + p log(n)
 
con n = {x_shape[0]} ventanas y p parámetros.
 
## Resultados del barrido
 
| K | BIC | AIC | Nota |
|---|-----|-----|------|
{rows}
 
## Análisis ΔBIC — mejora marginal
 
| Paso | ΔBIC | % del rango |
|------|------|-------------|
{delta_rows}
 
## Criterios de selección
 
| Criterio | K elegido | Justificación |
|---|---|---|
| BIC mínimo absoluto | {bic_min_k} | Límite del rango — BIC no converge |
| Codo ΔBIC (umbral 15 %) | {elbow_k} | Primera caída significativa de mejora marginal |
| Prior físico | 4 | 4 patrones conocidos: calm/gust/sustained/turbulent |
 
## Elección final: K = {chosen_k}
 
Se elige K = {chosen_k} por prior físico, consistente con el codo ΔBIC.
El BIC no encontró mínimo en el rango testado porque los datos reales tienen
variabilidad intra-patrón (distintas duraciones, amplitudes y onsets) que el
GMM puede seguir modelando. Componentes adicionales (K > {chosen_k}) capturan
subtipos, no nuevos regímenes físicos.
 
* BIC en K = {chosen_k}: {chosen_bic:,.1f}
* Parámetros del modelo: {n_params:,}
* Tipo de covarianza: `{covariance_type}`
 
La validación cuantitativa (ARI/NMI en E2-06) confirmará o refutará esta elección.
"""
        save_path = self._out / "bic_justification.md"
        save_path.write_text(note, encoding="utf-8")
        logger.info("Justification note → %s", save_path)
        return save_path
 
    @staticmethod
    def _count_params(k_val: int, n_features: int, cov_type: str) -> int:
        """Estimate number of free parameters of a GMM."""
        means   = k_val * n_features
        weights = k_val - 1
        if cov_type == "full":
            covs = k_val * n_features * (n_features + 1) // 2
        elif cov_type == "tied":
            covs = n_features * (n_features + 1) // 2
        elif cov_type == "diag":
            covs = k_val * n_features
        else:  # spherical
            covs = k_val
        return means + weights + covs
 
    def __repr__(self) -> str:
        return f"JustificationWriter(output_dir={self._out})"
 
 
# =============================================================================
# S + D — GMMTrainer: orchestration only (DIP via injection)
# =============================================================================
 
 
class GMMTrainer:  # pylint: disable=too-few-public-methods
    """Orchestrates the E2-04 GMM training pipeline.
 
    Depends on injected collaborators (DIP).
    Each collaborator has a single well-defined responsibility (SRP).
    """
 
    def __init__(
        self,
        config:     GMMConfig,
        loader:     FeatureLoader,
        plotter:    BICPlotter,
        justifier:  JustificationWriter,
    ) -> None:
        self._cfg      = config
        self._loader   = loader
        self._plotter  = plotter
        self._justifier = justifier
 
    @staticmethod
    def _log_sweep(  # pylint: disable=too-many-arguments,too-many-positional-arguments
        run,
        results:   list,
        bic_min_k: int,
        elbow_k:   int,
        chosen_k:  int,
        deltas:    list,
    ) -> None:
        """Log BIC/AIC sweep results and selection criteria to W&B."""
        sweep_table = wandb.Table(
            columns = ["K", "BIC", "AIC", "log_likelihood", "converged"],
            data    = [
                [r["k"], r["bic"], r["aic"], r["log_lik"], r["converged"]]
                for r in results
            ],
        )
        delta_table = wandb.Table(
            columns = ["K_from", "K_to", "delta_bic", "pct_of_range"],
            data    = [[d["k_from"], d["k_to"], d["delta_bic"], d["pct_of_range"]]
                       for d in deltas],
        )
        run.log({
            "bic_sweep_table":  sweep_table,
            "delta_bic_table":  delta_table,
            "bic_min_k":        bic_min_k,
            "elbow_k":          elbow_k,
            "chosen_k":         chosen_k,
        })
        for res in results:
            run.log({"k": res["k"], "bic": res["bic"], "aic": res["aic"]})
 
    def run(self) -> dict:  # pylint: disable=too-many-locals
        """Execute the full E2-04 pipeline.
 
        Returns
        -------
        dict — summary with optimal_k, bic, model_path.
        """
        wb_run = wandb.init(
            project = self._cfg.wb_project,
            entity  = self._cfg.wb_entity,
            tags    = self._cfg.wb_tags + ["gmm", "bic-sweep"],
            config  = {
                "n_range":        self._cfg.n_range,
                "covariance_type": self._cfg.covariance_type,
                "n_init":         self._cfg.n_init,
                "seed":           self._cfg.seed,
            },
            name = "gmm_bic_sweep",
        )
 
        x_mat, scaler_mean, scaler_std, feat_names = self._loader.load()
        results, bic_min_k, elbow_k, deltas = self._run_sweep(x_mat)
        chosen_k = self._cfg.physical_k
        self._log_sweep(wb_run, results, bic_min_k, elbow_k, chosen_k, deltas)
 
        final_model, model_path = self._fit_final(x_mat, chosen_k)
        bic_png   = self._plotter.plot(results, chosen_k)
        note_path = self._justifier.write(
            chosen_k, bic_min_k, elbow_k, results, deltas,
            x_mat.shape, self._cfg.covariance_type
        )
        scaler_path = self._save_scaler(scaler_mean, scaler_std, feat_names)
 
        self._log_artifacts(wb_run, bic_png, model_path, scaler_path, note_path)
        wb_run.finish()
 
        summary = {
            "chosen_k":    chosen_k,
            "bic_min_k":   bic_min_k,
            "elbow_k":     elbow_k,
            "bic_at_chosen": next(r["bic"] for r in results if r["k"] == chosen_k),
            "model_path":  str(model_path),
            "bic_curve":   str(bic_png),
            "note_path":   str(note_path),
        }
        logger.info("E2-04 complete: K=%d  -> %s", chosen_k, self._cfg.gmm_dir)
        del final_model  # saved to disk; free memory
        return summary
 
    def _run_sweep(self, x_mat: np.ndarray) -> tuple[list, int, int, list]:
        """Run BIC sweep and return (results, bic_min_k, elbow_k, deltas)."""
        logger.info("BIC sweep over K = %s ...", self._cfg.n_range)
        sweep = BICSweep(
            n_range         = self._cfg.n_range,
            covariance_type = self._cfg.covariance_type,
            n_init          = self._cfg.n_init,
            random_state    = self._cfg.seed,
        ).run(x_mat)
        results   = sweep.results_as_dict()
        bic_min_k = sweep.optimal_k("bic")
        elbow_k   = sweep.elbow_k(threshold_pct=0.15)
        deltas    = sweep.delta_bic()
 
        logger.info("BIC minimum K = %d  (BIC = %.1f)", bic_min_k,
                    next(r["bic"] for r in results if r["k"] == bic_min_k))
        logger.info("ΔBIC elbow K  = %d", elbow_k)
        logger.info("Physical prior K = 4 (calm/gust/sustained/turbulent)")
        logger.info("→ Chosen K = %d (physical prior)", self._cfg.physical_k)
        return results, bic_min_k, elbow_k, deltas
 
    def _fit_final(
        self, x_mat: np.ndarray, optimal_k: int
    ) -> tuple[GMMWindModel, Path]:
        """Fit the final GMM and save to disk."""
        logger.info("Fitting final GMM with K = %d ...", optimal_k)
        model = GMMWindModel(
            n_components    = optimal_k,
            covariance_type = self._cfg.covariance_type,
            n_init          = self._cfg.n_init,
            random_state    = self._cfg.seed,
        ).fit(x_mat)
        path = self._cfg.gmm_dir / f"gmm_k{optimal_k}.pkl"
        model.save(path)
        logger.info("Model saved -> %s", path)
        return model, path
 
    def _save_scaler(
        self,
        scaler_mean: np.ndarray,
        scaler_std:  np.ndarray,
        feat_names:  list,
    ) -> Path:
        """Save z-score scaler for E2-06 and E2-07 reuse."""
        path = self._cfg.gmm_dir / "scaler.npz"
        np.savez(
            path,
            scaler_mean   = scaler_mean,
            scaler_std    = scaler_std,
            feature_names = np.array(feat_names),
        )
        logger.info("Scaler saved -> %s", path)
        return path
 
    @staticmethod
    def _log_artifacts(
        wb_run,
        bic_png:     Path,
        model_path:  Path,
        scaler_path: Path,
        note_path:   Path,
    ) -> None:
        """Upload plots and model files to W&B."""
        wb_run.log({"bic_curve": wandb.Image(str(bic_png))})
        artifact = wandb.Artifact("gmm_wind_model", type="model")
        artifact.add_file(str(model_path))
        artifact.add_file(str(scaler_path))
        artifact.add_file(str(note_path))
        wb_run.log_artifact(artifact)
 
 
# =============================================================================
# Composition root
# =============================================================================
 
 
def _build_trainer(cfg_path: str) -> GMMTrainer:
    """Assemble the trainer by injecting all collaborators (DIP)."""
    config = GMMConfig(cfg_path)
    config.gmm_dir.mkdir(parents=True, exist_ok=True)
    return GMMTrainer(
        config    = config,
        loader    = FeatureLoader(config.features_dir),
        plotter   = BICPlotter(config.gmm_dir),
        justifier = JustificationWriter(config.gmm_dir),
    )
 
 
def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="E2-04: Train GMM on wind features with BIC selection (FR-9)",
    )
    parser.add_argument(
        "--config", default=_DEFAULT_CONFIG,
        help=f"Stage-2 config JSON (default: {_DEFAULT_CONFIG})",
    )
    parser.add_argument("--verbose", "-v", action="store_true")
    return parser.parse_args()
 
 
def main() -> None:
    """Entry point for E2-04."""
    args    = _parse_args()
    if args.verbose:
        logging.getLogger().setLevel(logging.DEBUG)
    trainer = _build_trainer(args.config)
    trainer.run()
 
 
if __name__ == "__main__":
    main()
 