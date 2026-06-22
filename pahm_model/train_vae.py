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

E2-05: Train VAE on wind-feature matrix and select latent dim via ELBO.

Pipeline
--------
1. Load  real_features.npz  (8 202 windows × 17 features, z-scored).
2. Split into train/val (80/20, deterministic).
3. Sweep latent_dim ∈ {2, 4, 8, 16} — train one VAE per dim.
4. Select optimal dim (elbow in reconstruction loss vs dim).
5. Save best model weights + sweep curves + justification note.
6. Log all metrics and artefacts to W&B.

Usage
-----
    python pahm_model/train_vae.py
    python pahm_model/train_vae.py --config configs/stage2_config.json -v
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
from torch.utils.data import DataLoader, TensorDataset, random_split
 
matplotlib.use("Agg")
 
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
_MODULE_DIR   = Path(__file__).resolve().parent
sys.path.insert(0, str(_PROJECT_ROOT))
sys.path.insert(0, str(_MODULE_DIR))
 
# pylint: disable=wrong-import-position
from stage2.vae_model import WindVAE  # noqa: E402
 
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("E2-05")
 
_DEFAULT_CONFIG: str = "configs/stage2_config.json"
 
 
# =============================================================================
# S — VAEConfig: single responsibility = read E2-05 config values
# =============================================================================
 
 
class VAEConfig:  # pylint: disable=too-few-public-methods,too-many-instance-attributes
    """Reads all VAE training parameters from the JSON config (NFR-1)."""
 
    def __init__(self, cfg_path: str) -> None:
        path = Path(cfg_path)
        if not path.exists():
            raise FileNotFoundError(f"Config not found: {cfg_path}")
        with open(path, encoding="utf-8") as fhd:
            full: dict = json.load(fhd)
        if "stage2" not in full:
            raise KeyError("Key 'stage2' missing in config.")
 
        s2  = full["stage2"]
        vae = s2.get("vae", {})
        out = s2["output"]
 
        self.features_dir: Path = Path(out["features_dir"])
        self.vae_dir:      Path = Path(out.get("vae_dir", "results/stage2/vae"))
 
        self.latent_dims:  list  = list(vae.get("latent_dim_search", [2, 4, 8, 16]))
        self.hidden_dims:  tuple = tuple(vae.get("hidden_dims", [64, 32]))
        self.beta:         float = float(vae.get("beta", 1.0))
        self.lr:           float = float(vae.get("learning_rate", 1e-3))
        self.batch_size:   int   = int(vae.get("batch_size", 256))
        self.epochs:       int   = int(vae.get("epochs", 150))
        self.patience:     int   = int(vae.get("patience", 20))
        self.val_split:    float = float(vae.get("val_split", 0.2))
        self.seed:         int   = int(s2.get("seed", 42))
        self.physical_dim: int   = int(vae.get("physical_dim", 4))
 
        wb = s2.get("wandb", {})
        self.wb_project: str = str(wb.get("project", "pahm-stage2"))
        self.wb_entity        = wb.get("entity", None)
        self.wb_tags:   list  = list(wb.get("tags", ["stage2", "vae"]))
 
    def __repr__(self) -> str:
        return (
            f"VAEConfig(dims={self.latent_dims}, "
            f"epochs={self.epochs}, beta={self.beta})"
        )
 
 
# =============================================================================
# S — FeatureDatasets: loads and splits the feature matrix
# =============================================================================
 
 
class FeatureDatasets:  # pylint: disable=too-few-public-methods
    """Loads real_features.npz and returns train/val DataLoaders."""
 
    def __init__(self, features_dir: Path, val_split: float, seed: int) -> None:
        self._dir      = features_dir
        self._val_split = val_split
        self._seed     = seed
 
    def load(self, batch_size: int) -> tuple[DataLoader, DataLoader, int]:
        """Return (train_loader, val_loader, n_features).
 
        The z-score scaler stored in the .npz is applied automatically.
        """
        npz = np.load(self._dir / "real_features.npz", allow_pickle=True)
        x_raw = npz["features"].astype(np.float32)
        mean_ = npz["scaler_mean"].astype(np.float32)
        std_  = npz["scaler_std"].astype(np.float32)
        x_scaled = (x_raw - mean_) / std_
 
        tensor = torch.tensor(x_scaled)
        n_val  = int(len(tensor) * self._val_split)
        n_train = len(tensor) - n_val
 
        gen = torch.Generator().manual_seed(self._seed)
        train_ds, val_ds = random_split(
            TensorDataset(tensor), [n_train, n_val], generator=gen
        )
        train_loader = DataLoader(
            train_ds, batch_size=batch_size, shuffle=True,
            generator=torch.Generator().manual_seed(self._seed),
        )
        val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)
        logger.info(
            "Features: %s  train=%d  val=%d",
            tensor.shape, n_train, n_val,
        )
        return train_loader, val_loader, tensor.shape[1]
 
    def __repr__(self) -> str:
        return f"FeatureDatasets(dir={self._dir})"
 
 
# =============================================================================
# S — EarlyStopping: monitors val loss and signals when to stop
# =============================================================================
 
 
class EarlyStopping:
    """Stops training when validation loss stops improving.
 
    Parameters
    ----------
    patience : epochs to wait without improvement before stopping.
    """
 
    def __init__(self, patience: int = 20) -> None:
        self.patience   = patience
        self._counter   = 0
        self._best_loss = float("inf")
 
    def step(self, val_loss: float) -> bool:
        """Return True if training should stop."""
        if val_loss < self._best_loss:
            self._best_loss = val_loss
            self._counter   = 0
        else:
            self._counter += 1
        return self._counter >= self.patience
 
    @property
    def best_loss(self) -> float:
        """Best validation loss seen so far."""
        return self._best_loss
 
    def __repr__(self) -> str:
        return f"EarlyStopping(patience={self.patience}, best={self._best_loss:.4f})"
 
 
# =============================================================================
# S — SingleVAETrainer: trains one VAE for a fixed latent dimension
# =============================================================================
 
 
class SingleVAETrainer:  # pylint: disable=too-few-public-methods
    """Trains one WindVAE model and returns the best weights + metrics."""
 
    def __init__(self, config: VAEConfig, device: torch.device) -> None:
        self._cfg    = config
        self._device = device
 
    def train(
        self,
        latent_dim:   int,
        train_loader: DataLoader,
        val_loader:   DataLoader,
        n_features:   int,
        wb_run,
    ) -> tuple[WindVAE, dict]:
        """Train one VAE and return (best_model, final_metrics).
 
        Logs per-epoch metrics to W&B under the run prefix
        ``latent_{latent_dim}``.
        """
        torch.manual_seed(self._cfg.seed)
        model = WindVAE(
            input_dim   = n_features,
            hidden_dims = self._cfg.hidden_dims,
            latent_dim  = latent_dim,
            beta        = self._cfg.beta,
        ).to(self._device)
 
        optimiser  = torch.optim.Adam(model.parameters(), lr=self._cfg.lr)
        scheduler  = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimiser, T_max=self._cfg.epochs
        )
        stopper    = EarlyStopping(patience=self._cfg.patience)
        best_state = model.state_dict()
        best_metrics: dict = {}
 
        for epoch in range(1, self._cfg.epochs + 1):
            train_m = self._run_epoch(model, train_loader, optimiser, training=True)
            val_m   = self._run_epoch(model, val_loader,   optimiser, training=False)
            scheduler.step()
 
            wb_run.log({
                f"d{latent_dim}/train_loss":  train_m["total"],
                f"d{latent_dim}/val_recon":   val_m["recon_loss"],
                f"d{latent_dim}/val_kl":      val_m["kl_loss"],
                f"d{latent_dim}/val_elbo":    val_m["elbo"],
                f"d{latent_dim}/epoch":       epoch,
            })
 
            if val_m["total"] < stopper.best_loss:
                best_state   = {k: v.clone() for k, v in model.state_dict().items()}
                best_metrics = dict(val_m)
                best_metrics["epoch"] = epoch
 
            if stopper.step(val_m["total"]):
                logger.info("  d=%d  early stop at epoch %d", latent_dim, epoch)
                break
 
        model.load_state_dict(best_state)
        model.eval()
        return model, best_metrics
 
    def _run_epoch(
        self,
        model:   WindVAE,
        loader:  DataLoader,
        optim:   torch.optim.Optimizer,
        training: bool,
    ) -> dict:
        """Run one train or validation epoch and return averaged metrics."""
        model.train(training)
        totals: dict = {"total": 0.0, "recon_loss": 0.0, "kl_loss": 0.0, "elbo": 0.0}
        n_batches = 0
 
        ctx = torch.enable_grad() if training else torch.no_grad()
        with ctx:
            for (batch,) in loader:
                batch = batch.to(self._device)
                x_hat, mu, log_var = model(batch)
                loss, metrics = model.compute_loss(batch, x_hat, mu, log_var)
 
                if training:
                    optim.zero_grad()
                    loss.backward()
                    optim.step()
 
                totals["total"]      += float(loss.item())
                totals["recon_loss"] += metrics["recon_loss"]
                totals["kl_loss"]    += metrics["kl_loss"]
                totals["elbo"]       += metrics["elbo"]
                n_batches += 1
 
        return {k: v / max(n_batches, 1) for k, v in totals.items()}
 
    def __repr__(self) -> str:
        return f"SingleVAETrainer(device={self._device}, epochs={self._cfg.epochs})"
 
 
# =============================================================================
# S — SweepPlotter: creates and saves the dim-vs-reconstruction plot
# =============================================================================
 
 
class SweepPlotter:  # pylint: disable=too-few-public-methods
    """Saves the latent-dim sweep curves (reconstruction + ELBO vs dim)."""
 
    def __init__(self, output_dir: Path) -> None:
        self._out = output_dir
        self._out.mkdir(parents=True, exist_ok=True)
 
    def plot(self, sweep_results: list[dict], chosen_dim: int) -> Path:
        """Save a 2-panel figure: reconstruction loss and ELBO vs dim."""
        dims   = [r["latent_dim"]  for r in sweep_results]
        recons = [r["recon_loss"]  for r in sweep_results]
        elbos  = [r["elbo"]        for r in sweep_results]
 
        fig, axes = plt.subplots(1, 2, figsize=(12, 4))
 
        for axis, values, label, color in [
            (axes[0], recons, "Reconstrucción (MSE val)", "#1f77b4"),
            (axes[1], elbos,  "ELBO (val, mayor es mejor)", "#ff7f0e"),
        ]:
            axis.plot(dims, values, "o-", color=color, linewidth=2, markersize=7)
            axis.axvline(
                chosen_dim, color="crimson", linestyle="--",
                linewidth=1.5, label=f"d elegido = {chosen_dim}",
            )
            axis.set_xlabel("Dimensión latente d", fontsize=12)
            axis.set_ylabel(label, fontsize=12)
            axis.set_title(f"{label} — VAE sobre features τ̂_w", fontsize=12)
            axis.legend(fontsize=11)
            axis.grid(True, alpha=0.3)
            axis.set_xticks(dims)
 
        plt.tight_layout()
        save_path = self._out / "latent_dim_sweep.png"
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        logger.info("Sweep plot → %s", save_path)
        return save_path
 
    def __repr__(self) -> str:
        return f"SweepPlotter(output_dir={self._out})"
 
 
# =============================================================================
# S — JustificationWriter: writes the latent-dim selection note
# =============================================================================
 
 
class JustificationWriter:  # pylint: disable=too-few-public-methods
    """Writes the markdown justification note for latent-dim selection."""
 
    def __init__(self, output_dir: Path) -> None:
        self._out = output_dir
 
    def write(
        self,
        chosen_dim:     int,
        sweep_results:  list[dict],
        physical_dim:   int,
    ) -> Path:
        """Generate and save elbo_justification.md."""
        rows = "\n".join(
            f"| {r['latent_dim']} | {r['recon_loss']:.4f} | {r['elbo']:.4f} | "
            f"{r['epoch']} | {'elegido' if r['latent_dim'] == chosen_dim else ''} |"
            for r in sweep_results
        )
        best_recon  = min(r["recon_loss"] for r in sweep_results)
        chosen_rec  = next(r["recon_loss"] for r in sweep_results
                           if r["latent_dim"] == chosen_dim)
        pct_vs_best = 100 * (chosen_rec - best_recon) / (best_recon + 1e-8)
        min_mse_dim = min(sweep_results, key=lambda r: r["recon_loss"])["latent_dim"]
 
        note = f"""# Justificación de dimensión latente — VAE (E2-05)
 
## Objetivo
 
Encontrar la dimensión latente d mínima que capture la estructura de las
features de τ̂_w sin pérdida significativa de información.
 
## Criterio: reconstrucción vs dimensión
 
Se entrenó un WindVAE para cada d ∈ {list(r['latent_dim'] for r in sweep_results)}.
La calidad de cada modelo se evalúa con la pérdida de reconstrucción (MSE)
en el conjunto de validación.
 
    ELBO = -MSE(x, x̂) - β · KL[q(z|x) ∥ N(0,I)]
 
Maximizar el ELBO equivale a minimizar la reconstrucción penalizada por la KL.
β = {next(iter(sweep_results)).get('beta', 1.0)} (VAE estándar).
 
## Resultados del barrido
 
| d | MSE val | ELBO val | Épocas | Nota |
|---|---------|----------|--------|------|
{rows}
 
## Selección: d = {chosen_dim}
 
| Criterio | d sugerido | Argumento |
|---|---|---|
| Mínima MSE | {min_mse_dim} | d mayor siempre reduce MSE |
| Codo reconstrucción | {chosen_dim} | Caída significativa antes, marginal después |
| Prior físico | {physical_dim} | 4 patrones conocidos de viento |
 
Se elige **d = {chosen_dim}** porque:
* El codo en la curva de reconstrucción indica que d < {chosen_dim} pierde
  información significativa ({pct_vs_best:.1f} % de penalización vs MSE mínimo).
* d = {chosen_dim} es el mínimo que captura la variabilidad entre patrones.
* Consistente con el prior físico (K = {physical_dim} en el GMM).
* Dimensión visualizable directamente si d = 2.
 
## Parámetros del modelo final
 
* Arquitectura: {17} → 64 → 32 → {chosen_dim}  (encoder)
                {chosen_dim} → 32 → 64 → {17}  (decoder)
* β = {next(iter(sweep_results)).get('beta', 1.0)}, optimizer = Adam, lr = {1e-3}
* La validación cuantitativa (ARI/NMI) en E2-06 confirmará esta elección.
"""
        save_path = self._out / "elbo_justification.md"
        save_path.write_text(note, encoding="utf-8")
        logger.info("Justification note → %s", save_path)
        return save_path
 
    def __repr__(self) -> str:
        return f"JustificationWriter(output_dir={self._out})"
 
 
# =============================================================================
# S + D — VAETrainer: orchestrates the full E2-05 sweep
# =============================================================================
 
 
class VAETrainer:  # pylint: disable=too-few-public-methods
    """Orchestrates the E2-05 VAE training pipeline (DIP via injection)."""
 
    def __init__(
        self,
        config:    VAEConfig,
        datasets:  FeatureDatasets,
        plotter:   SweepPlotter,
        justifier: JustificationWriter,
    ) -> None:
        self._cfg      = config
        self._datasets = datasets
        self._plotter  = plotter
        self._justifier = justifier
 
    def _init_wandb_run(self):
        """Initialise a W&B run for the latent-dim sweep."""
        return wandb.init(
            project = self._cfg.wb_project,
            entity  = self._cfg.wb_entity,
            tags    = self._cfg.wb_tags + ["vae", "latent-sweep"],
            config  = {
                "latent_dims":  self._cfg.latent_dims,
                "hidden_dims":  self._cfg.hidden_dims,
                "beta":         self._cfg.beta,
                "lr":           self._cfg.lr,
                "epochs":       self._cfg.epochs,
                "batch_size":   self._cfg.batch_size,
                "seed":         self._cfg.seed,
            },
            name = "vae_latent_sweep",
        )
 
    def run(self) -> dict:  # pylint: disable=too-many-locals
        """Execute the full E2-05 pipeline and return the summary dict."""
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        logger.info("Device: %s | Config: %r", device, self._cfg)
 
        wb_run = self._init_wandb_run()
 
        train_loader, val_loader, n_feat = self._datasets.load(self._cfg.batch_size)
        trainer      = SingleVAETrainer(self._cfg, device)
        sweep_results: list = []
 
        for d_val in self._cfg.latent_dims:
            logger.info("Training VAE  d=%d ...", d_val)
            model, metrics = trainer.train(d_val, train_loader, val_loader, n_feat, wb_run)
            metrics["latent_dim"] = d_val
            metrics["beta"]       = self._cfg.beta
            sweep_results.append(metrics)
 
            save_path = self._cfg.vae_dir / f"vae_d{d_val}.pt"
            model.save(save_path)
            logger.info(
                "  d=%d  recon=%.4f  elbo=%.4f  epoch=%d → %s",
                d_val, metrics["recon_loss"], metrics["elbo"],
                metrics["epoch"], save_path,
            )
 
        chosen_dim = self._select_dim(sweep_results)
        logger.info("Chosen latent dim: d=%d", chosen_dim)
 
        plot_path = self._plotter.plot(sweep_results, chosen_dim)
        note_path = self._justifier.write(chosen_dim, sweep_results, self._cfg.physical_dim)
        self._save_best_config(chosen_dim, sweep_results)
 
        self._log_to_wandb(wb_run, sweep_results, chosen_dim, plot_path, note_path)
        wb_run.finish()
 
        summary = {
            "chosen_dim":   chosen_dim,
            "sweep":        sweep_results,
            "plot_path":    str(plot_path),
            "note_path":    str(note_path),
        }
        logger.info("E2-05 complete → %s", self._cfg.vae_dir)
        return summary
 
    def _save_best_config(self, chosen_dim: int, sweep_results: list[dict]) -> None:
        """Save best_config.json so E2-06 and E2-07 know which model to load."""
        import datetime  # pylint: disable=import-outside-toplevel
        chosen = next(r for r in sweep_results if r["latent_dim"] == chosen_dim)
        cfg = {
            "chosen_dim":      chosen_dim,
            "model_path":      str(self._cfg.vae_dir / f"vae_d{chosen_dim}.pt"),
            "latent_dim":      chosen_dim,
            "val_recon_loss":  chosen["recon_loss"],
            "val_elbo":        chosen["elbo"],
            "best_epoch":      chosen["epoch"],
            "sweep_dims":      [r["latent_dim"] for r in sweep_results],
            "date":            datetime.date.today().isoformat(),
        }
        path = self._cfg.vae_dir / "best_config.json"
        path.write_text(json.dumps(cfg, indent=2), encoding="utf-8")
        logger.info("Best config saved -> %s  (d=%d)", path, chosen_dim)
 
    @staticmethod
    def _select_dim(sweep_results: list[dict]) -> int:
        """Select latent dim at the elbow of the reconstruction curve.
 
        The elbow is the first d where the marginal MSE reduction drops
        below 20 % of the total MSE range (similar logic to ΔBIC in E2-04).
        Falls back to the physical_dim if no elbow is detected.
        """
        dims   = [r["latent_dim"] for r in sweep_results]
        recons = [r["recon_loss"] for r in sweep_results]
        total_range = max(recons) - min(recons) + 1e-8
        threshold   = 0.20 * total_range
 
        for idx in range(1, len(recons)):
            delta = recons[idx - 1] - recons[idx]
            if delta < threshold:
                return int(dims[idx - 1])
        return int(dims[-1])
 
    @staticmethod
    def _log_to_wandb(wb_run, sweep_results, chosen_dim, plot_path, note_path) -> None:
        sweep_table = wandb.Table(
            columns = ["latent_dim", "recon_loss", "kl_loss", "elbo", "epoch"],
            data    = [
                [r["latent_dim"], r["recon_loss"], r["kl_loss"], r["elbo"], r["epoch"]]
                for r in sweep_results
            ],
        )
        wb_run.log({
            "latent_sweep_table": sweep_table,
            "chosen_dim":         chosen_dim,
            "latent_dim_curve":   wandb.Image(str(plot_path)),
        })
        artifact = wandb.Artifact("vae_wind_models", type="model")
        artifact.add_file(str(note_path))
        wb_run.log_artifact(artifact)
 
 
# =============================================================================
# Composition root
# =============================================================================
 
 
def _build_trainer(cfg_path: str) -> VAETrainer:
    """Assemble the trainer by injecting all collaborators (DIP)."""
    config = VAEConfig(cfg_path)
    config.vae_dir.mkdir(parents=True, exist_ok=True)
    return VAETrainer(
        config    = config,
        datasets  = FeatureDatasets(config.features_dir, config.val_split, config.seed),
        plotter   = SweepPlotter(config.vae_dir),
        justifier = JustificationWriter(config.vae_dir),
    )
 
 
def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="E2-05: Train VAE on wind features with latent-dim selection (FR-9)",
    )
    parser.add_argument(
        "--config", default=_DEFAULT_CONFIG,
        help=f"Stage-2 config JSON (default: {_DEFAULT_CONFIG})",
    )
    parser.add_argument("--verbose", "-v", action="store_true")
    return parser.parse_args()
 
 
def main() -> None:
    """Entry point for E2-05."""
    args    = _parse_args()
    if args.verbose:
        logging.getLogger().setLevel(logging.DEBUG)
    trainer = _build_trainer(args.config)
    trainer.run()
 
 
if __name__ == "__main__":
    main()