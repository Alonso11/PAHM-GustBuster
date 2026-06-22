# Version: 1.0.0
# Co-authored-by: Fabián Alonso Gómez Quesada <Alonso11> and GLM (opencode-go/glm-5.1)

"""Configuration loader for Stage 1.

Reads ``configs/stage1_config.json`` and exposes a typed ``Stage1Config``
dataclass.  All hyperparameters, paths and training options are
centralized here so that no magic numbers appear in training or
evaluation scripts.
"""

import json
import os
from dataclasses import dataclass, field

DEFAULT_CONFIG_PATH = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "configs",
    "stage1_config.json",
)


def resolve_device(device: str) -> str:
    """Resolve 'auto' to actual device, otherwise return as-is."""
    if device != "auto":
        return device
    try:
        from env_utils import get_device
        return str(get_device())
    except ImportError:
        return "cpu"


@dataclass
class DataConfig:
    """Dataset and split parameters."""
    data_dir: str = "data/data"
    splits_path: str = "results/stage1/splits.json"
    train_ratio: float = 0.70
    val_ratio: float = 0.15
    test_ratio: float = 0.15
    normalize_angles: bool = True
    min_angle: int = -120
    max_angle: int = 120
    prepadding: int = 1500
    extension: str | None = None
    batch_size: int = 1


@dataclass
class ModelConfig:
    """Model architecture parameters."""
    cell_type: str = "gru"
    hidden_size: int = 64
    num_layers: int = 1
    window_size: int = 100
    use_residual: bool = False
    freeze_physics: bool = True
    tbptt_window: int = 0
    physics_checkpoint: str | None = None
    device: str = "auto"


@dataclass
class TrainingConfig:
    """Training hyperparameters."""
    learning_rate: float = 1e-3
    weight_decay: float = 1e-5
    num_epochs: int = 100
    warmup_epochs: int = 20
    patience: int = 15
    grad_clip_max_norm: float = 1.0


@dataclass
class LossConfig:
    """Regularized loss weights."""
    lambda_1: float = 1.0
    lambda_2: float = 0.01
    lambda_sup: float = 0.0          # peso de la supervisión sintética (0 = off)
    n_synthetic: int = 64            # nº total de trayectorias sintéticas (se reparte por longitud)
    synthetic_seq_lens: list = field(default_factory=lambda: [600])  # longitudes a entrenar
    synthetic_pretrain_steps: int = 0  # pasos de pre-entrenamiento supervisado (0 = off)
    synthetic_pretrain_lr: float = 3e-3


@dataclass
class ODEConfig:
    """ODE solver parameters."""
    dt: float = 0.02


@dataclass
class Stage1Config:
    """Full configuration for Stage 1."""
    seed: int = 425
    data: DataConfig = field(default_factory=DataConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    loss: LossConfig = field(default_factory=LossConfig)
    ode: ODEConfig = field(default_factory=ODEConfig)
    checkpoint_dir: str = "results/stage1/checkpoints"
    results_dir: str = "results/stage1"


def load_config(path=None):
    """Load configuration from JSON and return a Stage1Config instance."""
    if path is None:
        path = DEFAULT_CONFIG_PATH

    with open(path, "r") as f:
        raw = json.load(f)

    cfg = Stage1Config()
    cfg.seed = raw.get("seed", cfg.seed)
    cfg.checkpoint_dir = raw.get("checkpoint_dir", cfg.checkpoint_dir)
    cfg.results_dir = raw.get("results_dir", cfg.results_dir)

    cfg.data = DataConfig(
        data_dir=raw.get("data_dir", cfg.data.data_dir),
        splits_path=raw.get("splits_path", cfg.data.splits_path),
        train_ratio=raw.get("train_ratio", cfg.data.train_ratio),
        val_ratio=raw.get("val_ratio", cfg.data.val_ratio),
        test_ratio=raw.get("test_ratio", cfg.data.test_ratio),
        normalize_angles=raw.get("normalize_angles", cfg.data.normalize_angles),
        min_angle=raw.get("min_angle", cfg.data.min_angle),
        max_angle=raw.get("max_angle", cfg.data.max_angle),
        prepadding=raw.get("prepadding", cfg.data.prepadding),
        extension=raw.get("extension", cfg.data.extension),
        batch_size=raw.get("batch_size", cfg.data.batch_size),
    )

    cfg.model = ModelConfig(
        cell_type=raw.get("cell_type", cfg.model.cell_type),
        hidden_size=raw.get("hidden_size", cfg.model.hidden_size),
        num_layers=raw.get("num_layers", cfg.model.num_layers),
        window_size=raw.get("window_size", cfg.model.window_size),
        use_residual=raw.get("use_residual", cfg.model.use_residual),
        freeze_physics=raw.get("freeze_physics", cfg.model.freeze_physics),
        tbptt_window=raw.get("tbptt_window", cfg.model.tbptt_window),
        physics_checkpoint=raw.get("physics_checkpoint", cfg.model.physics_checkpoint),
        device=resolve_device(raw.get("device", cfg.model.device)),
    )

    cfg.training = TrainingConfig(
        learning_rate=raw.get("learning_rate", cfg.training.learning_rate),
        weight_decay=raw.get("weight_decay", cfg.training.weight_decay),
        num_epochs=raw.get("num_epochs", cfg.training.num_epochs),
        warmup_epochs=raw.get("warmup_epochs", cfg.training.warmup_epochs),
        patience=raw.get("patience", cfg.training.patience),
        grad_clip_max_norm=raw.get("grad_clip_max_norm", cfg.training.grad_clip_max_norm),
    )

    cfg.loss = LossConfig(
        lambda_1=raw.get("lambda_1", cfg.loss.lambda_1),
        lambda_2=raw.get("lambda_2", cfg.loss.lambda_2),
        lambda_sup=raw.get("lambda_sup", cfg.loss.lambda_sup),
        n_synthetic=raw.get("n_synthetic", cfg.loss.n_synthetic),
        synthetic_seq_lens=raw.get(
            "synthetic_seq_lens",
            [raw["synthetic_seq_len"]] if "synthetic_seq_len" in raw
            else cfg.loss.synthetic_seq_lens),
        synthetic_pretrain_steps=raw.get("synthetic_pretrain_steps", cfg.loss.synthetic_pretrain_steps),
        synthetic_pretrain_lr=raw.get("synthetic_pretrain_lr", cfg.loss.synthetic_pretrain_lr),
    )

    cfg.ode = ODEConfig(
        dt=raw.get("dt", cfg.ode.dt),
    )

    return cfg


if __name__ == "__main__":
    cfg = load_config()
    print(f"Seed: {cfg.seed}")
    print(f"Data dir: {cfg.data.data_dir}")
    print(f"Cell type: {cfg.model.cell_type}")
    print(f"Hidden size: {cfg.model.hidden_size}")
    print(f"Window size: {cfg.model.window_size}")
    print(f"Device: {cfg.model.device}")
    print(f"LR: {cfg.training.learning_rate}")
    print(f"Lambda 1: {cfg.loss.lambda_1}, Lambda 2: {cfg.loss.lambda_2}")
    print(f"Freeze physics: {cfg.model.freeze_physics}")
    print(f"Checkpoints: {cfg.checkpoint_dir}")