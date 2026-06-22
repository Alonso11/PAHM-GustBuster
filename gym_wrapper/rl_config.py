"""Configuration loader for Stage 3 (RL training).

Reads ``configs/stage3_config.json`` and exposes a typed ``Stage3Config``
dataclass.  All algorithm hyperparameters, training options and paths are
centralised here so that no hardcoded values appear in training or
evaluation scripts (NFR-1 / L5.1).
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from typing import Any

DEFAULT_CONFIG_PATH = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "configs",
    "stage3_config.json",
)


def resolve_path(path: str, config_dir: str | None = None) -> str:
    """Resolve a possibly-relative path against a config directory.

    If the path is absolute it is returned as-is; otherwise it is
    joined with *config_dir* (default: the directory of the config file).
    """
    if os.path.isabs(path):
        return path
    base = config_dir or os.path.dirname(DEFAULT_CONFIG_PATH)
    return os.path.normpath(os.path.join(base, path))


@dataclass
class AlgoHyperparameters:
    """Hyperparameters for a single RL algorithm (PPO / SAC / A2C)."""

    policy: str = "MlpPolicy"
    n_steps: int | None = None
    batch_size: int | None = None
    n_epochs: int | None = None
    gamma: float = 0.99
    gae_lambda: float | None = None
    clip_range: float | None = None
    ent_coef: float | str = 0.01
    learning_rate: float = 3e-4
    buffer_size: int | None = None
    tau: float | None = None


@dataclass
class Stage3Config:
    """Full configuration for Stage 3 (RL training)."""

    algo: str = "ppo"
    total_timesteps: int = 500_000
    n_envs: int = 4
    seed: int = 42
    checkpoint_freq: int = 25_000
    eval_freq: int = 10_000
    max_episode_len: int = 4_000

    hyperparameters: dict[str, AlgoHyperparameters] = field(default_factory=dict)

    def hparams(self, algo: str | None = None) -> AlgoHyperparameters:
        """Return the hyperparameters for the given algorithm (or *algo*)."""
        key = algo or self.algo
        return self.hyperparameters.get(key, AlgoHyperparameters())


def _build_hparams(raw: dict[str, Any]) -> dict[str, AlgoHyperparameters]:
    """Build the nested hyperparameter dict from raw JSON."""
    result: dict[str, AlgoHyperparameters] = {}
    for algo_key, hraw in raw.get("hyperparameters", {}).items():
        result[algo_key] = AlgoHyperparameters(
            policy=hraw.get("policy", "MlpPolicy"),
            n_steps=hraw.get("n_steps"),
            batch_size=hraw.get("batch_size"),
            n_epochs=hraw.get("n_epochs"),
            gamma=hraw.get("gamma", 0.99),
            gae_lambda=hraw.get("gae_lambda"),
            clip_range=hraw.get("clip_range"),
            ent_coef=hraw.get("ent_coef", 0.01),
            learning_rate=hraw.get("learning_rate", 3e-4),
            buffer_size=hraw.get("buffer_size"),
            tau=hraw.get("tau"),
        )
    return result


def load_config(path: str | None = None) -> Stage3Config:
    """Load Stage 3 config from a JSON file and return a ``Stage3Config``.

    Args:
        path: Path to the JSON config file.  If ``None``, the default
              location ``configs/stage3_config.json`` is used.

    Returns:
        A fully-populated ``Stage3Config`` instance.
    """
    if path is None:
        path = DEFAULT_CONFIG_PATH

    with open(path) as f:
        raw = json.load(f)

    cfg = Stage3Config(
        algo=raw.get("algo", "ppo"),
        total_timesteps=raw.get("total_timesteps", 500_000),
        n_envs=raw.get("n_envs", 4),
        seed=raw.get("seed", 42),
        checkpoint_freq=raw.get("checkpoint_freq", 25_000),
        eval_freq=raw.get("eval_freq", 10_000),
        max_episode_len=raw.get("max_episode_len", 4_000),
        hyperparameters=_build_hparams(raw),
    )

    return cfg


if __name__ == "__main__":
    cfg = load_config()
    print(f"Algo:             {cfg.algo}")
    print(f"Total timesteps:  {cfg.total_timesteps}")
    print(f"N envs:           {cfg.n_envs}")
    print(f"Seed:             {cfg.seed}")
    print(f"Checkpoint freq:  {cfg.checkpoint_freq}")
    print(f"Eval freq:        {cfg.eval_freq}")
    print(f"Max episode len:  {cfg.max_episode_len}")
    for ak, ah in cfg.hyperparameters.items():
        print(f"  [{ak}] policy={ah.policy} lr={ah.learning_rate} gamma={ah.gamma}")
