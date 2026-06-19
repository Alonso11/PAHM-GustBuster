"""Shared helpers for Alejandro's Stage 0 Qbert DQN scripts."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any


def load_config(path: str | Path) -> dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as handle:
        return json.load(handle)


def ensure_local_dirs(config: dict[str, Any]) -> None:
    for raw_path in config.get("paths", {}).values():
        path = Path(raw_path)
        if path.suffix:
            path.parent.mkdir(parents=True, exist_ok=True)
        else:
            path.mkdir(parents=True, exist_ok=True)


def configure_runtime_dirs(base_dir: str | Path = "Etapa0_Alejandro/alejandro_qbert") -> dict[str, str]:
    """Point runtime caches at project-local generated directories."""
    base_path = Path(base_dir)
    cache_dir = base_path / "cache"
    matplotlib_dir = cache_dir / "matplotlib"
    xdg_cache_dir = cache_dir / "xdg"
    matplotlib_dir.mkdir(parents=True, exist_ok=True)
    xdg_cache_dir.mkdir(parents=True, exist_ok=True)

    os.environ.setdefault("MPLCONFIGDIR", str(matplotlib_dir))
    os.environ.setdefault("XDG_CACHE_HOME", str(xdg_cache_dir))
    return {"MPLCONFIGDIR": os.environ["MPLCONFIGDIR"], "XDG_CACHE_HOME": os.environ["XDG_CACHE_HOME"]}


def configure_ale_roms(base_dir: str | Path = ".") -> str | None:
    """Use AutoROM's ROM directory when ALE_ROMS_DIR is not already set."""
    current = os.environ.get("ALE_ROMS_DIR")
    if current and (Path(current) / "qbert.bin").exists():
        return current

    search_root = Path(base_dir)
    candidates = [
        *search_root.glob(".venv/lib/python*/site-packages/AutoROM/roms"),
        *Path(".").glob(".venv/lib/python*/site-packages/AutoROM/roms"),
    ]
    for candidate in candidates:
        if (candidate / "qbert.bin").exists():
            os.environ["ALE_ROMS_DIR"] = str(candidate)
            return str(candidate)
    return None


def register_ale_envs() -> str:
    """Register ALE env ids such as QbertNoFrameskip-v4 with Gymnasium."""
    import ale_py
    import gymnasium as gym

    if hasattr(gym, "register_envs"):
        gym.register_envs(ale_py)
        return "registered_with_gymnasium"
    return "gymnasium_register_envs_not_available"


def make_train_env(config: dict[str, Any]):
    """Create the SB3 Atari env with standard preprocessing and frame stacking."""
    configure_runtime_dirs()
    configure_ale_roms()
    register_ale_envs()

    from stable_baselines3.common.env_util import make_atari_env
    from stable_baselines3.common.vec_env import VecFrameStack

    env = make_atari_env(
        config["train_env_id"],
        n_envs=int(config.get("n_envs", 1)),
        seed=int(config.get("seed", 0)),
    )
    return VecFrameStack(env, n_stack=int(config.get("frame_stack", 4)))
