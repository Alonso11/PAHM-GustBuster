"""Barrido empirico de hiperparametros para Boxing DQN (Etapa 0).

Lee ``configs/sweep_configs.json`` y ejecuta un entrenamiento corto por cada
configuracion, registrando cada corrida en W&B con un ``run_name`` distinto.
Esto formaliza y automatiza el sweep que antes se hacia manualmente.

Las 5 configuraciones varian un solo hiperparametro a la vez con respecto a
la linea base, permitiendo aislar el efecto causal de cada uno sobre la
estabilidad del entrenamiento.

Uso::

    cd Etapa0_Fabian/fabian_boxing
    uv run python scripts/sweep.py
    uv run python scripts/sweep.py --config configs/sweep_configs.json --timesteps 20000
"""

import argparse
import json
import os
import sys
from typing import Any

# Hacer que train.py sea importable
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import train as train_module  # noqa: E402

DEFAULT_SWEEP_PATH = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "..", "configs", "sweep_configs.json"
)


def load_sweep_config(sweep_path: str) -> dict[str, Any]:
    """Carga el JSON del barrido de hiperparametros."""
    with open(sweep_path, encoding="utf-8") as fh:
        return json.load(fh)


def run_sweep(sweep_path: str, timesteps: int, sweep_seed: int) -> list[str]:
    """Ejecuta el barrido completo: un entrenamiento corto por configuracion.

    Args:
        sweep_path: Ruta al JSON de configuraciones del sweep.
        timesteps: Pasos por corrida (sobrescribe ``sweep_timesteps`` del JSON
            si > 0).
        sweep_seed: Semilla comun para todas las corridas (NFR-4).

    Returns:
        Lista con los nombres de las corridas ejecutadas.
    """
    sweep_cfg = load_sweep_config(sweep_path)

    # Resolver config base
    base_config_path = sweep_cfg.get("base_config", "../boxing_dqn.json")
    if not os.path.isabs(base_config_path):
        base_config_path = os.path.join(
            os.path.dirname(os.path.abspath(sweep_path)), base_config_path
        )
    base_cfg = train_module.load_config(base_config_path)

    sweep_steps = timesteps if timesteps > 0 else sweep_cfg.get("sweep_timesteps", 20000)
    seed = sweep_seed if sweep_seed is not None else sweep_cfg.get("sweep_seed", 42)

    run_names: list[str] = []
    configs = sweep_cfg["configs"]

    print(f"[SWEEP] {len(configs)} configuraciones | {sweep_steps:,} pasos c/u | seed={seed}")
    print(f"[SWEEP] Config base: {base_config_path}")
    print("=" * 70)

    for i, sweep_entry in enumerate(configs, 1):
        name = sweep_entry["name"]
        overrides = sweep_entry["overrides"]
        diagnostic = sweep_entry.get("diagnostic", "")

        # Fusionar config base con overrides del sweep
        merged_cfg = {**base_cfg, **overrides}
        merged_cfg["total_timesteps"] = sweep_steps
        merged_cfg["seed"] = seed

        print(f"\n[SWEEP {i}/{len(configs)}] {name}")
        print(f"  overrides: {overrides}")
        if diagnostic:
            print(f"  diagnostico: {diagnostic}")
        print("-" * 70)

        train_module.train(
            cfg=merged_cfg,
            render=False,
            overrides={"run_name": name},
        )
        run_names.append(name)

    print(f"\n[SWEEP] Completado: {len(run_names)} corridas -> {run_names}")
    return run_names


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Barrido de hiperparametros Boxing DQN (Etapa 0)"
    )
    parser.add_argument(
        "--config",
        type=str,
        default=DEFAULT_SWEEP_PATH,
        help="Ruta al JSON de configuraciones del sweep"
    )
    parser.add_argument(
        "--timesteps",
        type=int,
        default=0,
        help="Pasos por corrida (0 = usar sweep_timesteps del JSON)"
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Semilla comun para todas las corridas (NFR-4)"
    )
    args = parser.parse_args()

    run_sweep(
        sweep_path=args.config,
        timesteps=args.timesteps,
        sweep_seed=args.seed,
    )
