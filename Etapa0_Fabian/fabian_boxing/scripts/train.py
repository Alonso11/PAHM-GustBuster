"""Módulo de entrenamiento para el agente Boxing DQN.

Este script implementa el lazo principal de entrenamiento de un agente
Deep Q-Network (DQN) en el entorno Atari de Gymnasium Boxing-v5.

Todos los hiperparámetros se leen desde ``configs/boxing_dqn.json`` (fuente
única de verdad, NFR-1) y pueden sobrescribirse por línea de comandos.

Principios SOLID aplicados:
- SRP (Single Responsibility Principle): Cada clase/función tiene una única
  responsabilidad. ``WandbCallback`` registra telemetría, ``make_env``
  instancia y envuelve el entorno, y ``train`` gestiona el bucle de
  optimización del agente.
- OCP (Open/Closed Principle): ``WandbCallback`` extiende la funcionalidad de
  ``BaseCallback`` de Stable-Baselines3 sin modificar su código interno.
- DIP (Dependency Inversion Principle): ``train`` depende de un diccionario
  de configuración abstracto (``cfg``), no de constantes hardcodeadas.
"""

import argparse
import json
import os
from typing import Any

import gymnasium as gym
import ale_py
import wandb
from stable_baselines3 import DQN
from stable_baselines3.common.atari_wrappers import AtariWrapper
from stable_baselines3.common.callbacks import BaseCallback, CheckpointCallback
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.utils import set_random_seed
from stable_baselines3.common.vec_env import DummyVecEnv, VecEnv, VecFrameStack

DEFAULT_CONFIG_PATH = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "..", "configs", "boxing_dqn.json"
)


# ── Carga de configuración (NFR-1: fuente única) ────────────────────
def load_config(config_path: str) -> dict[str, Any]:
    """Carga y valida el JSON de hiperparámetros.

    Args:
        config_path: Ruta al archivo JSON de configuración.

    Returns:
        Diccionario con todos los hiperparámetros del agente DQN.
    """
    with open(config_path, encoding="utf-8") as fh:
        cfg = json.load(fh)
    return cfg


# ── Callback W&B (SRP: Registro de Telemetría) ──────────────────────
class WandbCallback(BaseCallback):
    """Callback para el registro periódico de métricas en Weights & Biases.

    Hereda de BaseCallback (OCP/LSP) y se encarga de extraer la recompensa por
    episodio, el largo del episodio, la tasa de exploración y la pérdida para
    enviarlas a la nube de W&B.
    """

    def __init__(self, verbose: int = 0) -> None:
        super().__init__(verbose)
        self.episode_rewards: list[float] = []

    def _on_step(self) -> bool:
        for info in self.locals.get("infos", []):
            if "episode" in info:
                ep_reward: float = info["episode"]["r"]
                ep_length: int = info["episode"]["l"]
                self.episode_rewards.append(ep_reward)

                recent_rewards = self.episode_rewards[-100:]
                mean_reward = sum(recent_rewards) / min(
                    len(self.episode_rewards), 100
                )

                wandb.log({
                    "train/episode_reward": ep_reward,
                    "train/episode_length": ep_length,
                    "train/mean_reward_100": mean_reward,
                    "train/epsilon": self.model.exploration_rate,
                }, step=self.num_timesteps)
        return True

    def _on_rollout_end(self) -> None:
        if "train/loss" in self.model.logger.name_to_value:
            loss_val = self.model.logger.name_to_value["train/loss"]
            wandb.log({
                "train/loss": loss_val,
            }, step=self.num_timesteps)


# ── Construcción del entorno (SRP: Factoría de Entornos) ─────────────
def make_env(cfg: dict[str, Any], render: bool = False) -> VecEnv:
    """Instancia y aplica los wrappers necesarios al entorno de Boxing.

    Lee ``cfg["game"]`` y ``cfg["n_stack"]`` desde la configuración.

    Args:
        cfg: Diccionario de hiperparámetros (debe contener ``game`` y
            ``n_stack``).
        render: Si es True, activa la renderización visual 'human'.

    Returns:
        VecEnv: Entorno vectorizado listo para alimentar al agente de RL.
    """
    gym.register_envs(ale_py)
    render_mode = "human" if render else None

    def _init() -> gym.Env:
        env = gym.make(cfg["game"], render_mode=render_mode)
        env = AtariWrapper(env)
        env = Monitor(env)
        return env

    env = DummyVecEnv([_init])
    env = VecFrameStack(env, n_stack=cfg["n_stack"])
    return env


# ── Entrenamiento principal (SRP: Gestión del Lazo de Control) ────────
def train(
    cfg: dict[str, Any],
    render: bool = False,
    resume_path: str | None = None,
    overrides: dict[str, Any] | None = None,
) -> None:
    """Ejecuta el ciclo de entrenamiento completo del agente DQN.

    Todos los hiperparámetros provienen de ``cfg``; los ``overrides`` (CLI)
    se aplican encima para permitir experimentación rápida sin editar el
    JSON.

    Args:
        cfg: Diccionario de configuración cargado desde JSON.
        render: Activa renderizado visual durante el entrenamiento.
        resume_path: Ruta a un checkpoint anterior para continuar entrenando.
        overrides: Diccionario con valores a sobrescribir (lr, gamma, steps,
            buffer_size, batch_size, learning_starts, seed, run_name).
    """
    if overrides is None:
        overrides = {}

    run_name = overrides.pop("run_name", "dqn-boxing-run")

    # Aplicar sobrescrituras del CLI sobre la configuración base
    override_map = {
        "lr": "learning_rate",
        "gamma": "gamma",
        "steps": "total_timesteps",
        "buffer_size": "buffer_size",
        "batch_size": "batch_size",
        "learning_starts": "learning_starts",
        "seed": "seed",
    }
    for cli_key, cfg_key in override_map.items():
        val = overrides.pop(cli_key, None)
        if val is not None:
            cfg = {**cfg, cfg_key: val}

    # ── Reproducibilidad (NFR-4)
    seed: int = cfg["seed"]
    set_random_seed(seed, using_cuda=None)
    print(f"[INFO] Semilla fijada (NFR-4): {seed}")
    print(f"[INFO] Config cargada desde JSON | game={cfg['game']} | "
          f"lr={cfg['learning_rate']} | gamma={cfg['gamma']} | "
          f"buffer={cfg['buffer_size']} | batch={cfg['batch_size']}")

    # Iniciar Weights & Biases
    wandb_project = cfg.get("wandb_project", "boxing-dqn")
    wandb_entity = cfg.get("wandb_entity")
    run = wandb.init(
        project=wandb_project,
        entity=wandb_entity,
        config=cfg,
        name=run_name,
        save_code=True,
    )

    env = make_env(cfg, render=render)
    env.seed(seed)
    env.action_space.seed(seed)

    if resume_path:
        print(f"[INFO] Reanudando entrenamiento desde: {resume_path}")
        model = DQN.load(resume_path, env=env)
    else:
        model = DQN(
            policy=cfg.get("policy", "CnnPolicy"),
            env=env,
            learning_rate=cfg["learning_rate"],
            buffer_size=cfg["buffer_size"],
            learning_starts=cfg["learning_starts"],
            batch_size=cfg["batch_size"],
            gamma=cfg["gamma"],
            target_update_interval=cfg["target_update_interval"],
            exploration_fraction=cfg["exploration_fraction"],
            exploration_final_eps=cfg["exploration_final_eps"],
            train_freq=cfg["train_freq"],
            gradient_steps=cfg["gradient_steps"],
            seed=seed,
            verbose=1,
            tensorboard_log=f"runs/{run.id}",
        )

    os.makedirs("checkpoints", exist_ok=True)

    callbacks = [
        WandbCallback(),
        CheckpointCallback(
            save_freq=cfg.get("checkpoint_freq", 50_000),
            save_path="./checkpoints/",
            name_prefix="boxing_dqn",
        ),
    ]

    total_steps = cfg["total_timesteps"]
    print(f"[INFO] Entrenando por {total_steps:,} pasos...")
    model.learn(
        total_timesteps=total_steps,
        callback=callbacks,
        progress_bar=True,
    )

    model.save(f"{run_name}_final")
    print(f"[INFO] Modelo guardado como {run_name}_final.zip")

    wandb.finish()
    env.close()


# ── Entry point ────────────────────────────────────────────────────
if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Entrenamiento Boxing DQN desde config JSON (NFR-1)"
    )
    parser.add_argument(
        "--config",
        type=str,
        default=DEFAULT_CONFIG_PATH,
        help="Ruta al archivo JSON de configuración (default: configs/boxing_dqn.json)",
    )
    parser.add_argument(
        "--render",
        action="store_true",
        help="Activa el renderizado visual (desactivado por defecto)"
    )
    parser.add_argument(
        "--resume",
        type=str,
        default=None,
        help="Ruta a un checkpoint para reanudar entrenamiento"
    )
    parser.add_argument(
        "--lr",
        type=float,
        default=None,
        help="Tasa de aprendizaje (sobrescribe el config)"
    )
    parser.add_argument(
        "--gamma",
        type=float,
        default=None,
        help="Factor de descuento (sobrescribe el config)"
    )
    parser.add_argument(
        "--steps",
        type=int,
        default=None,
        help="Pasos totales a entrenar (sobrescribe el config)"
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Semilla de reproducibilidad (sobrescribe el config, NFR-4)"
    )
    parser.add_argument(
        "--run-name",
        type=str,
        default="dqn-boxing-run",
        help="Nombre de la corrida para W&B"
    )
    parser.add_argument(
        "--buffer-size",
        type=int,
        default=None,
        help="Capacidad del Replay Buffer (sobrescribe el config)"
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=None,
        help="Tamaño de lote para optimización (sobrescribe el config)"
    )
    parser.add_argument(
        "--learning-starts",
        type=int,
        default=None,
        help="Pasos aleatorios antes de comenzar la optimización"
    )
    args = parser.parse_args()

    cfg = load_config(args.config)

    overrides: dict[str, Any] = {"run_name": args.run_name}
    for key in ("lr", "gamma", "steps", "seed", "buffer_size",
                "batch_size", "learning_starts"):
        val = getattr(args, key, None)
        if val is not None:
            overrides[key] = val

    train(
        cfg=cfg,
        render=args.render,
        resume_path=args.resume,
        overrides=overrides,
    )
