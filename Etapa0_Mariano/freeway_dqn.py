"""
Módulo para el entrenamiento y demostración de un agente DQN en Freeway.
Incluye nomenclatura estricta para W&B y corrección de entornos Atari.

Principios SOLID aplicados:
  S – Cada clase tiene una única responsabilidad (Config, WNBNamingService,
      WandbMetricsCallback, AgentManager están desacopladas).
  O – Nuevas métricas o entornos se añaden extendiendo clases/funciones,
      sin modificar las existentes.
  L – WandbMetricsCallback hereda de BaseCallback y es sustituible en
      cualquier CallbackList sin alterar el comportamiento del sistema.
  I – Las interfaces son mínimas: cada clase expone sólo los métodos que
      sus clientes necesitan.
  D – AgentManager depende de la abstracción _build_model (función), no de
      una implementación concreta de DQN hardcodeada dentro del método.
"""

import os
import time
import argparse
import logging
from typing import Any, Dict, List

import numpy as np
import gymnasium as gym
import ale_py
from stable_baselines3 import DQN
from stable_baselines3.common.env_util import make_atari_env
from stable_baselines3.common.vec_env import VecFrameStack
from stable_baselines3.common.callbacks import (
    BaseCallback,
    CheckpointCallback,
    CallbackList,
)
from wandb.integration.sb3 import WandbCallback
import wandb

# gym.register_envs debe llamarse después de importar ale_py
gym.register_envs(ale_py)

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")


# ──────────────────────────────────────────────
# Hiperparámetros base del agente
# ──────────────────────────────────────────────
BASE_HYPERPARAMS: Dict[str, Any] = {
    "policy": "CnnPolicy",
    "buffer_size": 100_000,
    "learning_rate": 0.0009775558213304515,
    "batch_size": 32,
    "gamma": 0.95,
    "exploration_fraction": 0.08197487809834689,
    "exploration_final_eps": 0.01,
    "target_update_interval": 2000,
    "train_freq": 4,
    "gradient_steps": 1,
    "optimize_memory_usage": False,
}


# ──────────────────────────────────────────────
# S: Configuración centralizada (solo constantes y creación de dirs)
# ──────────────────────────────────────────────
class Config:  # pylint: disable=too-few-public-methods
    """Configuración estática del proyecto."""

    PROJECT_NAME = "Etapa 0 Proyecto 2 AA Mariano Mora"
    ENV_NAME = "ALE/Freeway-v5"
    CHECKPOINT_DIR = "./checkpoints"
    MODEL_DIR = "./models"
    LOG_DIR = "./logs"

    @staticmethod
    def create_dirs() -> None:
        """Crea los directorios de trabajo si no existen."""
        for path in [Config.CHECKPOINT_DIR, Config.MODEL_DIR, Config.LOG_DIR]:
            os.makedirs(path, exist_ok=True)


# ──────────────────────────────────────────────
# S: Nomenclatura de W&B (única responsabilidad)
# ──────────────────────────────────────────────
class WNBNamingService:
    """Genera nombres secuenciales para runs y sweeps en W&B."""

    @staticmethod
    def get_run_name() -> str:
        """Devuelve el próximo nombre de run (e.g. 'Run 03')."""
        api = wandb.Api()
        try:
            runs = api.runs(Config.PROJECT_NAME)
            count = sum(1 for r in runs if r.name and r.name.startswith("Run"))
            return f"Run {count + 1:02d}"
        except wandb.errors.CommError:
            return "Run 01"

    @staticmethod
    def get_sweep_name() -> str:
        """Devuelve el próximo nombre de sweep (e.g. 'Sweep 02')."""
        api = wandb.Api()
        try:
            sweeps = api.project(Config.PROJECT_NAME).sweeps()
            return f"Sweep {len(sweeps) + 1:02d}"
        except wandb.errors.CommError:
            return "Sweep 01"


# ──────────────────────────────────────────────
# S: Callback de pérdida (registra TD loss por gradient step)
# ──────────────────────────────────────────────
class WandbLossCallback(BaseCallback):
    """
    Registra la pérdida TD y los valores Q en W&B cada `log_freq` pasos.

    Separado de WandbMetricsCallback para respetar el principio S:
    la pérdida se produce por gradient step, no por episodio.

    Métricas registradas:
    - loss/td_loss       : pérdida TD media en el intervalo
    - loss/q_values_mean : valores Q medios (cuando están disponibles)
    """

    def __init__(self, log_freq: int = 500, verbose: int = 0) -> None:
        super().__init__(verbose)
        self.log_freq = log_freq
        self._loss_buffer: List[float] = []
        self._q_buffer: List[float] = []

    def _on_step(self) -> bool:
        """Acumula pérdidas y las registra cada log_freq pasos."""
        if hasattr(self.model, "logger") and self.model.logger is not None:
            kv = self.model.logger.name_to_value
            if "train/loss" in kv:
                self._loss_buffer.append(float(kv["train/loss"]))
            if "train/q_values_mean" in kv:
                self._q_buffer.append(float(kv["train/q_values_mean"]))

        if self.num_timesteps % self.log_freq == 0 and self._loss_buffer:
            loss_metrics: Dict[str, float] = {
                "loss/td_loss": float(np.mean(self._loss_buffer)),
            }
            if self._q_buffer:
                loss_metrics["loss/q_values_mean"] = float(np.mean(self._q_buffer))
            wandb.log(loss_metrics, step=self.num_timesteps)
            self._loss_buffer.clear()
            self._q_buffer.clear()

        return True


# ──────────────────────────────────────────────
# S + L: Callback de métricas (hereda y extiende BaseCallback)
# ──────────────────────────────────────────────
class WandbMetricsCallback(BaseCallback):
    """
    Registra en W&B las siguientes métricas por episodio:

    - reward/ep_reward_mean  : recompensa media acumulada
    - reward/ep_reward_min   : recompensa mínima acumulada
    - reward/ep_reward_max   : recompensa máxima acumulada
    - reward/ep_count        : número total de episodios completados
    - loss/td_loss           : pérdida TD (cuando está disponible)
    - loss/q_values_mean     : valores Q medios (cuando están disponibles)
    - exploration/eps        : epsilon de exploración actual
    - train/timesteps        : pasos globales de entrenamiento

    También actualiza wandb.config con los hiperparámetros reales del modelo.
    """

    def __init__(self, verbose: int = 0) -> None:
        super().__init__(verbose)
        self._episode_rewards: List[float] = []
        self._current_rewards: List[float] = []

    def _on_training_start(self) -> None:
        """Registra hiperparámetros e inicializa acumuladores."""
        wandb.config.update(
            {
                "env": Config.ENV_NAME,
                "policy": self.model.policy.__class__.__name__,
                "buffer_size": self.model.buffer_size,
                "learning_rate": self.model.learning_rate,
                "batch_size": self.model.batch_size,
                "gamma": self.model.gamma,
                "exploration_fraction": self.model.exploration_fraction,
                "exploration_final_eps": self.model.exploration_final_eps,
                "target_update_interval": self.model.target_update_interval,
                "train_freq": self.model.train_freq.frequency,
                "gradient_steps": self.model.gradient_steps,
            },
            allow_val_change=True,
        )
        self._current_rewards = [0.0] * self.training_env.num_envs

    def _on_step(self) -> bool:
        """Acumula recompensas y registra métricas al finalizar cada episodio."""
        rewards = self.locals.get("rewards", [])
        dones = self.locals.get("dones", [])

        for i, (reward, done) in enumerate(zip(rewards, dones)):
            self._current_rewards[i] += reward
            if done:
                self._episode_rewards.append(self._current_rewards[i])
                self._current_rewards[i] = 0.0
                self._log_episode_metrics()

        return True

    def _log_episode_metrics(self) -> None:
        """Construye y envía el dict de métricas de recompensa a W&B."""
        ep_rewards = np.array(self._episode_rewards)
        metrics: Dict[str, Any] = {
            "reward/ep_reward_mean": float(np.mean(ep_rewards)),
            "reward/ep_reward_min": float(np.min(ep_rewards)),
            "reward/ep_reward_max": float(np.max(ep_rewards)),
            "reward/ep_count": len(ep_rewards),
            "train/timesteps": self.num_timesteps,
            "exploration/eps": self.model.exploration_rate,
        }
        wandb.log(metrics, step=self.num_timesteps)


# ──────────────────────────────────────────────
# D: Fábrica de modelos (depende de abstracción, no de instancia concreta)
# ──────────────────────────────────────────────
def build_dqn_model(env: VecFrameStack, hp: Dict[str, Any]) -> DQN:
    """Instancia y devuelve un agente DQN con los hiperparámetros dados."""
    return DQN(
        policy=hp["policy"],
        env=env,
        buffer_size=hp["buffer_size"],
        learning_rate=hp["learning_rate"],
        batch_size=hp["batch_size"],
        gamma=hp["gamma"],
        exploration_fraction=hp["exploration_fraction"],
        exploration_final_eps=hp["exploration_final_eps"],
        target_update_interval=hp["target_update_interval"],
        train_freq=hp["train_freq"],
        gradient_steps=hp["gradient_steps"],
        optimize_memory_usage=hp["optimize_memory_usage"],
        tensorboard_log=Config.LOG_DIR,
        verbose=1,
    )


# ──────────────────────────────────────────────
# S: AgentManager (orquesta entrenamiento y demo)
# ──────────────────────────────────────────────
class AgentManager:
    """Orquesta la creación del entorno, entrenamiento y demostración del agente."""

    def __init__(self) -> None:
        Config.create_dirs()

    def make_env(self) -> VecFrameStack:
        """Crea un entorno Atari vectorizado con frame-stacking de 4 frames."""
        return VecFrameStack(
            make_atari_env(Config.ENV_NAME, n_envs=1, seed=42),
            n_stack=4,
        )

    def _build_train_callbacks(self, run_id: str) -> CallbackList:
        """Construye la lista de callbacks para el entrenamiento."""
        return CallbackList(
            [
                CheckpointCallback(
                    save_freq=50_000,
                    save_path=Config.CHECKPOINT_DIR,
                    name_prefix="dqn",
                ),
                WandbLossCallback(),
                WandbMetricsCallback(),
                WandbCallback(model_save_path=f"{Config.MODEL_DIR}/{run_id}"),
            ]
        )

    def train(self, total_timesteps: int) -> None:
        """Entrena el agente y registra métricas en una run independiente de W&B."""
        run_name = WNBNamingService.get_run_name()
        hp = {**BASE_HYPERPARAMS}

        run = wandb.init(
            project=Config.PROJECT_NAME,
            name=run_name,
            config=hp,
            sync_tensorboard=True,
            save_code=True,
        )

        env = self.make_env()
        model = build_dqn_model(env, hp)
        model.learn(
            total_timesteps=total_timesteps,
            callback=self._build_train_callbacks(run.id),
        )
        model.save(f"{Config.MODEL_DIR}/dqn_freeway_final")
        env.close()
        run.finish()

    def make_demo_env(self) -> VecFrameStack:
        """Crea un entorno con renderizado visual activado para la demo."""
        return VecFrameStack(
            make_atari_env(
                Config.ENV_NAME,
                n_envs=1,
                seed=42,
                env_kwargs={"render_mode": "human"},
            ),
            n_stack=4,
        )

    def demo(self) -> None:
        """Carga el modelo entrenado y lo ejecuta en modo demostración visual."""
        env = self.make_demo_env()
        model = DQN.load(f"{Config.MODEL_DIR}/dqn_freeway_final", env=env)
        obs = env.reset()
        try:
            while True:
                action, _ = model.predict(obs, deterministic=True)
                obs, _, _, _ = env.step(action)
                time.sleep(0.02)
        except KeyboardInterrupt:
            env.close()


# ──────────────────────────────────────────────
# S: Sweep (responsabilidad exclusiva del barrido)
# ──────────────────────────────────────────────
def build_sweep_config() -> Dict[str, Any]:
    """Construye y devuelve la configuración del sweep bayesiano."""
    return {
        "name": WNBNamingService.get_sweep_name(),
        "method": "bayes",
        "metric": {"name": "reward/ep_reward_mean", "goal": "maximize"},
        "parameters": {
            "learning_rate": {"min": 1e-4, "max": 1e-3},
            "batch_size": {"values": [32, 64]},
            "gamma": {"values": [0.95, 0.99]},
            "exploration_fraction": {"min": 0.05, "max": 0.2},
            "target_update_interval": {"values": [500, 1000, 2000]},
        },
    }


def run_sweep_agent(count: int, sweep_timesteps: int = 100_000) -> None:
    """Lanza el agente del sweep: ejecuta `count` runs con parámetros variados."""
    sweep_id = wandb.sweep(build_sweep_config(), project=Config.PROJECT_NAME)

    def train_wrapper() -> None:
        """Ejecuta una sola run dentro del sweep."""
        run_name = WNBNamingService.get_run_name()
        with wandb.init(name=run_name, save_code=True, sync_tensorboard=True) as run:
            cfg = wandb.config
            hp = {
                **BASE_HYPERPARAMS,
                "learning_rate": cfg.learning_rate,
                "batch_size": cfg.batch_size,
                "gamma": cfg.gamma,
                "exploration_fraction": cfg.exploration_fraction,
                "target_update_interval": cfg.target_update_interval,
            }
            env = AgentManager().make_env()
            model = build_dqn_model(env, hp)
            callbacks = CallbackList(
                [
                    WandbLossCallback(),
                    WandbMetricsCallback(),
                    WandbCallback(model_save_path=f"{Config.MODEL_DIR}/{run.id}"),
                ]
            )
            model.learn(total_timesteps=sweep_timesteps, callback=callbacks)
            env.close()

    wandb.agent(sweep_id, train_wrapper, count=count)


# ──────────────────────────────────────────────
# Entry point
# ──────────────────────────────────────────────
def main() -> None:
    """Punto de entrada: parsea argumentos y despacha al modo correcto."""
    parser = argparse.ArgumentParser(description="DQN Freeway – W&B logging")
    parser.add_argument(
        "--mode", choices=["train", "demo", "sweep"], required=True
    )
    parser.add_argument("--timesteps", type=int, default=1_000_000)
    parser.add_argument("--sweep_runs", type=int, default=15)
    parser.add_argument("--sweep_timesteps", type=int, default=100_000)
    args = parser.parse_args()

    if args.mode in ["train", "sweep"]:
        wandb.login()

    if args.mode == "train":
        AgentManager().train(args.timesteps)
    elif args.mode == "demo":
        AgentManager().demo()
    elif args.mode == "sweep":
        run_sweep_agent(args.sweep_runs, args.sweep_timesteps)


if __name__ == "__main__":
    main()