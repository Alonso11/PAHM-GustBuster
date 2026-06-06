"""
src/callbacks.py
================
Callbacks personalizados para el entrenamiento del agente DQN.

Los callbacks permiten ejecutar lógica personalizada durante el entrenamiento
sin modificar el loop principal. Aquí se implementan:

  1. WandbMetricsCallback  → registra métricas adicionales en W&B
  2. ProgressCallback      → muestra progreso en consola con Rich/tqdm

Conceptos RL aplicados:
  - Los callbacks monitorizan la función de valor (pérdida), la política
    (recompensa media), y la exploración (epsilon) a lo largo del tiempo.
"""

from __future__ import annotations

import os
import time
from typing import Any, Optional

import numpy as np
from stable_baselines3.common.callbacks import BaseCallback, EvalCallback


class WandbMetricsCallback(BaseCallback):
    """
    Callback que registra métricas adicionales en Weights & Biases.

    Captura y reporta:
      - Recompensa por episodio y recompensa media
      - Tasa de exploración epsilon (exploración vs explotación)
      - Pérdida de entrenamiento
      - Longitud media de episodios
      - Número de episodios completados

    La tasa epsilon refleja el balance exploración-explotación:
    al inicio es alta (el agente explora) y disminuye gradualmente
    (el agente explota lo aprendido).
    """

    def __init__(self, verbose: int = 0):
        super().__init__(verbose)
        self._episode_rewards: list[float] = []
        self._episode_lengths: list[int] = []
        self._n_episodes: int = 0
        self._start_time: float = time.time()

    def _on_step(self) -> bool:
        """Se ejecuta en cada paso del entorno."""
        try:
            import wandb
        except ImportError:
            return True

        # Recopilar información de episodios terminados
        infos = self.locals.get("infos", [])
        for info in infos:
            if "episode" in info:
                ep_reward = info["episode"]["r"]
                ep_length = info["episode"]["l"]
                self._episode_rewards.append(ep_reward)
                self._episode_lengths.append(ep_length)
                self._n_episodes += 1

                # Registrar métricas del episodio en W&B
                wandb.log({
                    "train/episode_reward": ep_reward,
                    "train/episode_length": ep_length,
                    "train/n_episodes": self._n_episodes,
                    "train/timesteps": self.num_timesteps,
                }, step=self.num_timesteps)

        # Registrar epsilon (tasa de exploración) si el modelo lo tiene
        # Epsilon alto → agente explora (acciones aleatorias)
        # Epsilon bajo → agente explota la política aprendida
        if hasattr(self.model, "exploration_rate"):
            wandb.log({
                "train/epsilon": self.model.exploration_rate,
            }, step=self.num_timesteps)

        # Registrar pérdida de entrenamiento si está disponible en el logger
        if hasattr(self.model, "logger") and self.model.logger is not None:
            name_to_value = self.model.logger.name_to_value
            if "train/loss" in name_to_value:
                wandb.log({
                    "train/loss": name_to_value["train/loss"],
                }, step=self.num_timesteps)

        # Registrar recompensa media cada 1000 pasos
        if self.num_timesteps % 1000 == 0 and len(self._episode_rewards) > 0:
            ventana = min(100, len(self._episode_rewards))
            recompensa_media = np.mean(self._episode_rewards[-ventana:])
            longitud_media = np.mean(self._episode_lengths[-ventana:])

            wandb.log({
                "train/mean_reward_100ep": recompensa_media,
                "train/mean_length_100ep": longitud_media,
                "train/elapsed_minutes": (time.time() - self._start_time) / 60,
            }, step=self.num_timesteps)

        return True

    def _on_training_end(self) -> None:
        """Registra un resumen final al terminar el entrenamiento."""
        try:
            import wandb
            if len(self._episode_rewards) > 0:
                wandb.log({
                    "final/total_episodes": self._n_episodes,
                    "final/mean_reward": np.mean(self._episode_rewards),
                    "final/max_reward": np.max(self._episode_rewards),
                    "final/min_reward": np.min(self._episode_rewards),
                    "final/std_reward": np.std(self._episode_rewards),
                    "final/training_minutes": (time.time() - self._start_time) / 60,
                })
        except ImportError:
            pass


class ProgressCallback(BaseCallback):
    """
    Callback que muestra el progreso del entrenamiento en consola.

    Imprime periódicamente:
      - Timesteps actuales vs totales
      - Epsilon actual
      - Recompensa media reciente
      - Tiempo transcurrido
    """

    def __init__(self, total_timesteps: int, log_interval: int = 10000, verbose: int = 1):
        super().__init__(verbose)
        self.total_timesteps = total_timesteps
        self.log_interval = log_interval
        self._episode_rewards: list[float] = []
        self._start_time: float = time.time()
        self._last_log: int = 0

    def _on_step(self) -> bool:
        """Imprime progreso en consola cada log_interval pasos."""
        # Recolectar recompensas de episodios terminados
        infos = self.locals.get("infos", [])
        for info in infos:
            if "episode" in info:
                self._episode_rewards.append(info["episode"]["r"])

        # Mostrar progreso periódicamente
        if self.num_timesteps - self._last_log >= self.log_interval:
            self._last_log = self.num_timesteps
            porcentaje = 100 * self.num_timesteps / self.total_timesteps
            minutos = (time.time() - self._start_time) / 60

            epsilon = getattr(self.model, "exploration_rate", "N/A")
            if isinstance(epsilon, float):
                epsilon_str = f"{epsilon:.4f}"
            else:
                epsilon_str = str(epsilon)

            if len(self._episode_rewards) > 0:
                ventana = min(50, len(self._episode_rewards))
                recompensa_str = f"{np.mean(self._episode_rewards[-ventana:]):.1f}"
            else:
                recompensa_str = "N/A"

            print(
                f"[Progreso] {self.num_timesteps:>8}/{self.total_timesteps} "
                f"({porcentaje:.1f}%) | "
                f"Epsilon: {epsilon_str} | "
                f"Recompensa media: {recompensa_str} | "
                f"Tiempo: {minutos:.1f} min"
            )

        return True
