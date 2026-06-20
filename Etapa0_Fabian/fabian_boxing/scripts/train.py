"""Módulo de entrenamiento para el agente Boxing DQN.

Este script implementa el lazo principal de entrenamiento de un agente
Deep Q-Network (DQN) en el entorno Atari de Gymnasium Boxing-v5.
Sigue los principios SOLID de diseño de software y las directrices de estilo PEP 8.

Principios SOLID aplicados:
- SRP (Single Responsibility Principle): Cada clase/función tiene una única
  responsabilidad. `WandbCallback` registra telemetría, `make_env` instancia y
  envuelve el entorno, y `train` gestiona el bucle de optimización del agente.
- OCP (Open/Closed Principle): `WandbCallback` extiende la funcionalidad de
  `BaseCallback` de Stable-Baselines3 sin modificar su código interno.
- LSP (Liskov Substitution Principle): `WandbCallback` puede ser utilizado en cualquier
  lugar donde se requiera un `BaseCallback`.
"""

import os
import argparse
from typing import Dict, Any, Optional
import gymnasium as gym
import ale_py
from stable_baselines3 import DQN
from stable_baselines3.common.atari_wrappers import AtariWrapper
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import VecFrameStack, DummyVecEnv, VecEnv
from stable_baselines3.common.callbacks import BaseCallback, CheckpointCallback
from stable_baselines3.common.utils import set_random_seed
import wandb

# ── Hiperparámetros de Referencia (Basados en Nature 2015) ──────────
HYPERPARAMS: Dict[str, Any] = {
    "env_id": "ALE/Boxing-v5",
    "total_timesteps": 1_000_000,
    "learning_rate": 1e-4,
    "buffer_size": 100_000,
    "learning_starts": 10_000,
    "batch_size": 32,
    "gamma": 0.99,
    "target_update_interval": 1_000,
    "exploration_fraction": 0.1,  # Fracción de pasos para decaer épsilon
    "exploration_final_eps": 0.05,
    "train_freq": 4,
    "gradient_steps": 1,
    "checkpoint_freq": 50_000,
    "n_stack": 4,
    "seed": 42,
}


# ── Callback W&B (SRP: Registro de Telemetría) ──────────────────────
class WandbCallback(BaseCallback):
    """Callback para el registro periódico de métricas en Weights & Biases.

    Hereda de BaseCallback (OCP/LSP) y se encarga de extraer la recompensa por
    episodio, el largo del episodio, la tasa de exploración y la pérdida para
    enviarlas a la nube de W&B.
    """

    def __init__(self, verbose: int = 0) -> None:
        """Inicializa el callback de telemetría.

        Args:
            verbose: Nivel de detalle del registro del logger interno.
        """
        super().__init__(verbose)
        self.episode_rewards: list[float] = []

    def _on_step(self) -> bool:
        """Método invocado en cada paso del entorno.

        Monitorea el diccionario 'info' para capturar el término de episodios
        y registrar las métricas de recompensa y longitud promedio en W&B.

        Returns:
            bool: True para continuar con el entrenamiento del modelo.
        """
        for info in self.locals.get("infos", []):
            if "episode" in info:
                ep_reward: float = info["episode"]["r"]
                ep_length: int = info["episode"]["l"]
                self.episode_rewards.append(ep_reward)

                # Calcular media móvil de los últimos 100 episodios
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
        """Método invocado al finalizar cada ciclo de recolección (rollout).

        Extrae el último valor de pérdida de entrenamiento de la red Q y
        lo envía a W&B.
        """
        if "train/loss" in self.model.logger.name_to_value:
            loss_val = self.model.logger.name_to_value["train/loss"]
            wandb.log({
                "train/loss": loss_val,
            }, step=self.num_timesteps)


# ── Construcción del entorno (SRP: Factoría de Entornos) ─────────────
def make_env(render: bool = False) -> VecEnv:
    """Instancia y aplica los wrappers necesarios al entorno de Boxing.

    Aplica escala de grises, redimensionamiento a 84x84 y frame skip mediante
    AtariWrapper, y apila los fotogramas para capturar velocidad y dirección.

    Args:
        render: Si es True, activa la renderización visual 'human'.

    Returns:
        VecEnv: Entorno vectorizado listo para alimentar al agente de RL.
    """
    gym.register_envs(ale_py)
    render_mode = "human" if render else None

    def _init() -> gym.Env:
        env = gym.make(HYPERPARAMS["env_id"], render_mode=render_mode)
        env = AtariWrapper(env)
        # Monitor expone info["episode"] (recompensa/longitud por episodio),
        # imprescindible para que WandbCallback registre ep_rew_mean.
        env = Monitor(env)
        return env

    env = DummyVecEnv([_init])
    env = VecFrameStack(env, n_stack=HYPERPARAMS["n_stack"])
    return env


# ── Entrenamiento principal (SRP: Gestión del Lazo de Control) ────────
def train(
    render: bool = False,
    resume_path: Optional[str] = None,
    lr: Optional[float] = None,
    gamma: Optional[float] = None,
    steps: Optional[int] = None,
    run_name: str = "dqn-boxing-run",
    buffer_size: Optional[int] = None,
    batch_size: Optional[int] = None,
    learning_starts: Optional[int] = None,
) -> None:
    """Ejecuta el ciclo de entrenamiento completo del agente DQN.

    Inicializa la conexión con W&B, instancia el entorno de simulación,
    configura la política convolucional profunda y ejecuta la optimización.

    Args:
        render: Activa renderizado visual durante el entrenamiento.
        resume_path: Ruta a un checkpoint anterior para continuar entrenando.
        lr: Tasa de aprendizaje de la red neuronal.
        gamma: Factor de descuento temporal.
        steps: Pasos de simulación totales a entrenar.
        run_name: Nombre asignado a la corrida en Weights & Biases.
        buffer_size: Tamaño máximo del buffer de experiencia.
        batch_size: Tamaño del lote de entrenamiento.
        learning_starts: Cantidad de pasos aleatorios previos al entrenamiento.
    """
    # Sobrescribir hiperparámetros si se especifican vía argumentos
    if lr is not None:
        HYPERPARAMS["learning_rate"] = lr
    if gamma is not None:
        HYPERPARAMS["gamma"] = gamma
    if steps is not None:
        HYPERPARAMS["total_timesteps"] = steps
    if buffer_size is not None:
        HYPERPARAMS["buffer_size"] = buffer_size
    if batch_size is not None:
        HYPERPARAMS["batch_size"] = batch_size
    if learning_starts is not None:
        HYPERPARAMS["learning_starts"] = learning_starts

    # ── Reproducibilidad (NFR-4): fijar semillas de Python, NumPy y PyTorch,
    #    además de la semilla del entorno vectorizado y del propio DQN.
    seed: int = HYPERPARAMS["seed"]
    set_random_seed(seed, using_cuda=None)
    print(f"[INFO] Semilla fijada (NFR-4): {seed}")

    # Iniciar Weights & Biases
    run = wandb.init(
        project="boxing-dqn",
        config=HYPERPARAMS,
        name=run_name,
        save_code=True,
    )

    env = make_env(render=render)
    env.seed(seed)
    env.action_space.seed(seed)

    if resume_path:
        print(f"[INFO] Reanudando entrenamiento desde: {resume_path}")
        model = DQN.load(resume_path, env=env)
    else:
        model = DQN(
            policy="CnnPolicy",
            env=env,
            learning_rate=HYPERPARAMS["learning_rate"],
            buffer_size=HYPERPARAMS["buffer_size"],
            learning_starts=HYPERPARAMS["learning_starts"],
            batch_size=HYPERPARAMS["batch_size"],
            gamma=HYPERPARAMS["gamma"],
            target_update_interval=HYPERPARAMS["target_update_interval"],
            exploration_fraction=HYPERPARAMS["exploration_fraction"],
            exploration_final_eps=HYPERPARAMS["exploration_final_eps"],
            train_freq=HYPERPARAMS["train_freq"],
            gradient_steps=HYPERPARAMS["gradient_steps"],
            seed=seed,
            verbose=1,
            tensorboard_log=f"runs/{run.id}",
        )

    os.makedirs("checkpoints", exist_ok=True)

    callbacks = [
        WandbCallback(),
        CheckpointCallback(
            save_freq=HYPERPARAMS["checkpoint_freq"],
            save_path="./checkpoints/",
            name_prefix="boxing_dqn",
        ),
    ]

    print(f"[INFO] Entrenando por {HYPERPARAMS['total_timesteps']:,} pasos...")
    model.learn(
        total_timesteps=HYPERPARAMS["total_timesteps"],
        callback=callbacks,
        progress_bar=True,
    )

    # Evitamos sobrescribir el modelo base usando el nombre de la corrida
    model.save(f"{run_name}_final")
    print(f"[INFO] Modelo guardado como {run_name}_final.zip")

    wandb.finish()
    env.close()


# ── Entry point ────────────────────────────────────────────────────
if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Entrenamiento Boxing DQN con overrides de hiperparámetros"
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
        help="Tasa de aprendizaje (learning rate) personalizada"
    )
    parser.add_argument(
        "--gamma",
        type=float,
        default=None,
        help="Factor de descuento (gamma) personalizado"
    )
    parser.add_argument(
        "--steps",
        type=int,
        default=None,
        help="Cantidad de pasos de simulación totales para entrenar"
    )
    parser.add_argument(
        "--run-name",
        type=str,
        default="dqn-boxing-run",
        help="Nombre de la corrida para Weights & Biases"
    )
    parser.add_argument(
        "--buffer-size",
        type=int,
        default=None,
        help="Capacidad de almacenamiento del Replay Buffer"
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=None,
        help="Tamaño de lote (batch size) para optimización"
    )
    parser.add_argument(
        "--learning-starts",
        type=int,
        default=None,
        help="Pasos aleatorios antes de comenzar la optimización"
    )
    args = parser.parse_args()

    train(
        render=args.render,
        resume_path=args.resume,
        lr=args.lr,
        gamma=args.gamma,
        steps=args.steps,
        run_name=args.run_name,
        buffer_size=args.buffer_size,
        batch_size=args.batch_size,
        learning_starts=args.learning_starts,
    )
