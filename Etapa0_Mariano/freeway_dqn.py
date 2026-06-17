"""
Módulo para el entrenamiento y demostración de un agente DQN en el entorno Freeway de Atari.
Cumple con la Etapa 0 del proyecto de Aprendizaje Automático, integrando Weights & Biases,
checkpoints locales, barridos de hiperparámetros personalizables y renderizado condicional.
"""

import os
import time
import argparse
import logging
from typing import Any, Dict

import gymnasium as gym
from stable_baselines3 import DQN
from stable_baselines3.common.env_util import make_atari_env
from stable_baselines3.common.vec_env import VecFrameStack
from stable_baselines3.common.callbacks import BaseCallback, CheckpointCallback, CallbackList
from wandb.integration.sb3 import WandbCallback
import wandb

# Configuración básica de logging
logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')

class Config:
    """Clase para almacenar la configuración y constantes del proyecto."""
    PROJECT_NAME = "Etapa 0 Proyecto 2 AA Mariano Mora"
    ENV_NAME = "ALE/Freeway-v5"
    CHECKPOINT_DIR = "./checkpoints"
    MODEL_DIR = "./models"
    LOG_DIR = "./logs"
    SEED = 42

    @staticmethod
    def create_dirs():
        """Crea los directorios necesarios localmente."""
        os.makedirs(Config.CHECKPOINT_DIR, exist_ok=True)
        os.makedirs(Config.MODEL_DIR, exist_ok=True)
        os.makedirs(Config.LOG_DIR, exist_ok=True)


class EpisodeTimingCallback(BaseCallback):
    """
    Callback personalizado para registrar el tiempo por episodio en la terminal,
    cumpliendo con el requerimiento de monitoreo de tiempo en consola.
    """
    def __init__(self, verbose: int = 0):
        super().__init__(verbose)
        self.episode_start_time = time.time()
        self.total_training_time = 0.0
        self.episodes = 0

    def _on_step(self) -> bool:
        # En Stable Baselines 3, 'dones' indica si el episodio ha terminado
        dones = self.locals.get("dones")
        if dones is not None and dones[0]:
            self.episodes += 1
            ep_time = time.time() - self.episode_start_time
            self.total_training_time += ep_time
            logging.info("Episodio %d completado - Tiempo de entrenamiento: %.2f segundos",
                         self.episodes, ep_time)
            self.episode_start_time = time.time()
        return True

    def _on_training_end(self) -> None:
        logging.info("Entrenamiento finalizado. Tiempo total: %.2f segundos",
                     self.total_training_time)


class WNBNamingService:
    """Servicio para determinar los nombres incrementales de las ejecuciones en W&B."""
    @staticmethod
    def get_next_run_name() -> str:
        """Consulta la API de W&B para obtener el nombre del siguiente Run (Ej: Run 01)."""
        api = wandb.Api()
        try:
            runs = api.runs(Config.PROJECT_NAME)
            # Filtramos para contar solo los que empiezan con 'Run'
            run_count = sum(1 for r in runs if r.name and r.name.startswith("Run"))
            return f"Run {run_count + 1:02d}"
        except wandb.errors.CommError:
            return "Run 01" # El proyecto aún no existe o no hay conexión

    @staticmethod
    def get_next_sweep_name() -> str:
        """Obtiene el nombre del siguiente Sweep (Ej: Sweep 01)."""
        api = wandb.Api()
        try:
            project = api.project(Config.PROJECT_NAME)
            sweeps_count = len(project.sweeps())
            return f"Sweep {sweeps_count + 1:02d}"
        except Exception: # pylint: disable=broad-except
            return "Sweep 01"


class AgentManager:
    """Clase principal que maneja el ciclo de vida del Agente DQN (Entrenamiento y Demo)."""
    def __init__(self, render_mode: str = "rgb_array"):
        self.render_mode = render_mode
        Config.create_dirs()

    def _make_env(self, n_envs: int = 1):
        """Prepara el entorno Atari con los wrappers estándar de SB3."""
        env = make_atari_env(Config.ENV_NAME, n_envs=n_envs, seed=Config.SEED,
                             env_kwargs={"render_mode": self.render_mode})
        # Apilar 4 frames permite al agente inferir velocidad y dirección
        return VecFrameStack(env, n_stack=4)

    def train(self, total_timesteps: int, resume_path: str = None):
        """Entrena el agente DQN."""
        run_name = WNBNamingService.get_next_run_name()

        # Iniciar W&B. Si el proyecto no existe, W&B lo crea automáticamente.
        run = wandb.init(
            project=Config.PROJECT_NAME,
            name=run_name,
            sync_tensorboard=True, # Captura automáticamente pérdida y recompensa
            monitor_gym=True,
            save_code=True,
        )

        env = self._make_env()

        # Hiperparámetros de DQN
        model_kwargs = {
            "policy": "CnnPolicy",
            "env": env,
            "buffer_size": 100000,
            "learning_rate": 1e-4,
            "batch_size": 32,
            "learning_starts": 10000,
            "target_update_interval": 1000,
            "train_freq": 4,
            "gradient_steps": 1,
            "exploration_fraction": 0.1,
            "exploration_final_eps": 0.01,
            "verbose": 1,
            "tensorboard_log": Config.LOG_DIR
        }

        if resume_path and os.path.exists(resume_path):
            logging.info("Reanudando entrenamiento desde %s", resume_path)
            model = DQN.load(resume_path, env=env, tensorboard_log=Config.LOG_DIR)
        else:
            logging.info("Iniciando nuevo entrenamiento: %s", run_name)
            model = DQN(**model_kwargs)

        # Callbacks
        checkpoint_callback = CheckpointCallback(
            save_freq=50000,
            save_path=Config.CHECKPOINT_DIR,
            name_prefix="dqn_freeway"
        )
        wandb_callback = WandbCallback(
            gradient_save_freq=1000,
            model_save_path=f"{Config.MODEL_DIR}/{run.id}",
            verbose=2
        )
        timing_callback = EpisodeTimingCallback()

        callbacks = CallbackList([checkpoint_callback, wandb_callback, timing_callback])

        try:
            model.learn(total_timesteps=total_timesteps, callback=callbacks, reset_num_timesteps=False)
            model.save(f"{Config.MODEL_DIR}/dqn_freeway_final")
            logging.info("Modelo final guardado exitosamente.")
        except KeyboardInterrupt:
            logging.info("Entrenamiento interrumpido manualmente. Guardando estado actual...")
            model.save(f"{Config.MODEL_DIR}/dqn_freeway_interrupted")
        finally:
            env.close()
            run.finish()

    def demo(self, model_path: str):
        """Sistema de demostración: carga el modelo y juega en tiempo real."""
        if not os.path.exists(model_path + ".zip") and not os.path.exists(model_path):
            logging.error("No se encontró el modelo en: %s", model_path)
            return

        # Forzamos render_mode="human" para ver al agente jugar en tiempo real
        self.render_mode = "human"
        env = self._make_env()
        model = DQN.load(model_path, env=env)

        logging.info("Iniciando demostración. Presiona Ctrl+C en la terminal para detener.")
        obs = env.reset()
        try:
            while True:
                # El parámetro deterministic=True elimina la exploración aleatoria
                action, _states = model.predict(obs, deterministic=True)
                obs, _rewards, _dones, _info = env.step(action)
                # No necesitamos llamar a env.render() explícitamente si render_mode="human"
                time.sleep(0.02) # Ralentizar ligeramente para que sea visible
        except KeyboardInterrupt:
            logging.info("Demostración finalizada por el usuario.")
        finally:
            env.close()


def run_sweep(sweep_runs: int = 15):
    """Configura y ejecuta un barrido de hiperparámetros (Sweep) en W&B."""
    sweep_name = WNBNamingService.get_next_sweep_name()
    sweep_config: Dict[str, Any] = {
        'name': sweep_name,
        'method': 'bayes',
        'metric': {'name': 'rollout/ep_rew_mean', 'goal': 'maximize'},
        'parameters': {
            'learning_rate': {'min': 0.0001, 'max': 0.001},
            'batch_size': {'values': [32, 64, 128]}
        }
    }

    sweep_id = wandb.sweep(sweep_config, project=Config.PROJECT_NAME)

    def sweep_train():
        with wandb.init() as run:
            config = wandb.config
            env = AgentManager("rgb_array")._make_env() # pylint: disable=protected-access
            model = DQN("CnnPolicy", env, learning_rate=config.learning_rate,
                        batch_size=config.batch_size, tensorboard_log=Config.LOG_DIR, verbose=0)
            # Entrenamiento corto solo para validar qué hiperparámetros funcionan mejor
            model.learn(total_timesteps=50000, callback=WandbCallback())
            env.close()

    # Ejecuta el sweep con el número de iteraciones indicado por consola
    wandb.agent(sweep_id, sweep_train, count=sweep_runs)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Etapa 0 - Agente DQN Atari Freeway")
    parser.add_argument("--mode", type=str, choices=["train", "demo", "sweep"], required=True,
                        help="Modo de ejecución: train, demo o sweep.")
    parser.add_argument("--timesteps", type=int, default=1000000,
                        help="Número total de timesteps para entrenar.")
    parser.add_argument("--resume_path", type=str, default=None,
                        help="Ruta a un checkpoint para continuar el entrenamiento.")
    parser.add_argument("--model_path", type=str, default=f"{Config.MODEL_DIR}/dqn_freeway_final",
                        help="Ruta del modelo a cargar para la demo.")
    parser.add_argument("--render", action="store_true",
                        help="Activa el renderizado visual durante el entrenamiento (Bandera de depuración).")
    parser.add_argument("--sweep_runs", type=int, default=15,
                        help="Número de runs a ejecutar si el modo es sweep.")

    args = parser.parse_args()

    # Iniciar sesión en wandb (te pedirá tu API key la primera vez)
    if args.mode in ["train", "sweep"]:
        wandb.login()

    if args.mode == "train":
        r_mode = "human" if args.render else "rgb_array"
        manager = AgentManager(render_mode=r_mode)
        manager.train(total_timesteps=args.timesteps, resume_path=args.resume_path)
    elif args.mode == "demo":
        manager = AgentManager()
        manager.demo(model_path=args.model_path)
    elif args.mode == "sweep":
        run_sweep(args.sweep_runs)