"""
Módulo para el entrenamiento y demostración de un agente DQN en Freeway.
Incluye nomenclatura estricta para W&B y corrección de entornos Atari.
"""

import os
import time
import argparse
import logging
from typing import Any, Dict

import gymnasium as gym
import ale_py

gym.register_envs(ale_py)

from stable_baselines3 import DQN
from stable_baselines3.common.env_util import make_atari_env
from stable_baselines3.common.vec_env import VecFrameStack
from stable_baselines3.common.callbacks import BaseCallback, CheckpointCallback, CallbackList
from wandb.integration.sb3 import WandbCallback
import wandb

logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')

class Config:
    """Configuración del proyecto."""
    PROJECT_NAME = "Etapa 0 Proyecto 2 AA Mariano Mora"
    ENV_NAME = "ALE/Freeway-v5"
    CHECKPOINT_DIR = "./checkpoints"
    MODEL_DIR = "./models"
    LOG_DIR = "./logs"

    @staticmethod
    def create_dirs():
        """Crea directorios locales."""
        for path in [Config.CHECKPOINT_DIR, Config.MODEL_DIR, Config.LOG_DIR]:
            os.makedirs(path, exist_ok=True)

class WNBNamingService:
    """Gestor de nomenclatura para W&B."""
    @staticmethod
    def get_run_name() -> str:
        api = wandb.Api()
        try:
            runs = api.runs(Config.PROJECT_NAME)
            count = sum(1 for r in runs if r.name and r.name.startswith("Run"))
            return f"Run {count + 1:02d}"
        except Exception:
            return "Run 01"

    @staticmethod
    def get_sweep_name() -> str:
        api = wandb.Api()
        try:
            sweeps = api.project(Config.PROJECT_NAME).sweeps()
            return f"Sweep {len(sweeps) + 1:02d}"
        except Exception:
            return "Sweep 01"

class AgentManager:
    """Manejador de agentes DQN."""
    def __init__(self):
        Config.create_dirs()

    def make_env(self):
        """Crea entorno con soporte ALE."""
        return VecFrameStack(make_atari_env(Config.ENV_NAME, n_envs=1, seed=42), n_stack=4)

    def train(self, total_timesteps: int):
        """Entrena al agente."""
        run_name = WNBNamingService.get_run_name()
        run = wandb.init(project=Config.PROJECT_NAME, name=run_name, sync_tensorboard=True)
        env = self.make_env()
        model = DQN("CnnPolicy", env, 
            buffer_size=100000,  # <-- ESTO ES CRÍTICO
            learning_rate=wandb.config.learning_rate, 
            batch_size=wandb.config.batch_size, 
            verbose=1)
        
        callbacks = CallbackList([
            CheckpointCallback(50000, save_path=Config.CHECKPOINT_DIR, name_prefix="dqn"),
            WandbCallback(model_save_path=f"{Config.MODEL_DIR}/{run.id}")
        ])
        
        model.learn(total_timesteps=total_timesteps, callback=callbacks)
        model.save(f"{Config.MODEL_DIR}/dqn_freeway_final")
        env.close()
        run.finish()

    def demo(self):
        """Demostración del agente."""
        env = self.make_env()
        model = DQN.load(f"{Config.MODEL_DIR}/dqn_freeway_final", env=env)
        obs = env.reset()
        try:
            while True:
                action, _ = model.predict(obs, deterministic=True)
                obs, _, _, _ = env.step(action)
                time.sleep(0.02)
        except KeyboardInterrupt:
            env.close()

def run_sweep(count: int):
    """Ejecuta barrido de parámetros."""
    sweep_config = {
        'name': WNBNamingService.get_sweep_name(),
        'method': 'bayes',
        'metric': {'name': 'rollout/ep_rew_mean', 'goal': 'maximize'},
        'parameters': {
            'learning_rate': {'min': 0.0001, 'max': 0.001},
            'batch_size': {'values': [32, 64]}
        }
    }
    sweep_id = wandb.sweep(sweep_config, project=Config.PROJECT_NAME)

    def train_wrapper():
        with wandb.init(name=WNBNamingService.get_run_name()):
            env = AgentManager().make_env()
            model = DQN("CnnPolicy", env, 
            buffer_size=100000,  # <-- ESTO ES CRÍTICO
            learning_rate=wandb.config.learning_rate, 
            batch_size=wandb.config.batch_size, 
            verbose=1)
            model.learn(total_timesteps=50000, callback=WandbCallback())
            env.close()

    wandb.agent(sweep_id, train_wrapper, count=count)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["train", "demo", "sweep"], required=True)
    parser.add_argument("--timesteps", type=int, default=1000000)
    parser.add_argument("--sweep_runs", type=int, default=15)
    args = parser.parse_args()

    if args.mode in ["train", "sweep"]: wandb.login()

    if args.mode == "train": AgentManager().train(args.timesteps)
    elif args.mode == "demo": AgentManager().demo()
    elif args.mode == "sweep": run_sweep(args.sweep_runs)