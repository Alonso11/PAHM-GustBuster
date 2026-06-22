"""Módulo de demostración para el agente Boxing DQN (Stage 0).

Carga un modelo pre-entrenado y ejecuta una simulación visible en tiempo real.
Lee el entorno y el apilado de frames desde ``configs/boxing_dqn.json`` (NFR-1:
fuente única de configuración).

Sigue las directrices de PEP 8 y los principios SOLID de diseño de software:
- SRP (Single Responsibility Principle): ``make_env`` se encarga de instanciar
  el entorno con wrappers de Atari, mientras que ``demo`` carga el modelo y
  gestiona el ciclo de demostración.
- DIP: ``make_env`` depende de un diccionario de configuración abstracto, no
  de constantes hardcodeadas.
"""

import argparse
import json
import os
import time

import gymnasium as gym
import ale_py
from stable_baselines3 import DQN
from stable_baselines3.common.atari_wrappers import AtariWrapper
from stable_baselines3.common.vec_env import DummyVecEnv, VecEnv, VecFrameStack

CONFIG_PATH = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "..", "configs", "boxing_dqn.json"
)
DEFAULT_MODEL = "models/boxing_dqn_final"


def load_config(config_path: str = CONFIG_PATH) -> dict:
    """Carga el JSON de hiperparámetros (NFR-1)."""
    with open(config_path, encoding="utf-8") as fh:
        return json.load(fh)


# ── Construcción del entorno (SRP: Factoría de Entornos para Demo) ───
def make_env(cfg: dict | None = None) -> VecEnv:
    """Instancia y prepara el entorno de simulación visible de Boxing.

    Lee ``cfg["game"]`` y ``cfg["n_stack"]`` desde la configuración para no
    hardcodear el entorno ni el apilado de frames.

    Args:
        cfg: Diccionario de configuración. Si es None, se carga el default.

    Returns:
        VecEnv: Entorno vectorizado configurado para renderizado interactivo.
    """
    if cfg is None:
        cfg = load_config()
    gym.register_envs(ale_py)

    def _init() -> gym.Env:
        env = gym.make(cfg["game"], render_mode="human")
        env = AtariWrapper(env)
        return env

    env = DummyVecEnv([_init])
    env = VecFrameStack(env, n_stack=cfg["n_stack"])
    return env


# ── Bucle de Demostración (SRP: Ejecución de Política de Control) ────
def demo(model_path: str, n_episodes: int = 5, slow: bool = False) -> None:
    """Carga un modelo entrenado de DQN y lo ejecuta en tiempo real.

    Muestra el juego de forma visible utilizando la política en modo determinista.

    Args:
        model_path: Ruta al archivo del modelo guardado (sin la extensión .zip).
        n_episodes: Cantidad de episodios a simular en la demostración.
        slow: Si True, introduce retardos de 20ms por frame para ~50 FPS.
    """
    cfg = load_config()
    print(f"[INFO] Config: game={cfg['game']} | n_stack={cfg['n_stack']}")
    print(f"[INFO] Cargando modelo desde: {model_path}")
    env = make_env(cfg)
    model = DQN.load(model_path, env=env)

    print(f"[INFO] Ejecutando {n_episodes} episodio(s) en tiempo real...\n")

    for ep in range(1, n_episodes + 1):
        obs = env.reset()
        done = False
        total_reward: float = 0.0
        steps: int = 0

        while not done:
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, done, info = env.step(action)

            total_reward += float(reward[0])
            steps += 1

            if slow:
                time.sleep(0.02)

        print(
            f"  Episodio {ep:2d} | Recompensa: {total_reward:6.1f} | Pasos: {steps}"
        )

    env.close()
    print("\n[INFO] Demostración finalizada con éxito.")


# ── Entry point ────────────────────────────────────────────────────
if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Demo de ejecución visual para Boxing DQN"
    )
    parser.add_argument(
        "--config",
        type=str,
        default=CONFIG_PATH,
        help="Ruta al archivo JSON de configuración"
    )
    parser.add_argument(
        "--model",
        type=str,
        default=DEFAULT_MODEL,
        help="Ruta al modelo entrenado a cargar (nombre sin extensión .zip)"
    )
    parser.add_argument(
        "--episodes",
        type=int,
        default=5,
        help="Número de episodios a ejecutar"
    )
    parser.add_argument(
        "--slow",
        action="store_true",
        help="Introduce retardo artificial de 20ms para visualización cómoda"
    )
    args = parser.parse_args()

    demo(
        model_path=args.model,
        n_episodes=args.episodes,
        slow=args.slow,
    )
