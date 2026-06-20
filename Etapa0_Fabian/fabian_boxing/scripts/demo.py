"""Módulo de demostración para el agente Boxing DQN.stage0

Carga un modelo pre-entrenado y ejecuta una simulación visible en tiempo real.
Sigue las directrices de PEP 8 y los principios SOLID de diseño de software:
- SRP (Single Responsibility Principle): `make_env` se encarga de instanciar
  el entorno con wrappers de Atari, mientras que `demo` carga el modelo y
  gestiona el ciclo de demostración.
- PEP 8: Tipado estático (type hints) en funciones, nomenclatura en snake_case
  y espaciado estandarizado.
"""

import time
import argparse
import gymnasium as gym
import ale_py
from stable_baselines3 import DQN
from stable_baselines3.common.atari_wrappers import AtariWrapper
from stable_baselines3.common.vec_env import VecFrameStack, DummyVecEnv, VecEnv


# ── Construcción del entorno (SRP: Factoría de Entornos para Demo) ───
def make_env() -> VecEnv:
    """Instancia y prepara el entorno de simulación visible de Boxing.

    Configura el modo de renderizado visible 'human' y aplica los Wrappers de
    Atari y apilado de frames necesarios para el agente DQN.

    Returns:
        VecEnv: Entorno vectorizado configurado para renderizado interactivo.
    """
    gym.register_envs(ale_py)

    def _init() -> gym.Env:
        env = gym.make("ALE/Boxing-v5", render_mode="human")
        env = AtariWrapper(env)
        return env

    env = DummyVecEnv([_init])
    env = VecFrameStack(env, n_stack=4)
    return env


# ── Bucle de Demostración (SRP: Ejecución de Política de Control) ────
def demo(model_path: str, n_episodes: int = 5, slow: bool = False) -> None:
    """Carga un modelo entrenado de DQN y lo ejecuta en tiempo real.

    Muestra el juego de forma visible utilizando la política en modo determinista.

    Args:
        model_path: Ruta al archivo del modelo guardado (sin la extensión .zip).
        n_episodes: Cantidad de episodios a simular en la demostración.
        slow: Si es True, introduce retardos de 20ms por frame para visualización a ~50 FPS.
    """
    print(f"[INFO] Cargando modelo desde: {model_path}")
    env = make_env()
    model = DQN.load(model_path, env=env)

    print(f"[INFO] Ejecutando {n_episodes} episodio(s) en tiempo real...\n")

    for ep in range(1, n_episodes + 1):
        obs = env.reset()
        done = False
        total_reward: float = 0.0
        steps: int = 0

        while not done:
            # Deterministic=True explota la política aprendida (sin ruido exploratorio)
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, done, info = env.step(action)

            # Extraer la recompensa del entorno vectorizado
            total_reward += float(reward[0])
            steps += 1

            if slow:
                time.sleep(0.02)  # ~50 FPS para visualización humana cómoda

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
        "--model",
        type=str,
        default="models/boxing_dqn_final",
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
        slow=args.slow
    )
