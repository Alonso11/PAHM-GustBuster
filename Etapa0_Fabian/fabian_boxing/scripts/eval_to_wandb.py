"""Evaluación del modelo Boxing DQN final con telemetría en W&B (NFR-2).

Carga el modelo versionado ``models/boxing_dqn_final`` y ejecuta N episodios
en modo headless (sin renderizado), registrando en Weights & Biases la curva
de recompensa por episodio y un resumen agregado.  Esto cierra la métrica de
FR-1/NFR-2 para el **modelo entregado**: el dashboard publicado contiene la
curva de recompensa (no solo la pérdida) del agente que se versiona en el repo.

El script es independiente de ``demo.py`` (FR-19: separación entrenamiento /
demostración / evaluación) y opera headless para maximizar el rendimiento
computacional (NFR-7).

Uso::

    cd Etapa0_Fabian/fabian_boxing
    uv run python scripts/eval_to_wandb.py --episodes 20 --run-name boxing-eval-final
"""

from __future__ import annotations

import argparse
import json
import os
from typing import Dict, Any

import gymnasium as gym
import ale_py
import wandb
from stable_baselines3 import DQN
from stable_baselines3.common.atari_wrappers import AtariWrapper
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.utils import set_random_seed
from stable_baselines3.common.vec_env import DummyVecEnv, VecEnv, VecFrameStack

CONFIG_PATH = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "..", "configs", "boxing_dqn.json"
)
DEFAULT_MODEL = "models/boxing_dqn_final"


def load_config() -> Dict[str, Any]:
    with open(CONFIG_PATH, encoding="utf-8") as fh:
        return json.load(fh)


def make_env(cfg: Dict[str, Any], seed: int) -> VecEnv:
    gym.register_envs(ale_py)

    def _init() -> gym.Env:
        env = gym.make(cfg["game"], render_mode=None)
        env = AtariWrapper(env)
        # Monitor expone info["episode"] para medir recompensa por episodio.
        env = Monitor(env)
        env.reset(seed=seed)
        return env

    env = DummyVecEnv([_init])
    env.seed(seed)
    env.action_space.seed(seed)
    env = VecFrameStack(env, n_stack=cfg["n_stack"])
    return env


def evaluate(model_path: str, n_episodes: int, cfg: Dict[str, Any], seed: int) -> list[float]:
    set_random_seed(seed)
    env = make_env(cfg, seed)
    model = DQN.load(model_path, env=env, device="cpu")

    rewards: list[float] = []
    lengths: list[int] = []
    obs = env.reset()
    for ep in range(1, n_episodes + 1):
        done = False
        total_reward = 0.0
        steps = 0
        while not done:
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, done, _ = env.step(action)
            total_reward += float(reward[0])
            steps += 1
        rewards.append(total_reward)
        lengths.append(steps)
        wandb.log(
            {
                "eval/episode_reward": total_reward,
                "eval/episode_length": steps,
                "eval/episode": ep,
            }
        )
        obs = env.reset()

    env.close()
    _ = rewards, lengths
    return rewards


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluación headless del modelo Boxing DQN final con logging en W&B"
    )
    parser.add_argument("--model", type=str, default=DEFAULT_MODEL,
                        help="Ruta al modelo (sin extensión .zip)")
    parser.add_argument("--episodes", type=int, default=20,
                        help="Número de episodios de evaluación")
    parser.add_argument("--run-name", type=str, default="boxing-eval-final",
                        help="Nombre de la corrida en W&B")
    parser.add_argument("--seed", type=int, default=None,
                        help="Semilla (sobrescribe la del config)")
    args = parser.parse_args()

    cfg = load_config()
    seed = args.seed if args.seed is not None else cfg["seed"]

    run = wandb.init(
        project=cfg["wandb_project"],
        entity=cfg.get("wandb_entity"),
        config={**cfg, "eval_episodes": args.episodes, "model_path": args.model},
        name=args.run_name,
        group="evaluation",
        tags=["evaluation", "boxing", "etapa0"],
        save_code=True,
    )

    print(f"[INFO] Evaluando {args.model} durante {args.episodes} episodios (seed={seed})...")
    print(f"[INFO] W&B run: {run.url}")
    rewards = evaluate(args.model, args.episodes, cfg, seed)

    mean_r = sum(rewards) / len(rewards)
    max_r = max(rewards)
    min_r = min(rewards)
    n_wins = sum(1 for r in rewards if r > 0)

    run.summary["eval/mean_reward"] = mean_r
    run.summary["eval/max_reward"] = max_r
    run.summary["eval/min_reward"] = min_r
    run.summary["eval/win_rate"] = n_wins / len(rewards)
    run.summary["eval/num_episodes"] = len(rewards)

    print(f"[INFO] Recompensa media: {mean_r:.2f} | win rate: {n_wins}/{len(rewards)}")
    print(f"[INFO] Curva por episodio: {rewards}")
    wandb.finish()


if __name__ == "__main__":
    main()