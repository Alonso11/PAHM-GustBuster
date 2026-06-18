"""
demo_dqn.py — Demostración del agente DQN entrenado jugando AirRaid.

Etapa 0: EL5857 Aprendizaje Automático, TEC, I Semestre 2026.

Carga un checkpoint ya entrenado y muestra al agente jugando en tiempo real.
NO realiza ningún aprendizaje adicional (solo inferencia).

Uso:
    python demo_dqn.py --checkpoint checkpoints/ckpt_02000000.pt
    python demo_dqn.py --checkpoint checkpoints/ckpt_02000000.pt --config config.json
    python demo_dqn.py --checkpoint checkpoints/ckpt_02000000.pt --episodes 5
"""

import argparse
import time
from pathlib import Path
from typing import Optional

import numpy as np
import torch

import gymnasium as gym
from gymnasium.wrappers import AtariPreprocessing, FrameStackObservation

# Reutilizamos los módulos definidos en train_dqn (principio DRY)
from train_dqn import Config, DQNNetwork, make_env, set_seeds

import ale_py  # noqa: F401  — registra el namespace ALE en Gymnasium
gym.register_envs(ale_py)
class DemoPlayer:
    """
    Carga un agente entrenado y lo ejecuta en modo demostración (sin aprendizaje).

    Responsabilidad única: reproducir la política guardada visualmente.
    No posee lógica de entrenamiento ni de actualización de pesos.
    """

    def __init__(self, cfg: Config, checkpoint_path: str) -> None:
        self._cfg = cfg
        self._device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        # Construir entorno temporal para obtener el número de acciones
        _tmp_env = make_env(cfg)
        n_actions = _tmp_env.action_space.n
        _tmp_env.close()

        # Solo cargamos la red online (la target no se usa en inferencia)
        self._net = DQNNetwork(n_actions, cfg.frame_stack).to(self._device)
        self._load_checkpoint(checkpoint_path)
        self._net.eval()  # Modo evaluación: desactiva dropout/batchnorm si los hubiera
        print(f"[demo] Modelo cargado desde: {checkpoint_path}")
        print(f"[demo] Dispositivo: {self._device}")
        print(f"[demo] Número de acciones: {n_actions}")

    def _load_checkpoint(self, path: str) -> None:
        """Carga los pesos de la red online desde el checkpoint."""
        if not Path(path).exists():
            raise FileNotFoundError(f"Checkpoint no encontrado: {path}")
        ckpt = torch.load(path, map_location=self._device, weights_only=True)
        self._net.load_state_dict(ckpt["online_net_state"])
        step = ckpt.get("step", "desconocido")
        print(f"[demo] Checkpoint corresponde al paso de entrenamiento: {step}")

    def _select_action_greedy(self, state: np.ndarray) -> int:
        """
        Política completamente greedy (ε=0): siempre elige la acción con mayor Q.
        No hay exploración en demostración.
        """
        with torch.no_grad():
            state_t = torch.as_tensor(
                state[np.newaxis].astype(np.float32) / 255.0,
                device=self._device,
            )
            q_values = self._net(state_t)
            return int(q_values.argmax(dim=1).item())

    def run_episodes(self, n_episodes: int = 3, delay: float = 0.0) -> None:
        """
        Ejecuta n_episodes episodios en modo visual.

        Args:
            n_episodes: Número de episodios a demostrar.
            delay: Pausa entre pasos en segundos (0 = máxima velocidad).
        """
        # Entorno con renderizado activado (modo 'human' abre ventana gráfica)
        env = make_env(self._cfg, render_mode="human")
        set_seeds(self._cfg.seed + 1000)  # Semilla diferente a entrenamiento

        total_rewards = []
        for ep in range(1, n_episodes + 1):
            obs, _ = env.reset()
            episode_reward = 0.0
            step_count = 0
            done = False

            print(f"\n[demo] ══ Episodio {ep}/{n_episodes} ══")

            while not done:
                action = self._select_action_greedy(np.array(obs))
                obs, reward, terminated, truncated, info = env.step(action)
                episode_reward += float(reward)
                step_count += 1
                done = terminated or truncated

                if delay > 0:
                    time.sleep(delay)

            total_rewards.append(episode_reward)
            print(
                f"[demo] Episodio {ep} finalizado | "
                f"Recompensa: {episode_reward:.1f} | "
                f"Pasos: {step_count}"
            )

        env.close()

        # Resumen estadístico
        arr = np.array(total_rewards)
        print("\n[demo] ══════════ Resumen ══════════")
        print(f"[demo] Episodios jugados : {n_episodes}")
        print(f"[demo] Recompensa media  : {arr.mean():.1f}")
        print(f"[demo] Recompensa máxima : {arr.max():.1f}")
        print(f"[demo] Recompensa mínima : {arr.min():.1f}")
        print(f"[demo] Desv. estándar    : {arr.std():.1f}")
        print("[demo] ════════════════════════════")


def parse_args() -> argparse.Namespace:
    """Parsea los argumentos de línea de comandos."""
    parser = argparse.ArgumentParser(
        description="Demostración del agente DQN entrenado en AirRaid"
    )
    parser.add_argument(
        "--checkpoint",
        required=True,
        help="Ruta al archivo .pt del checkpoint entrenado",
    )
    parser.add_argument(
        "--config",
        default="config.json",
        help="Ruta al archivo de configuración JSON",
    )
    parser.add_argument(
        "--episodes",
        type=int,
        default=3,
        help="Número de episodios a demostrar (default: 3)",
    )
    parser.add_argument(
        "--delay",
        type=float,
        default=0.0,
        help="Pausa entre pasos en segundos para ralentizar la demo (default: 0.0)",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    cfg = Config(args.config)
    player = DemoPlayer(cfg, args.checkpoint)
    player.run_episodes(n_episodes=args.episodes, delay=args.delay)
