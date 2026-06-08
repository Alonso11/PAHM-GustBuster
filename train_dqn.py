"""
train_dqn.py — Entrenamiento de agente Double DQN para AirRaid (Atari).

Etapa 0: EL5857 Aprendizaje Automático, TEC, I Semestre 2026.

Uso:
    python train_dqn.py [--config config.json] [--debug]
    python train_dqn.py --config config.json --debug --resume checkpoints/ckpt_100000.pt
"""

import argparse
import json
import os
import random
import time
from collections import deque
from pathlib import Path
from typing import Deque, Dict, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import wandb

import gymnasium as gym
from gymnasium.wrappers import (
    AtariPreprocessing,
    FrameStackObservation,
    RecordVideo,
)

import ale_py  # noqa: F401  — registra el namespace ALE en Gymnasium
gym.register_envs(ale_py)

# ---------------------------------------------------------------------------
# Principio SRP: cada clase tiene una única responsabilidad
# ---------------------------------------------------------------------------

class Config:
    """Carga y expone la configuración desde un archivo JSON externo (NFR-1)."""

    def __init__(self, path: str = "config.json") -> None:
        with open(path, encoding="utf-8") as fh:
            data = json.load(fh)
        self.env_name: str = data["env_name"]
        self.seed: int = data["seed"]
        t = data["training"]
        self.total_timesteps: int = t["total_timesteps"]
        self.learning_rate: float = t["learning_rate"]
        self.batch_size: int = t["batch_size"]
        self.gamma: float = t["gamma"]
        self.epsilon_start: float = t["epsilon_start"]
        self.epsilon_end: float = t["epsilon_end"]
        self.epsilon_decay_steps: int = t["epsilon_decay_steps"]
        self.target_update_freq: int = t["target_update_freq"]
        self.replay_buffer_size: int = t["replay_buffer_size"]
        self.min_replay_size: int = t["min_replay_size"]
        self.train_freq: int = t["train_freq"]
        self.double_dqn: bool = t["double_dqn"]
        self.gradient_clip: float = t["gradient_clip"]
        n = data["network"]
        self.frame_stack: int = n["frame_stack"]
        self.frame_skip: int = n["frame_skip"]
        self.screen_size: int = n["screen_size"]
        lg = data["logging"]
        self.wandb_project: str = lg["wandb_project"]
        self.checkpoint_freq: int = lg["checkpoint_freq"]
        self.checkpoint_dir: str = lg["checkpoint_dir"]
        self.log_freq: int = lg["log_freq"]


class ReplayBuffer:
    """
    Repositorio de experiencias (Experience Replay) circular.

    Almacena transiciones (s, a, r, s', done) y permite muestreo aleatorio.
    El muestreo aleatorio rompe la correlación temporal entre muestras,
    estabilizando el entrenamiento.
    """

    def __init__(self, capacity: int, device: torch.device) -> None:
        self._capacity = capacity
        self._device = device
        self._buffer: Deque = deque(maxlen=capacity)

    def push(
        self,
        state: np.ndarray,
        action: int,
        reward: float,
        next_state: np.ndarray,
        done: bool,
    ) -> None:
        """Agrega una transición al buffer."""
        self._buffer.append((state, action, reward, next_state, done))

    def sample(
        self, batch_size: int
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Muestrea un mini-batch aleatorio y retorna tensores listos para la GPU."""
        batch = random.sample(self._buffer, batch_size)
        states, actions, rewards, next_states, dones = zip(*batch)

        states_t = torch.as_tensor(
            np.array(states, dtype=np.float32) / 255.0, device=self._device
        )
        actions_t = torch.as_tensor(
            np.array(actions, dtype=np.int64), device=self._device
        )
        rewards_t = torch.as_tensor(
            np.array(rewards, dtype=np.float32), device=self._device
        )
        next_states_t = torch.as_tensor(
            np.array(next_states, dtype=np.float32) / 255.0, device=self._device
        )
        dones_t = torch.as_tensor(
            np.array(dones, dtype=np.float32), device=self._device
        )
        return states_t, actions_t, rewards_t, next_states_t, dones_t

    def __len__(self) -> int:
        return len(self._buffer)


class DQNNetwork(nn.Module):
    """
    Red neuronal convolucional para aproximar Q(s, a).

    Arquitectura basada en Mnih et al. (2015):
    - Tres capas convolucionales para extraer características espaciales de los frames.
    - Dos capas fully-connected para mapear características → valores Q por acción.

    Por qué esta arquitectura:
    - Las conv capturan patrones locales (sprites, proyectiles en AirRaid).
    - El frame stack (4 frames) permite inferir velocidad y dirección de objetos.
    """

    def __init__(self, n_actions: int, frame_stack: int = 4) -> None:
        super().__init__()
        self.conv = nn.Sequential(
            # Conv1: detecta bordes y formas básicas
            nn.Conv2d(frame_stack, 32, kernel_size=8, stride=4),
            nn.ReLU(),
            # Conv2: combina características locales en patrones más complejos
            nn.Conv2d(32, 64, kernel_size=4, stride=2),
            nn.ReLU(),
            # Conv3: características de alto nivel (objetos completos)
            nn.Conv2d(64, 64, kernel_size=3, stride=1),
            nn.ReLU(),
        )
        # Calcula automáticamente el tamaño de salida de las conv
        conv_out_size = self._get_conv_out((frame_stack, 84, 84))
        self.fc = nn.Sequential(
            nn.Linear(conv_out_size, 512),
            nn.ReLU(),
            nn.Linear(512, n_actions),
        )

    def _get_conv_out(self, shape: Tuple[int, ...]) -> int:
        """Pasa un tensor dummy para calcular la dimensión de salida de las conv."""
        dummy = torch.zeros(1, *shape)
        out = self.conv(dummy)
        return int(np.prod(out.size()))

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # pylint: disable=arguments-renamed
        """Forward pass: retorna los valores Q para cada acción."""
        features = self.conv(x)
        features = features.view(features.size(0), -1)
        return self.fc(features)


class EpsilonScheduler:
    """
    Gestiona el decaimiento lineal de epsilon (exploración-explotación).

    Al inicio epsilon=1 (exploración total). Decae linealmente hasta epsilon_end.
    Esto permite al agente explorar el espacio de estados antes de explotar
    la política aprendida.
    """

    def __init__(
        self, start: float, end: float, decay_steps: int
    ) -> None:
        self._start = start
        self._end = end
        self._decay_steps = decay_steps

    def value(self, step: int) -> float:
        """Retorna el valor actual de epsilon dado el paso de entrenamiento."""
        fraction = min(1.0, step / self._decay_steps)
        return self._start + fraction * (self._end - self._start)


class DoubleDQNAgent:
    """
    Agente Double DQN (van Hasselt et al., 2015).

    Diferencia clave vs DQN estándar:
    - DQN: target = r + γ * max_a Q_target(s', a)
    - Double DQN: target = r + γ * Q_target(s', argmax_a Q_online(s', a))

    Esto separa la selección de acción (red online) del cálculo de valor (red target),
    reduciendo la sobreestimación sistemática de Q que sufre el DQN estándar.
    """

    def __init__(self, cfg: Config, n_actions: int, device: torch.device) -> None:
        self._cfg = cfg
        self._n_actions = n_actions
        self._device = device

        # Red online: se actualiza en cada paso de entrenamiento
        self.online_net = DQNNetwork(n_actions, cfg.frame_stack).to(device)
        # Red target: se actualiza periódicamente (cada target_update_freq pasos)
        # Esto estabiliza los objetivos de entrenamiento (fixed targets)
        self.target_net = DQNNetwork(n_actions, cfg.frame_stack).to(device)
        self.target_net.load_state_dict(self.online_net.state_dict())
        self.target_net.eval()

        self._optimizer = optim.Adam(
            self.online_net.parameters(), lr=cfg.learning_rate
        )
        self._loss_fn = nn.SmoothL1Loss()  # Huber loss: más robusta a outliers que MSE

    def select_action(self, state: np.ndarray, epsilon: float) -> int:
        """
        Política ε-greedy: con probabilidad ε elige acción aleatoria (exploración),
        con probabilidad 1-ε elige la acción con mayor Q (explotación).
        """
        if random.random() < epsilon:
            return random.randrange(self._n_actions)
        with torch.no_grad():
            state_t = torch.as_tensor(
                state[np.newaxis].astype(np.float32) / 255.0,
                device=self._device,
            )
            q_values = self.online_net(state_t)
            return int(q_values.argmax(dim=1).item())

    def train_step(
        self, replay_buffer: ReplayBuffer
    ) -> Optional[float]:
        """Realiza un paso de optimización sobre un mini-batch del replay buffer."""
        if len(replay_buffer) < self._cfg.min_replay_size:
            return None

        states, actions, rewards, next_states, dones = replay_buffer.sample(
            self._cfg.batch_size
        )

        # Q(s, a) — valores actuales para las acciones tomadas
        current_q = self.online_net(states).gather(1, actions.unsqueeze(1)).squeeze(1)

        with torch.no_grad():
            if self._cfg.double_dqn:
                # Double DQN: la red online elige la acción, la target evalúa su valor
                next_actions = self.online_net(next_states).argmax(dim=1)
                next_q = (
                    self.target_net(next_states)
                    .gather(1, next_actions.unsqueeze(1))
                    .squeeze(1)
                )
            else:
                # DQN estándar: max Q de la red target
                next_q = self.target_net(next_states).max(dim=1)[0]

            # Bellman target: r + γ * Q(s', a*) si no es estado terminal
            target_q = rewards + self._cfg.gamma * next_q * (1.0 - dones)

        loss = self._loss_fn(current_q, target_q)
        self._optimizer.zero_grad()
        loss.backward()
        # Gradient clipping: previene explosión de gradientes
        nn.utils.clip_grad_norm_(
            self.online_net.parameters(), self._cfg.gradient_clip
        )
        self._optimizer.step()
        return float(loss.item())

    def update_target_network(self) -> None:
        """Copia los pesos de la red online a la red target (hard update)."""
        self.target_net.load_state_dict(self.online_net.state_dict())

    def save(self, path: str, step: int, epsilon: float) -> None:
        """Guarda checkpoint completo para reanudar entrenamiento (NFR-3)."""
        torch.save(
            {
                "step": step,
                "epsilon": epsilon,
                "online_net_state": self.online_net.state_dict(),
                "target_net_state": self.target_net.state_dict(),
                "optimizer_state": self._optimizer.state_dict(),
            },
            path,
        )

    def load(self, path: str) -> Tuple[int, float]:
        """Carga checkpoint y retorna el paso y epsilon donde se dejó."""
        ckpt = torch.load(path, map_location=self._device, weights_only=True)
        self.online_net.load_state_dict(ckpt["online_net_state"])
        self.target_net.load_state_dict(ckpt["target_net_state"])
        self._optimizer.load_state_dict(ckpt["optimizer_state"])
        return ckpt["step"], ckpt["epsilon"]


class CheckpointManager:
    """Gestiona el almacenamiento periódico de checkpoints (NFR-3)."""

    def __init__(self, directory: str, freq: int) -> None:
        self._directory = Path(directory)
        self._directory.mkdir(parents=True, exist_ok=True)
        self._freq = freq

    def should_save(self, step: int) -> bool:
        """Retorna True si corresponde guardar en este paso."""
        return step % self._freq == 0

    def path(self, step: int) -> str:
        """Genera la ruta del checkpoint para el paso dado."""
        return str(self._directory / f"ckpt_{step:08d}.pt")

    def latest(self) -> Optional[str]:
        """Retorna la ruta del checkpoint más reciente, o None si no existe."""
        checkpoints = sorted(self._directory.glob("ckpt_*.pt"))
        return str(checkpoints[-1]) if checkpoints else None


class WandBLogger:
    """Encapsula el registro de métricas en Weights & Biases (NFR-2)."""

    def __init__(self, project: str, config: Dict) -> None:
        wandb.init(project=project, config=config)

    def log(self, metrics: Dict, step: int) -> None:
        """Registra un diccionario de métricas en el paso dado."""
        wandb.log(metrics, step=step)

    def finish(self) -> None:
        """Cierra la sesión de W&B."""
        wandb.finish()


def make_env(cfg: Config, render_mode: Optional[str] = None) -> gym.Env:
    """
    Construye el entorno Atari con los wrappers estándar de preprocesamiento.

    Preprocesamiento aplicado:
    - Escala de grises + resize a 84×84: reduce dimensionalidad
    - Frame skip (4): acelera el entrenamiento, el agente decide cada 4 frames
    - Frame stack (4): el agente ve los últimos 4 frames → puede inferir velocidad
    """
    env = gym.make(cfg.env_name, render_mode=render_mode, frameskip=1)
    env = AtariPreprocessing(
        env,
        noop_max=30,                 # Acciones noop al inicio: diversifica estados iniciales
        frame_skip=cfg.frame_skip,
        screen_size=cfg.screen_size,
        grayscale_obs=True,
        grayscale_newaxis=False,
        scale_obs=False,             # Normalización manual en el agente (uint8 en buffer)
        terminal_on_life_loss=False,  # Cada pérdida de vida = fin de episodio → aprende a evitarlas
    )
    env = FrameStackObservation(env, stack_size=cfg.frame_stack)
    return env


def set_seeds(seed: int) -> None:
    """Fija semillas para reproducibilidad completa (NFR-4)."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.backends.cudnn.deterministic = True


def train(cfg: Config, debug: bool = False, resume: Optional[str] = None) -> None:
    """
    Bucle principal de entrenamiento.

    Flujo:
    1. Inicializar entorno, agente, buffer y logger.
    2. Recolectar transiciones con política ε-greedy.
    3. Cada train_freq pasos: optimizar la red online.
    4. Cada target_update_freq pasos: sincronizar red target.
    5. Cada checkpoint_freq pasos: guardar checkpoint + loguear en W&B.
    """
    set_seeds(cfg.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[train] Dispositivo: {device}")

    render_mode = "human" if debug else None
    env = make_env(cfg, render_mode=render_mode)
    n_actions = env.action_space.n

    agent = DoubleDQNAgent(cfg, n_actions, device)
    replay_buffer = ReplayBuffer(cfg.replay_buffer_size, device)
    epsilon_scheduler = EpsilonScheduler(
        cfg.epsilon_start, cfg.epsilon_end, cfg.epsilon_decay_steps
    )
    checkpoint_mgr = CheckpointManager(cfg.checkpoint_dir, cfg.checkpoint_freq)

    # Registrar hiperparámetros en W&B
    logger = WandBLogger(
        cfg.wandb_project,
        config={
            "env": cfg.env_name,
            "double_dqn": cfg.double_dqn,
            "lr": cfg.learning_rate,
            "batch_size": cfg.batch_size,
            "gamma": cfg.gamma,
            "epsilon_start": cfg.epsilon_start,
            "epsilon_end": cfg.epsilon_end,
            "epsilon_decay_steps": cfg.epsilon_decay_steps,
            "replay_buffer_size": cfg.replay_buffer_size,
            "target_update_freq": cfg.target_update_freq,
            "frame_stack": cfg.frame_stack,
            "frame_skip": cfg.frame_skip,
            "seed": cfg.seed,
        },
    )

    # Reanudar desde checkpoint si se especifica (NFR-3)
    start_step = 0
    if resume:
        start_step, _ = agent.load(resume)
        print(f"[train] Reanudando desde paso {start_step} ({resume})")
    elif (latest := checkpoint_mgr.latest()) is not None:
        start_step, _ = agent.load(latest)
        print(f"[train] Reanudando desde checkpoint más reciente: {latest}")

    obs, _ = env.reset(seed=cfg.seed)
    episode_reward = 0.0
    episode_count = 0
    episode_start_step = start_step
    losses = []
    t_start = time.time()

    print(f"[train] Iniciando entrenamiento: {cfg.total_timesteps} pasos totales.")
    print(f"[train] Acciones disponibles: {n_actions}")

    for step in range(start_step, cfg.total_timesteps):
        epsilon = epsilon_scheduler.value(step)
        action = agent.select_action(np.array(obs), epsilon)

        next_obs, reward, terminated, truncated, _ = env.step(action)
        done = terminated or truncated
        # Reward clipping: estabiliza el entrenamiento normalizando magnitudes
        clipped_reward = float(np.clip(float(reward), -1.0, 1.0))
        replay_buffer.push(np.array(obs), action, clipped_reward, np.array(next_obs), done)
        obs = next_obs
        episode_reward += float(reward)

        # Entrenamiento periódico
        if step % cfg.train_freq == 0:
            loss = agent.train_step(replay_buffer)
            if loss is not None:
                losses.append(loss)

        # Actualización periódica de la red target
        if step % cfg.target_update_freq == 0:
            agent.update_target_network()

        # Checkpoint periódico
        if checkpoint_mgr.should_save(step) and step > start_step:
            ckpt_path = checkpoint_mgr.path(step)
            agent.save(ckpt_path, step, epsilon)
            print(f"[train] Checkpoint guardado: {ckpt_path}")

        # Log periódico de métricas de paso
        if step % cfg.log_freq == 0 and losses:
            avg_loss = float(np.mean(losses[-100:]))
            steps_per_sec = (step - start_step) / max(1.0, time.time() - t_start)
            logger.log(
                {
                    "step/loss": avg_loss,
                    "step/epsilon": epsilon,
                    "step/buffer_size": len(replay_buffer),
                    "step/steps_per_sec": steps_per_sec,
                },
                step=step,
            )

        # Al terminar un episodio
        if done:
            episode_len = step - episode_start_step
            print(
                f"[train] Ep {episode_count:4d} | "
                f"paso {step:7d} | "
                f"reward {episode_reward:7.1f} | "
                f"eps {epsilon:.3f} | "
                f"len {episode_len}"
            )
            logger.log(
                {
                    "episode/reward": episode_reward,
                    "episode/length": episode_len,
                    "episode/epsilon": epsilon,
                },
                step=step,
            )
            obs, _ = env.reset()
            episode_reward = 0.0
            episode_count += 1
            episode_start_step = step

    # Checkpoint final
    final_path = checkpoint_mgr.path(cfg.total_timesteps)
    agent.save(final_path, cfg.total_timesteps, cfg.epsilon_end)
    print(f"[train] Entrenamiento completo. Modelo final: {final_path}")
    env.close()
    logger.finish()


def parse_args() -> argparse.Namespace:
    """Parsea argumentos de línea de comandos."""
    parser = argparse.ArgumentParser(description="Entrenamiento DQN — AirRaid Atari")
    parser.add_argument(
        "--config", default="config.json", help="Ruta al archivo de configuración JSON"
    )
    parser.add_argument(
        "--debug",
        action="store_true",
        help="Activa renderizado en tiempo real (útil para depuración visual)",
    )
    parser.add_argument(
        "--resume",
        default=None,
        help="Ruta a un checkpoint específico desde el cual reanudar",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    config = Config(args.config)
    train(config, debug=args.debug, resume=args.resume)
