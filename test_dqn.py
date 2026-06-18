"""
test_dqn.py — Pruebas unitarias con pytest (NFR-6).

Etapa 0: EL5857 Aprendizaje Automático, TEC, I Semestre 2026.

Verifica que los componentes críticos del agente DQN funcionen correctamente
antes de lanzar un entrenamiento de horas.

Ejecutar con:
    pytest test_dqn.py -v
    pytest test_dqn.py -v --tb=short
"""

import json
import os
import tempfile
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
import torch

# Importaciones del módulo bajo prueba
from train_dqn import (
    CheckpointManager,
    Config,
    DoubleDQNAgent,
    DQNNetwork,
    EpsilonScheduler,
    ReplayBuffer,
    make_env,
    set_seeds,
)


# ---------------------------------------------------------------------------
# Fixtures reutilizables
# ---------------------------------------------------------------------------

@pytest.fixture()
def sample_config(tmp_path: Path) -> Config:
    """Crea un archivo config.json mínimo para pruebas."""
    cfg_data = {
        "env_name": "ALE/AirRaid-v5",
        "seed": 0,
        "training": {
            "total_timesteps": 1000,
            "learning_rate": 1e-4,
            "batch_size": 4,
            "gamma": 0.99,
            "epsilon_start": 1.0,
            "epsilon_end": 0.05,
            "epsilon_decay_steps": 500,
            "target_update_freq": 10,
            "replay_buffer_size": 100,
            "min_replay_size": 10,
            "train_freq": 4,
            "double_dqn": True,
            "gradient_clip": 10.0,
        },
        "network": {
            "frame_stack": 4,
            "frame_skip": 4,
            "screen_size": 84,
        },
        "logging": {
            "wandb_project": "test-project",
            "checkpoint_freq": 500,
            "checkpoint_dir": str(tmp_path / "checkpoints"),
            "log_freq": 100,
        },
    }
    cfg_path = tmp_path / "config.json"
    cfg_path.write_text(json.dumps(cfg_data))
    return Config(str(cfg_path))


@pytest.fixture()
def device() -> torch.device:
    """Retorna CPU para pruebas (independiente de disponibilidad de GPU)."""
    return torch.device("cpu")


@pytest.fixture()
def n_actions() -> int:
    """Número de acciones para AirRaid (6 en la ROM estándar)."""
    return 6


# ---------------------------------------------------------------------------
# T1: Config — carga correcta desde JSON
# ---------------------------------------------------------------------------

class TestConfig:
    """Verifica que Config lea correctamente todos los parámetros del JSON."""

    def test_loads_env_name(self, sample_config: Config) -> None:
        assert sample_config.env_name == "ALE/AirRaid-v5"

    def test_loads_seed(self, sample_config: Config) -> None:
        assert sample_config.seed == 0

    def test_loads_training_params(self, sample_config: Config) -> None:
        assert sample_config.batch_size == 4
        assert sample_config.gamma == pytest.approx(0.99)
        assert sample_config.double_dqn is True

    def test_missing_file_raises(self, tmp_path: Path) -> None:
        with pytest.raises(FileNotFoundError):
            Config(str(tmp_path / "nonexistent.json"))


# ---------------------------------------------------------------------------
# T2: DQNNetwork — forma de salida correcta
# ---------------------------------------------------------------------------

class TestDQNNetwork:
    """Verifica que la red neuronal produzca tensores de la dimensión correcta."""

    def test_output_shape_matches_n_actions(self, n_actions: int) -> None:
        net = DQNNetwork(n_actions, frame_stack=4)
        batch = torch.zeros(2, 4, 84, 84)  # batch_size=2, frame_stack=4, 84x84
        output = net(batch)
        assert output.shape == (2, n_actions), (
            f"Esperado (2, {n_actions}), obtenido {output.shape}"
        )

    def test_output_is_finite(self, n_actions: int) -> None:
        """La red no debe producir NaN o Inf con entrada cero."""
        net = DQNNetwork(n_actions, frame_stack=4)
        batch = torch.zeros(1, 4, 84, 84)
        output = net(batch)
        assert torch.isfinite(output).all(), "La red produjo NaN o Inf"

    def test_different_actions_count(self) -> None:
        """La red debe funcionar con cualquier número de acciones."""
        for n in [2, 6, 18]:
            net = DQNNetwork(n, frame_stack=4)
            out = net(torch.zeros(1, 4, 84, 84))
            assert out.shape[1] == n


# ---------------------------------------------------------------------------
# T3: ReplayBuffer — almacenamiento y muestreo
# ---------------------------------------------------------------------------

class TestReplayBuffer:
    """Verifica el comportamiento del buffer de experiencias."""

    def test_push_and_len(self, device: torch.device) -> None:
        buf = ReplayBuffer(capacity=50, device=device)
        state = np.zeros((4, 84, 84), dtype=np.uint8)
        for i in range(10):
            buf.push(state, i % 6, 1.0, state, False)
        assert len(buf) == 10

    def test_capacity_limit(self, device: torch.device) -> None:
        """El buffer no debe exceder su capacidad."""
        buf = ReplayBuffer(capacity=5, device=device)
        state = np.zeros((4, 84, 84), dtype=np.uint8)
        for _ in range(20):
            buf.push(state, 0, 0.0, state, False)
        assert len(buf) == 5

    def test_sample_shapes(self, device: torch.device, n_actions: int) -> None:
        """Las muestras deben tener la forma correcta."""
        buf = ReplayBuffer(capacity=100, device=device)
        state = np.zeros((4, 84, 84), dtype=np.uint8)
        for _ in range(32):
            buf.push(state, 0, 1.0, state, False)

        states, actions, rewards, next_states, dones = buf.sample(16)
        assert states.shape == (16, 4, 84, 84)
        assert actions.shape == (16,)
        assert rewards.shape == (16,)
        assert next_states.shape == (16, 4, 84, 84)
        assert dones.shape == (16,)

    def test_sample_normalized(self, device: torch.device) -> None:
        """Los estados muestreados deben estar normalizados en [0, 1]."""
        buf = ReplayBuffer(capacity=50, device=device)
        state = np.full((4, 84, 84), 255, dtype=np.uint8)
        for _ in range(20):
            buf.push(state, 0, 1.0, state, False)
        states, *_ = buf.sample(10)
        assert states.max().item() <= 1.0 + 1e-6
        assert states.min().item() >= -1e-6


# ---------------------------------------------------------------------------
# T4: EpsilonScheduler — valores en los extremos y durante el decaimiento
# ---------------------------------------------------------------------------

class TestEpsilonScheduler:
    """Verifica el comportamiento del scheduler de exploración."""

    def test_starts_at_epsilon_start(self) -> None:
        scheduler = EpsilonScheduler(start=1.0, end=0.05, decay_steps=1000)
        assert scheduler.value(0) == pytest.approx(1.0)

    def test_ends_at_epsilon_end(self) -> None:
        scheduler = EpsilonScheduler(start=1.0, end=0.05, decay_steps=1000)
        assert scheduler.value(1000) == pytest.approx(0.05)

    def test_monotonically_decreasing(self) -> None:
        scheduler = EpsilonScheduler(start=1.0, end=0.05, decay_steps=1000)
        values = [scheduler.value(t) for t in range(0, 1100, 100)]
        assert all(v1 >= v2 for v1, v2 in zip(values, values[1:]))

    def test_saturates_after_decay(self) -> None:
        """Epsilon no debe caer por debajo de epsilon_end."""
        scheduler = EpsilonScheduler(start=1.0, end=0.05, decay_steps=500)
        assert scheduler.value(10000) == pytest.approx(0.05)


# ---------------------------------------------------------------------------
# T5: DoubleDQNAgent — acción, entrenamiento, checkpoint
# ---------------------------------------------------------------------------

class TestDoubleDQNAgent:
    """Verifica el comportamiento del agente."""

    def test_select_action_returns_valid_action(
        self, sample_config: Config, device: torch.device, n_actions: int
    ) -> None:
        agent = DoubleDQNAgent(sample_config, n_actions, device)
        state = np.zeros((4, 84, 84), dtype=np.uint8)
        action = agent.select_action(state, epsilon=0.0)  # Greedy
        assert 0 <= action < n_actions

    def test_select_action_shape_with_random(
        self, sample_config: Config, device: torch.device, n_actions: int
    ) -> None:
        """Con epsilon=1 siempre elige aleatoriamente."""
        agent = DoubleDQNAgent(sample_config, n_actions, device)
        state = np.zeros((4, 84, 84), dtype=np.uint8)
        actions = {agent.select_action(state, epsilon=1.0) for _ in range(100)}
        # Con 100 muestras sobre 6 acciones debería haber más de 1 acción distinta
        assert len(actions) > 1

    def test_train_step_returns_loss(
        self, sample_config: Config, device: torch.device, n_actions: int
    ) -> None:
        agent = DoubleDQNAgent(sample_config, n_actions, device)
        buf = ReplayBuffer(50, device)
        state = np.zeros((4, 84, 84), dtype=np.uint8)
        for _ in range(sample_config.min_replay_size + 5):
            buf.push(state, 0, 1.0, state, False)
        loss = agent.train_step(buf)
        assert loss is not None
        assert np.isfinite(loss)

    def test_train_step_returns_none_when_buffer_empty(
        self, sample_config: Config, device: torch.device, n_actions: int
    ) -> None:
        agent = DoubleDQNAgent(sample_config, n_actions, device)
        buf = ReplayBuffer(50, device)  # Buffer vacío
        loss = agent.train_step(buf)
        assert loss is None

    def test_checkpoint_save_load_roundtrip(
        self,
        sample_config: Config,
        device: torch.device,
        n_actions: int,
        tmp_path: Path,
    ) -> None:
        """El checkpoint guardado debe restaurar el estado exactamente (NFR-3)."""
        agent = DoubleDQNAgent(sample_config, n_actions, device)
        ckpt_path = str(tmp_path / "test_checkpoint.pt")

        # Guardar
        agent.save(ckpt_path, step=42, epsilon=0.3)
        assert Path(ckpt_path).exists(), "El archivo de checkpoint no fue creado"

        # Crear un agente nuevo y cargar
        agent2 = DoubleDQNAgent(sample_config, n_actions, device)
        step, epsilon = agent2.load(ckpt_path)

        assert step == 42
        assert epsilon == pytest.approx(0.3)

        # Verificar que los pesos son idénticos
        for p1, p2 in zip(
            agent.online_net.parameters(), agent2.online_net.parameters()
        ):
            assert torch.allclose(p1, p2), "Los pesos no coinciden tras cargar checkpoint"

    def test_target_network_update(
        self, sample_config: Config, device: torch.device, n_actions: int
    ) -> None:
        """Tras update_target_network, online y target deben tener los mismos pesos."""
        agent = DoubleDQNAgent(sample_config, n_actions, device)
        # Hacer un paso de gradiente para divergir online de target
        buf = ReplayBuffer(50, device)
        state = np.zeros((4, 84, 84), dtype=np.uint8)
        for _ in range(sample_config.min_replay_size + 5):
            buf.push(state, 0, 1.0, state, False)
        agent.train_step(buf)

        agent.update_target_network()
        for p_on, p_tgt in zip(
            agent.online_net.parameters(), agent.target_net.parameters()
        ):
            assert torch.allclose(p_on, p_tgt)


# ---------------------------------------------------------------------------
# T6: CheckpointManager
# ---------------------------------------------------------------------------

class TestCheckpointManager:
    """Verifica la lógica del gestor de checkpoints."""

    def test_should_save_at_correct_steps(self, tmp_path: Path) -> None:
        mgr = CheckpointManager(str(tmp_path), freq=100)
        assert mgr.should_save(0) is True
        assert mgr.should_save(100) is True
        assert mgr.should_save(50) is False
        assert mgr.should_save(200) is True

    def test_latest_returns_none_when_empty(self, tmp_path: Path) -> None:
        mgr = CheckpointManager(str(tmp_path), freq=100)
        assert mgr.latest() is None

    def test_path_format(self, tmp_path: Path) -> None:
        mgr = CheckpointManager(str(tmp_path), freq=100)
        path = mgr.path(12345)
        assert "00012345" in path
        assert path.endswith(".pt")


# ---------------------------------------------------------------------------
# T7: Reproducibilidad — set_seeds
# ---------------------------------------------------------------------------

class TestReproducibility:
    """Verifica que set_seeds garantiza resultados deterministas."""

    def test_same_seed_produces_same_actions(
        self, sample_config: Config, device: torch.device, n_actions: int
    ) -> None:
        state = np.zeros((4, 84, 84), dtype=np.uint8)

        set_seeds(42)
        agent1 = DoubleDQNAgent(sample_config, n_actions, device)
        actions1 = [agent1.select_action(state, epsilon=0.5) for _ in range(20)]

        set_seeds(42)
        agent2 = DoubleDQNAgent(sample_config, n_actions, device)
        actions2 = [agent2.select_action(state, epsilon=0.5) for _ in range(20)]

        assert actions1 == actions2, "Semillas iguales deberían producir acciones iguales"


# ---------------------------------------------------------------------------
# T8: Entorno — construcción y observación válida
# ---------------------------------------------------------------------------

class TestEnvironment:
    """Verifica que el entorno se construye correctamente con los wrappers."""

    def test_env_observation_shape(self, sample_config: Config) -> None:
        env = make_env(sample_config)
        obs, _ = env.reset(seed=0)
        obs_arr = np.array(obs)
        assert obs_arr.shape == (sample_config.frame_stack, 84, 84), (
            f"Forma de observación incorrecta: {obs_arr.shape}"
        )
        env.close()

    def test_env_action_space(self, sample_config: Config) -> None:
        env = make_env(sample_config)
        assert env.action_space.n > 0
        env.close()

    def test_env_step_returns_valid_obs(self, sample_config: Config) -> None:
        env = make_env(sample_config)
        obs, _ = env.reset(seed=0)
        action = env.action_space.sample()
        next_obs, reward, terminated, truncated, _ = env.step(action)
        next_arr = np.array(next_obs)
        assert next_arr.shape == (sample_config.frame_stack, 84, 84)
        assert np.isfinite(float(reward))
        assert isinstance(terminated, bool)
        env.close()
