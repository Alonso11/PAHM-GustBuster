# Copyright (C) 2024-2026 Equipo py2-glmpv
# EL5857 Aprendizaje Automático, ITCR — I Semestre 2026
# Etapa 3: Pruebas unitarias del entorno RL — NFR-6
"""Pruebas unitarias para PAHMRLEnv (Etapa 3).

Cubre los requisitos de NFR-6:
  (d) El entorno Gymnasium modificado acepta perturbaciones y produce
      observaciones válidas.
  (e) Los puntos de control se guardan y cargan correctamente.
  + Verificaciones propias de la Etapa 3:
      - La observación tiene la dimensionalidad correcta (5-dim).
      - El setpoint θ_ref se refleja en la observación.
      - La recompensa es mayor cuando el error es pequeño.
      - Domain Randomization produce estados iniciales distintos.
      - El entorno termina cuando supera reset_angle_deg.

Para ejecutar (desde la raíz del proyecto):
    pytest pahm_model/tests/test_rl_env.py -v
"""

import os
import sys
import tempfile

import numpy as np
import pytest

# ── Rutas ─────────────────────────────────────────────────────────────────────
GYM_DIR = os.path.join(os.path.dirname(__file__), "..", "..", "gym_wrapper")
sys.path.insert(0, GYM_DIR)

MODEL_PATH = os.path.join(
    os.path.dirname(__file__), "..", "pahm_ode_v4_best.pth"
)
CONFIG_PATH = os.path.join(GYM_DIR, "config.json")

# Skip todo el módulo si falta el checkpoint o la config — evita fallos
# duros en máquinas sin los artefactos de Etapa 3 (criteria del L2.5 audit).
pytestmark = pytest.mark.skipif(
    not os.path.exists(MODEL_PATH) or not os.path.exists(CONFIG_PATH),
    reason=(
        f"Requiere {MODEL_PATH} y {CONFIG_PATH} (artefactos de Etapa 3). "
        "Ejecute el entrenamiento de la ODE o desempaquete el checkpoint."
    ),
)


# ── Fixture compartido ────────────────────────────────────────────────────────

@pytest.fixture(scope="module")
def env():
    """Crea una instancia del entorno RL sin viento (determinista)."""
    from pahm_rl_env import PAHMRLEnv

    e = PAHMRLEnv(
        model_path=MODEL_PATH,
        render_mode=None,
        config_path=CONFIG_PATH,
        use_wind=False,
        wind_seed=0,
    )
    yield e
    e.close()


@pytest.fixture(scope="module")
def env_wind():
    """Entorno RL con viento activo."""
    from pahm_rl_env import PAHMRLEnv

    e = PAHMRLEnv(
        model_path=MODEL_PATH,
        render_mode=None,
        config_path=CONFIG_PATH,
        use_wind=True,
        wind_seed=42,
    )
    yield e
    e.close()


# ─────────────────────────────────────────────────────────────────────────────
# 1. Dimensionalidad de la observación
# ─────────────────────────────────────────────────────────────────────────────

def test_observation_shape(env):
    """La observación tiene 5 componentes (sin θ, cos θ, θ̇, sin e, cos e)."""
    obs, _ = env.reset()
    assert obs.shape == (5,), f"Esperado (5,), obtenido {obs.shape}"


def test_observation_dtype(env):
    """La observación es float32."""
    obs, _ = env.reset()
    assert obs.dtype == np.float32


def test_observation_within_bounds(env):
    """Todos los componentes caen dentro del espacio de observación declarado."""
    obs, _ = env.reset()
    lo = env.observation_space.low
    hi = env.observation_space.high
    assert np.all(obs >= lo) and np.all(obs <= hi), (
        f"Observación fuera de rango: {obs}"
    )


# ─────────────────────────────────────────────────────────────────────────────
# 2. Setpoint θ_ref reflejado en la observación
# ─────────────────────────────────────────────────────────────────────────────

def test_theta_ref_reflected_in_obs(env):
    """Sin(error) y cos(error) deben reflejar θ_ref en el reset."""
    theta_ref = np.deg2rad(30.0)
    obs, _ = env.reset(options={"theta_ref": theta_ref, "initial_state": [0.0, 0.0]})

    # En estado θ=0, error = 0 - θ_ref = -θ_ref
    expected_sin_e = float(np.sin(-theta_ref))
    expected_cos_e = float(np.cos(-theta_ref))

    assert abs(obs[3] - expected_sin_e) < 1e-4, (
        f"sin(e) incorrecto: {obs[3]:.4f} vs {expected_sin_e:.4f}"
    )
    assert abs(obs[4] - expected_cos_e) < 1e-4, (
        f"cos(e) incorrecto: {obs[4]:.4f} vs {expected_cos_e:.4f}"
    )


def test_zero_error_obs(env):
    """Cuando θ = θ_ref, sin(e)≈0 y cos(e)≈1."""
    theta_ref = np.deg2rad(20.0)
    # Forzar estado inicial igual al setpoint
    obs, _ = env.reset(
        options={"theta_ref": theta_ref, "initial_state": [theta_ref, 0.0]}
    )
    assert abs(obs[3]) < 1e-4, f"sin(e) debería ser ~0, obtenido {obs[3]}"
    assert abs(obs[4] - 1.0) < 1e-4, f"cos(e) debería ser ~1, obtenido {obs[4]}"


# ─────────────────────────────────────────────────────────────────────────────
# 3. Función de recompensa
# ─────────────────────────────────────────────────────────────────────────────

def test_reward_is_higher_near_setpoint(env):
    """La recompensa debe ser mayor cuando el error es pequeño."""
    # Error cero
    env.reset(options={"theta_ref": 0.0, "initial_state": [0.0, 0.0]})
    _, r_near, *_ = env.step(np.array([0.0], dtype=np.float32))

    # Error grande (~90°)
    env.reset(options={"theta_ref": 0.0, "initial_state": [np.pi / 2, 0.0]})
    _, r_far, *_ = env.step(np.array([0.0], dtype=np.float32))

    assert r_near > r_far, (
        f"Recompensa cerca del setpoint ({r_near:.3f}) debería ser mayor "
        f"que lejos ({r_far:.3f})"
    )


# ─────────────────────────────────────────────────────────────────────────────
# 4. Aceptar perturbaciones de viento (NFR-6d)
# ─────────────────────────────────────────────────────────────────────────────

def test_env_accepts_wind_perturbation(env_wind):
    """El entorno con viento activo produce observaciones válidas."""
    obs, _ = env_wind.reset(options={"wind_pattern": "gust"})
    lo = env_wind.observation_space.low
    hi = env_wind.observation_space.high
    neutral_action = np.array([0.0], dtype=np.float32)

    for _ in range(20):
        obs, reward, terminated, truncated, _info = env_wind.step(neutral_action)

        assert obs.shape == (5,)
        assert np.all(np.isfinite(obs)), f"Observación no finita: {obs}"
        # θ̇ puede exceder ±20 levemente bajo viento fuerte; tolerancia 0.5.
        obs_clipped = np.clip(obs, lo, hi)
        assert np.allclose(obs, obs_clipped, atol=0.5), (
            f"Observación con viento muy fuera de rango: {obs}"
        )
        assert np.isfinite(reward), f"Recompensa no finita: {reward}"

        if terminated or truncated:
            obs, _ = env_wind.reset(options={"wind_pattern": "gust"})


def test_wind_patterns_all_work(env_wind):
    """Todos los patrones de WindProcess producen episodios válidos."""
    patterns = ["calm", "gust", "sustained", "turbulent"]
    for pattern in patterns:
        obs, _ = env_wind.reset(options={"wind_pattern": pattern})
        assert obs.shape == (5,), f"Patrón {pattern}: forma incorrecta"

        for _ in range(10):
            action = env_wind.action_space.sample()
            obs, _reward, terminated, truncated, _ = env_wind.step(action)
            if terminated or truncated:
                obs, _ = env_wind.reset(options={"wind_pattern": pattern})
                break


# ─────────────────────────────────────────────────────────────────────────────
# 5. Domain Randomization
# ─────────────────────────────────────────────────────────────────────────────

def test_domain_randomization_produces_different_states(env):
    """Resets aleatorios deben producir estados iniciales distintos."""
    states = []
    for _ in range(10):
        obs, _ = env.reset(options={"randomize": True})
        states.append(obs.copy())

    states = np.array(states)
    # Al menos alguna variación en θ o θ̇
    assert states.std(axis=0).max() > 1e-3, (
        "Domain Randomization no produce variación en los estados iniciales."
    )


# ─────────────────────────────────────────────────────────────────────────────
# 6. Terminación por límite angular
# ─────────────────────────────────────────────────────────────────────────────

def test_termination_at_angle_limit(env):
    """El episodio termina al superar reset_angle_deg."""
    limit = env.reset_angle_deg
    # Forzar estado justo en el límite
    angle_limit_rad = np.deg2rad(limit) + 0.01
    env.reset(options={"initial_state": [angle_limit_rad, 0.0]})
    _, _, terminated, _, _ = env.step(np.array([0.0], dtype=np.float32))
    assert terminated, (
        f"El episodio debería haber terminado al superar {limit}°"
    )


# ─────────────────────────────────────────────────────────────────────────────
# 7. Guardar y cargar política SB3 (NFR-6e)
# ─────────────────────────────────────────────────────────────────────────────

def test_policy_save_and_load(env):
    """Un modelo SB3 mínimo se guarda y carga correctamente."""
    from stable_baselines3 import PPO

    model = PPO("MlpPolicy", env, n_steps=64, batch_size=32, verbose=0)

    with tempfile.TemporaryDirectory() as tmpdir:
        save_path = os.path.join(tmpdir, "test_policy")
        model.save(save_path)

        assert os.path.exists(save_path + ".zip"), (
            "El archivo .zip del modelo no fue creado."
        )

        loaded = PPO.load(save_path)
        obs, _ = env.reset()
        action, _ = loaded.predict(obs, deterministic=True)

        assert action.shape == env.action_space.shape, (
            f"Forma de acción incorrecta: {action.shape}"
        )
        assert env.action_space.contains(action.astype(np.float32)), (
            f"Acción fuera del espacio de acciones: {action}"
        )
