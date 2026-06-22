# Copyright (C) 2024-2026 Equipo py2-glmpv
# EL5857 Aprendizaje Automático, ITCR — I Semestre 2026
# Etapa 3: Pruebas unitarias del consumidor de la Etapa 2 — NFR-6, FR-11
"""Pruebas unitarias para la integración WindPerturbationSampler -> PAHMRLEnv.

Cubre el requisito FR-11 (la representación de la Etapa 2 alimenta al menos
un consumidor del resto del sistema) en su materialización concreta dentro
de PAHMRLEnv (wind_source="gmm_sampler"):

  - PAHMRLEnv acepta wind_source="gmm_sampler" y produce observaciones
    válidas (extiende NFR-6d a la nueva fuente de viento).
  - wind_source="process" (default) sigue siendo válido sin cambios
    (retrocompatibilidad).
  - wind_source inválido falla rápido con un error claro.
  - El viento muestreado del GMM cae dentro de [0, 1] (contrato de
    WindProcess.step) tras to_wind_magnitude.
  - Dos episodios con semillas distintas producen secuencias de viento
    distintas (no determinismo espurio).
  - La misma semilla reproduce la misma secuencia (NFR-4).

Para ejecutar (desde la raíz del proyecto):
    pytest pahm_model/tests/test_stage2_consumer.py -v
"""

import os
import sys

import numpy as np
import pytest

# ── Rutas ─────────────────────────────────────────────────────────────────────
REPO_ROOT = os.path.join(os.path.dirname(__file__), "..", "..")
GYM_DIR = os.path.join(REPO_ROOT, "gym_wrapper")
sys.path.insert(0, GYM_DIR)
sys.path.insert(0, REPO_ROOT)

MODEL_PATH = os.path.join(os.path.dirname(__file__), "..", "pahm_fast_v2_best.pth")
CONFIG_PATH = os.path.join(GYM_DIR, "config.json")
GMM_PATH = os.path.join(REPO_ROOT, "results", "stage2", "gmm", "gmm_k4.pkl")
SCALER_PATH = os.path.join(REPO_ROOT, "results", "stage2", "gmm", "scaler.npz")

_STAGE2_ARTIFACTS_PRESENT = os.path.exists(GMM_PATH) and os.path.exists(SCALER_PATH)

pytestmark = pytest.mark.skipif(
    not _STAGE2_ARTIFACTS_PRESENT,
    reason="Artefactos de la Etapa 2 no encontrados en results/stage2/gmm/. "
           "Ejecute el pipeline de Etapa 2 (E2-04) antes de correr estas pruebas.",
)


# ── Fixtures ──────────────────────────────────────────────────────────────────

@pytest.fixture(scope="module")
def env_gmm():
    """Entorno RL con viento muestreado del GMM de la Etapa 2."""
    from pahm_rl_env import PAHMRLEnv

    e = PAHMRLEnv(
        model_path=MODEL_PATH,
        render_mode=None,
        config_path=CONFIG_PATH,
        use_wind=True,
        wind_seed=42,
        wind_source="gmm_sampler",
        gmm_path=GMM_PATH,
        scaler_path=SCALER_PATH,
        max_episode_len=300,
    )
    yield e
    e.close()


# ─────────────────────────────────────────────────────────────────────────────
# 1. Construcción y validación de wind_source
# ─────────────────────────────────────────────────────────────────────────────

def test_wind_source_invalid_raises():
    """Un wind_source desconocido debe fallar rápido con ValueError."""
    from pahm_rl_env import PAHMRLEnv

    with pytest.raises(ValueError):
        PAHMRLEnv(
            model_path=MODEL_PATH,
            config_path=CONFIG_PATH,
            wind_source="not_a_real_source",
        )


def test_wind_source_default_is_process():
    """Por retrocompatibilidad, wind_source debe ser 'process' por defecto."""
    from pahm_rl_env import PAHMRLEnv

    e = PAHMRLEnv(model_path=MODEL_PATH, config_path=CONFIG_PATH, use_wind=False)
    assert e.wind_source == "process"
    e.close()


# ─────────────────────────────────────────────────────────────────────────────
# 2. Observaciones válidas con wind_source="gmm_sampler" (extiende NFR-6d)
# ─────────────────────────────────────────────────────────────────────────────

def test_env_gmm_accepts_perturbation(env_gmm):
    """El entorno con wind_source='gmm_sampler' produce observaciones válidas."""
    obs, _ = env_gmm.reset(options={"randomize": True})
    lo = env_gmm.observation_space.low
    hi = env_gmm.observation_space.high

    for _ in range(30):
        action = env_gmm.action_space.sample()
        obs, reward, terminated, truncated, _info = env_gmm.step(action)

        assert obs.shape == (5,)
        assert np.all(np.isfinite(obs)), f"Observación no finita: {obs}"
        obs_clipped = np.clip(obs, lo, hi)
        assert np.allclose(obs, obs_clipped, atol=0.5), (
            f"Observación con viento GMM muy fuera de rango: {obs}"
        )
        assert np.isfinite(reward), f"Recompensa no finita: {reward}"

        if terminated or truncated:
            obs, _ = env_gmm.reset(options={"randomize": True})


def test_env_gmm_wind_active_after_reset(env_gmm):
    """Con use_wind=True y wind_source='gmm_sampler', el viento queda activo."""
    env_gmm.reset(options={"randomize": True})
    assert env_gmm._wind_active is True
    assert env_gmm._wind_mag_seq is not None
    assert len(env_gmm._wind_mag_seq) == env_gmm._max_episode_len


# ─────────────────────────────────────────────────────────────────────────────
# 3. Contrato de magnitud: mag in [0, 1] (igual que WindProcess.step)
# ─────────────────────────────────────────────────────────────────────────────

def test_gmm_wind_magnitude_in_unit_range(env_gmm):
    """La magnitud de viento derivada del GMM cae en [0, 1] (contrato Stage 3)."""
    env_gmm.reset(options={"randomize": True})
    assert np.all(env_gmm._wind_mag_seq >= 0.0)
    assert np.all(env_gmm._wind_mag_seq <= 1.0)


# ─────────────────────────────────────────────────────────────────────────────
# 4. Reproducibilidad (NFR-4) y variabilidad entre semillas
# ─────────────────────────────────────────────────────────────────────────────

def test_gmm_sampler_same_seed_reproducible():
    """Misma semilla => misma secuencia de viento muestreada del GMM."""
    from pahm_rl_env import PAHMRLEnv

    seqs = []
    for _ in range(2):
        e = PAHMRLEnv(
            model_path=MODEL_PATH,
            config_path=CONFIG_PATH,
            use_wind=True,
            wind_seed=7,
            wind_source="gmm_sampler",
            gmm_path=GMM_PATH,
            scaler_path=SCALER_PATH,
            max_episode_len=200,
        )
        e.reset(options={"randomize": False})
        seqs.append(e._wind_mag_seq.copy())
        e.close()

    np.testing.assert_allclose(seqs[0], seqs[1])


def test_gmm_sampler_different_seeds_differ():
    """Semillas distintas deben producir secuencias de viento distintas."""
    from pahm_rl_env import PAHMRLEnv

    e1 = PAHMRLEnv(
        model_path=MODEL_PATH, config_path=CONFIG_PATH, use_wind=True,
        wind_seed=1, wind_source="gmm_sampler",
        gmm_path=GMM_PATH, scaler_path=SCALER_PATH, max_episode_len=200,
    )
    e2 = PAHMRLEnv(
        model_path=MODEL_PATH, config_path=CONFIG_PATH, use_wind=True,
        wind_seed=2, wind_source="gmm_sampler",
        gmm_path=GMM_PATH, scaler_path=SCALER_PATH, max_episode_len=200,
    )
    e1.reset(options={"randomize": False})
    e2.reset(options={"randomize": False})

    assert not np.allclose(e1._wind_mag_seq, e2._wind_mag_seq), (
        "Semillas distintas produjeron la misma secuencia de viento."
    )
    e1.close()
    e2.close()


# ─────────────────────────────────────────────────────────────────────────────
# 5. Re-muestreo al agotar la secuencia pre-muestreada
# ─────────────────────────────────────────────────────────────────────────────

def test_gmm_sampler_resamples_when_exhausted():
    """Si el episodio supera max_episode_len, se re-muestrea sin error."""
    from pahm_rl_env import PAHMRLEnv

    e = PAHMRLEnv(
        model_path=MODEL_PATH, config_path=CONFIG_PATH, use_wind=True,
        wind_seed=3, wind_source="gmm_sampler",
        gmm_path=GMM_PATH, scaler_path=SCALER_PATH,
        max_episode_len=10,          # deliberadamente corto
        reset_angle_deg=720.0,       # evita terminar el episodio por ángulo
    )
    obs, _ = e.reset(options={"randomize": False, "initial_state": [0.0, 0.0]})
    for _ in range(25):              # > max_episode_len: fuerza re-muestreo
        obs, _r, terminated, truncated, _info = e.step(np.array([0.0], dtype=np.float32))
        assert np.all(np.isfinite(obs))
        if terminated or truncated:
            break
    e.close()
