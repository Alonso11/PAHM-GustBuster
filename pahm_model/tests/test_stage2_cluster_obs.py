# Copyright (C) 2024-2026 Equipo py2-glmpv
# EL5857 Aprendizaje Automático, ITCR — I Semestre 2026
# Etapa 3: Pruebas del one-hot del cluster GMM en la observación del agente.
"""Pruebas unitarias para ``include_cluster_obs`` de PAHMRLEnv (FR-11/L3.3).

Cubre la parte de FR-11 que NO aborda ``test_stage2_consumer.py``: que la
representación no supervisada de la Etapa 2 (cluster del GMM, no sólo la
señal τ_w) sea observable por el agente. Lo verifica con:

  - La observación crece a 5 + K cuando ``include_cluster_obs=True`` y
    ``wind_source="gmm_sampler"``, no con el default (False).
  - El componente one-hot del cluster es binario y suma 1.
  - El cluster label del info de step coincide con el one-hot de la obs.
  - Entre resets el cluster puede variar (no degenera a uno siempre).
  - El flag ``include_cluster_obs=False`` en modo gmm_sampler preserva la
    obs 5-dim retrocompatible con checkpoints .zip existentes.
  - ``include_cluster_obs=True`` en modo ``process`` no rompe nada (no hay
    GMM que consumir, el one-hot simplemente no se añade).

Para ejecutar (desde la raíz del proyecto):
    pytest pahm_model/tests/test_stage2_cluster_obs.py -v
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

# Skip todo el módulo si faltan los artefactos de Etapa 2 o el checkpoint de
# la ODE base — evita fallos duros en máquinas sin esos productos.
pytestmark = pytest.mark.skipif(
    not (
        os.path.exists(MODEL_PATH)
        and os.path.exists(CONFIG_PATH)
        and os.path.exists(GMM_PATH)
        and os.path.exists(SCALER_PATH)
    ),
    reason=(
        "Requiere checkpoint ODE, config.json y artefactos de Etapa 2 "
        "(gmm_k4.pkl, scaler.npz)."
    ),
)


# ── Fixtures ──────────────────────────────────────────────────────────────────

@pytest.fixture()
def env_gmm_cluster():
    """Entorno RL con viento GMM + one-hot del cluster en la observación."""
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
        max_episode_len=200,
        include_cluster_obs=True,
    )
    yield e
    e.close()


@pytest.fixture()
def env_gmm_no_cluster():
    """Entorno RL con viento GMM pero obs 5-dim (retrocompat)."""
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
        max_episode_len=200,
        include_cluster_obs=False,
    )
    yield e
    e.close()


# ─────────────────────────────────────────────────────────────────────────────
# 1. Dimensionalidad de la observación extendida
# ─────────────────────────────────────────────────────────────────────────────

def test_default_obs_is_5_dim_without_cluster_obs(env_gmm_no_cluster):
    """Por defecto (include_cluster_obs=False), la obs sigue siendo 5-dim."""
    obs, _ = env_gmm_no_cluster.reset(options={"randomize": True})
    assert obs.shape == (5,), f"Esperado (5,), obtenido {obs.shape}"


def test_obs_is_5_plus_k_with_cluster_obs(env_gmm_cluster):
    """Con include_cluster_obs=True, la obs crece a 5 + K del GMM cargado."""
    assert env_gmm_cluster._n_clusters > 0, "GMM cargó K=0"
    expected = 5 + env_gmm_cluster._n_clusters
    obs, _ = env_gmm_cluster.reset(options={"randomize": True})
    assert obs.shape == (expected,), (
        f"Esperado ({expected},), obtenido {obs.shape}"
    )
    assert obs.dtype == np.float32


def test_observation_space_matches_dims(env_gmm_cluster):
    """El ``observation_space`` declarado coincide con la obs real."""
    obs, _ = env_gmm_cluster.reset()
    assert obs.shape == env_gmm_cluster.observation_space.shape


# ─────────────────────────────────────────────────────────────────────────────
# 2. Validez del one-hot del cluster
# ─────────────────────────────────────────────────────────────────────────────

def test_cluster_onehot_is_binary_and_sums_one(env_gmm_cluster):
    """La parte K-dim del one-hot es binaria y suma 1."""
    obs, _ = env_gmm_cluster.reset(options={"randomize": True})
    onehot = obs[5:]
    assert onehot.shape == (env_gmm_cluster._n_clusters,)
    assert np.isin(onehot, [0.0, 1.0]).all(), (
        f"one-hot no es binario: {onehot}"
    )
    assert abs(float(onehot.sum()) - 1.0) < 1e-5, (
        f"one-hot no suma 1: {onehot.sum()}"
    )


def test_cluster_label_in_info_matches_obs_onehot(env_gmm_cluster):
    """El cluster expuesto en info['wind_cluster'] coincide con la obs."""
    obs, _ = env_gmm_cluster.reset(options={"randomize": True})
    expected_label = int(np.argmax(obs[5:]))
    for _ in range(15):
        action = env_gmm_cluster.action_space.sample()
        obs, _r, terminated, truncated, info = env_gmm_cluster.step(action)
        assert "wind_cluster" in info, "info debe incluir wind_cluster"
        assert info["wind_cluster"] == expected_label, (
            f"cluster inconsistente entre obs y info: "
            f"{int(np.argmax(obs[5:]))} vs {info['wind_cluster']}"
        )
        if terminated or truncated:
            obs, _ = env_gmm_cluster.reset(options={"randomize": True})
            expected_label = int(np.argmax(obs[5:]))


# ─────────────────────────────────────────────────────────────────────────────
# 3. Variabilidad entre resets (no degenera a un solo régimen)
# ─────────────────────────────────────────────────────────────────────────────

def test_cluster_varies_across_resets(env_gmm_cluster):
    """Distintos resets pueden muestrear distintos clusters GMM."""
    if env_gmm_cluster._n_clusters < 2:
        pytest.skip("GMM con K=1 no puede diversificar cluster.")
    labels = set()
    for _ in range(20):
        obs, _ = env_gmm_cluster.reset()
        labels.add(int(np.argmax(obs[5:])))
    assert len(labels) >= 2, (
        f"El sampler no diversifica el cluster entre resets: {labels}"
    )


# ─────────────────────────────────────────────────────────────────────────────
# 4. Episodio estable con viento data-driven + obs aumentada
# ─────────────────────────────────────────────────────────────────────────────

def test_episode_is_finite_and_in_range(env_gmm_cluster):
    """Un episodio con viento GMM + cluster-obs produce obs finitas y en rango."""
    env_gmm_cluster.reset(options={"randomize": True})
    lo = env_gmm_cluster.observation_space.low
    hi = env_gmm_cluster.observation_space.high
    for _ in range(40):
        action = env_gmm_cluster.action_space.sample()
        obs, reward, terminated, truncated, _info = env_gmm_cluster.step(action)
        assert np.all(np.isfinite(obs)), f"obs no finita: {obs}"
        assert np.isfinite(reward), f"reward no finito: {reward}"
        # θ̇ puede exceder ±20 levemente bajo viento data-driven; tol 1.0.
        assert np.all(obs >= lo - 1.0) and np.all(obs <= hi + 1.0), (
            f"obs fuera de rango: {obs}"
        )
        if terminated or truncated:
            env_gmm_cluster.reset(options={"randomize": True})


# ─────────────────────────────────────────────────────────────────────────────
# 5. Modo ``process`` con include_cluster_obs=True: no debe explotar
# ─────────────────────────────────────────────────────────────────────────────

def test_process_mode_with_cluster_obs_flag_ignored():
    """En modo ``process`` el flag ``include_cluster_obs`` no añade one-hot:
    no hay GMM que consumir, así que la obs sigue 5-dim (degradación graceful).
    """
    from pahm_rl_env import PAHMRLEnv

    e = PAHMRLEnv(
        model_path=MODEL_PATH,
        render_mode=None,
        config_path=CONFIG_PATH,
        use_wind=True,
        wind_seed=42,
        wind_source="process",
        include_cluster_obs=True,   # ignorado: no hay GMM
    )
    try:
        assert e._n_clusters == 0, "En modo process no debería haber GMM"
        assert e.observation_space.shape == (5,)
        obs, _ = e.reset(options={"wind_pattern": "gust"})
        assert obs.shape == (5,), f"Esperado (5,), obtenido {obs.shape}"
    finally:
        e.close()
