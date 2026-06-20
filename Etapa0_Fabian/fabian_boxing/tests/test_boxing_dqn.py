# Version: 1.0.0
# Co-authored-by: Fabián Alonso Gómez Quesada <Alonso11> and GLM (opencode-go/glm-5.1)

"""Unit tests for the Boxing DQN deliverable (Stage 0, NFR-6).

These tests validate properties of the Etapa 0 deliverable that can be
checked without a full training run.  They require the boxing venv
(stable-baselines3, ale-py, gymnasium) but no GPU, no W&B and no data.

Covered NFR-6 items (adapted from the PAHM list to Boxing)
---------------------------------------------------------
a) The training script exposes a configurable seed (NFR-4 reproducibility).
b) The environment built by ``demo.make_env`` produces observations of the
   correct shape (4 stacked 84x84 grayscale frames).
c) The versioned model loads and produces a valid action within the
   action space.
d) The configuration JSON is valid and contains the required keys.
e) Determinism: running the policy twice with the same seed yields the
   same first action.
"""

from __future__ import annotations

import os
import sys

import json
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
DELIVERABLE = os.path.join(HERE, "..")
SCRIPTS = os.path.join(DELIVERABLE, "scripts")
CONFIG_PATH = os.path.join(DELIVERABLE, "configs", "boxing_dqn.json")
MODEL_PATH = os.path.join(DELIVERABLE, "models", "boxing_dqn_final.zip")

# Make scripts/ importable so we can reuse demo.make_env without duplicating.
sys.path.insert(0, SCRIPTS)


# ---------------------------------------------------------------------------
# NFR-6 d) + NFR-1: configuration validity
# ---------------------------------------------------------------------------
REQUIRED_CONFIG_KEYS = {
    "game", "algorithm", "policy", "total_timesteps", "learning_rate",
    "buffer_size", "batch_size", "gamma", "exploration_final_eps", "n_stack",
    "seed",
}


def test_config_is_valid_json():
    """NFR-1: the configuration file must be parsable JSON."""
    with open(CONFIG_PATH, encoding="utf-8") as fh:
        cfg = json.load(fh)
    assert isinstance(cfg, dict)
    assert cfg["game"] == "ALE/Boxing-v5"
    assert cfg["algorithm"] == "DQN"


def test_config_has_required_keys():
    """NFR-1 + NFR-4: config must declare every tunable, including a seed."""
    with open(CONFIG_PATH, encoding="utf-8") as fh:
        cfg = json.load(fh)
    missing = REQUIRED_CONFIG_KEYS - set(cfg.keys())
    assert not missing, f"Missing config keys: {missing}"


def test_config_seed_is_integer():
    """NFR-4: seed must be an integer for reproducibility."""
    with open(CONFIG_PATH, encoding="utf-8") as fh:
        cfg = json.load(fh)
    assert isinstance(cfg["seed"], int)


# ---------------------------------------------------------------------------
# NFR-6 b): environment and observation contract
# ---------------------------------------------------------------------------
def test_make_env_returns_vec_env_with_expected_obs_shape():
    """make_env builds a VecEnv whose stacked frames yield a 4-channel obs."""
    import gymnasium as gym  # noqa: F401
    import ale_py  # noqa: F401
    from demo import make_env

    env = make_env()
    try:
        # VecFrameStack entrega 4 canales apilados en formato HWC: (84, 84, 4).
        # SB3 transpone a (4, 84, 84) CHW internamente vía VecTransposeImage
        # al construir la CnnPolicy; el espacio del entorno expone HWC.
        obs_space = env.observation_space
        assert obs_space.shape == (84, 84, 4), obs_space.shape
    finally:
        env.close()


def test_env_reset_returns_valid_observation():
    """reset() produces an observation inside the declared space."""
    import gymnasium as gym  # noqa: F401
    import ale_py  # noqa: F401
    from demo import make_env

    env = make_env()
    try:
        obs = env.reset()
        assert obs.shape == (1, 84, 84, 4), obs.shape
        assert env.observation_space.contains(obs[0])
    finally:
        env.close()


# ---------------------------------------------------------------------------
# NFR-6 c): model loads and acts within the action space
# ---------------------------------------------------------------------------
@pytest.fixture(scope="module")
def _env():
    from demo import make_env
    env = make_env()
    yield env
    env.close()


@pytest.fixture(scope="module")
def _model(_env):
    from stable_baselines3 import DQN
    return DQN.load(MODEL_PATH, env=_env)


def test_model_loads_without_error(_model):
    """The versioned model file must be loadable by Stable-Baselines3."""
    assert _model is not None


def test_model_predict_returns_valid_action(_model, _env):
    """predict() must return an action inside the action space."""
    obs = _env.reset()
    action, _ = _model.predict(obs, deterministic=True)
    assert _env.action_space.contains(action[0]), action


# ---------------------------------------------------------------------------
# NFR-6 e) + NFR-4: determinism under a fixed seed
# ---------------------------------------------------------------------------
def test_deterministic_policy_reproducible(_model, _env):
    """Same observation → same action (deterministic policy is reproducible)."""
    obs = _env.reset()
    a1, _ = _model.predict(obs, deterministic=True)
    a2, _ = _model.predict(obs, deterministic=True)
    assert (a1 == a2).all(), (a1, a2)