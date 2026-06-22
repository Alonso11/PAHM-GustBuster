"""Shared pytest configuration and fixtures for the PAHM project.

Centralizes the ``sys.path`` manipulation that every test file
duplicated (``sys.path.insert(0, <pahm_model dir>)``) so tests can import
modules directly (``from evaluate_stage1 import ...``, ``from pahm_fast
import PAHMFastModel``, etc.).  pytest imports this file automatically
before collecting any test, so the path insertion runs exactly once per
session.
"""

import os
import sys

import pytest

# Add pahm_model/ to sys.path so tests can do `from pahm_fast import ...`.
_HERE = os.path.dirname(os.path.abspath(__file__))
_PAHM_MODEL_DIR = os.path.join(_HERE, "pahm_model")
if _PAHM_MODEL_DIR not in sys.path:
    sys.path.insert(0, _PAHM_MODEL_DIR)


# ---------------------------------------------------------------------------
# Shared fixtures
# ---------------------------------------------------------------------------


@pytest.fixture(scope="session")
def repo_root() -> str:
    """Absolute path to the repository root (where this conftest lives)."""
    return _HERE


@pytest.fixture(scope="session")
def pahm_model_dir() -> str:
    """Absolute path to the ``pahm_model/`` package directory."""
    return _PAHM_MODEL_DIR


@pytest.fixture
def tiny_angle_csv(tmp_path):
    """Write a minimal PAHM-like CSV (4 cols, 3 data rows) at tmp_path/data.csv.

    Columns follow the dataset convention: index, Latency, PWM Value, Angle.
    Returns the path so tests can pass it to ``PAHMDataset`` or helpers.
    """
    path = tmp_path / "data.csv"
    path.write_text(
        "Unnamed: 0,Latency,PWM Value,Angle\n"
        "0,0.00,0.00,0.0\n"
        "1,0.02,0.10,0.4\n"
        "2,0.04,0.12,0.8\n",
        encoding="utf-8",
    )
    return path
