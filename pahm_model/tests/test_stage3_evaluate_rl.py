"""Fast tests for the Stage 3 quantitative evaluation CLI helpers."""

from __future__ import annotations

import sys
from argparse import Namespace
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
GYM_WRAPPER = REPO_ROOT / "gym_wrapper"
sys.path.insert(0, str(GYM_WRAPPER))

import evaluate_rl  # noqa: E402


def _args(**overrides) -> Namespace:
    data = {
        "algo": "ppo",
        "wind_source": "process",
        "episodes_per_case": 3,
        "max_steps": 500,
        "theta_refs_deg": "-30,0,30",
        "settling_tolerance_deg": 5.0,
        "settling_hold_steps": 50,
        "ode_model": "pahm_model/pahm_ode_v4_best.pth",
        "config": "gym_wrapper/config.json",
        "naive_model": (
            "results/stage3/pahm_naive_ppo_1781912608/final_model_naive.zip"
        ),
        "robust_model": (
            "results/stage3/pahm_robust_process_ppo_1781915165/"
            "final_model_robust.zip"
        ),
        "gmm_path": "results/stage2/gmm/gmm_k4.pkl",
        "scaler_path": "results/stage2/gmm/scaler.npz",
        "max_episode_len": 4000,
        "out_dir": "results/stage3/evaluation",
    }
    data.update(overrides)
    return Namespace(**data)


def test_parse_theta_refs_accepts_negative_comma_values():
    assert evaluate_rl.parse_theta_refs("-30,0,30") == [-30.0, 0.0, 30.0]


def test_parse_theta_refs_rejects_empty_values():
    with pytest.raises(ValueError, match="at least one"):
        evaluate_rl.parse_theta_refs("")


def test_positive_int_rejects_zero():
    with pytest.raises(Exception, match="positive integer"):
        evaluate_rl._positive_int("0")


def test_evaluation_patterns_depend_on_wind_source():
    assert evaluate_rl._evaluation_patterns("process") == (
        "calm",
        "gust",
        "sustained",
        "turbulent",
    )
    assert evaluate_rl._evaluation_patterns("gmm_sampler") == ("gmm_sampler",)


def test_relative_to_repo_strips_absolute_repo_prefix():
    absolute = (
        REPO_ROOT
        / "results"
        / "stage3"
        / "pahm_naive_ppo_1781912608"
        / "final_model_naive.zip"
    )
    assert evaluate_rl._relative_to_repo(absolute) == (
        "results/stage3/pahm_naive_ppo_1781912608/final_model_naive.zip"
    )


def test_normalize_model_path_resolves_repo_relative_zip_without_suffix():
    path = evaluate_rl._normalize_model_path(
        "results/stage3/pahm_naive_ppo_1781912608/final_model_naive.zip"
    )
    assert path == str(
        REPO_ROOT
        / "results"
        / "stage3"
        / "pahm_naive_ppo_1781912608"
        / "final_model_naive"
    )


def test_render_repro_command_uses_repo_relative_paths():
    args = _args(
        ode_model=str(REPO_ROOT / "pahm_model" / "pahm_ode_v4_best.pth"),
        out_dir=str(REPO_ROOT / "results" / "stage3" / "evaluation"),
    )

    command = evaluate_rl._render_repro_command(args)

    assert "/Users/" not in command
    assert str(REPO_ROOT) not in command
    assert "--wind-source process" in command
    assert "--ode-model pahm_model/pahm_ode_v4_best.pth" in command


def test_render_repro_command_includes_stage2_artifacts_for_gmm_sampler():
    command = evaluate_rl._render_repro_command(_args(wind_source="gmm_sampler"))

    assert "--wind-source gmm_sampler" in command
    assert "--gmm-path results/stage2/gmm/gmm_k4.pkl" in command
    assert "--scaler-path results/stage2/gmm/scaler.npz" in command
    assert "--max-episode-len 4000" in command
