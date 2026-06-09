# Version: 1.0.0
# Co-authored-by: [team]

"""Tests for generate_synthetic_wind.py (Stage 1, FR-7, NFR-4).

Validates structure, reproducibility, and physical plausibility of the
synthetic dataset.  No GPU, no W&B, no real data required.
All output goes to pytest's tmp_path (cleaned up automatically).
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np
import pytest

# ---------------------------------------------------------------------------
# Path setup
# ---------------------------------------------------------------------------
_PAHM = Path(__file__).resolve().parent.parent          # pahm_model/
_REPO = _PAHM.parent                                    # repo root
sys.path.insert(0, str(_PAHM))
sys.path.insert(0, str(_REPO / "gym_wrapper"))

from generate_synthetic_wind import generate, _PATTERNS  # noqa: E402

# ---------------------------------------------------------------------------
# Shared fixture: generate once into tmp_path
# ---------------------------------------------------------------------------
_N_PER_PATTERN = 3   # keep tests fast


@pytest.fixture(scope="module")
def synthetic_dataset(tmp_path_factory):
    """Generate a small synthetic dataset and return (metadata, data_dir, results_dir)."""
    data_dir    = tmp_path_factory.mktemp("data")
    results_dir = tmp_path_factory.mktemp("results")

    meta = generate(
        n_per_pattern   = _N_PER_PATTERN,
        seed            = 42,
        dt              = 0.02,
        duration        = 4.0,       # 4 s — fast enough for tests
        data_out_dir    = str(data_dir),
        results_out_dir = str(results_dir),
    )
    return meta, data_dir, results_dir


# ===========================================================================
# 1. Output structure
# ===========================================================================

class TestOutputStructure:
    """All expected files must be created."""

    def test_csv_count(self, synthetic_dataset):
        meta, data_dir, _ = synthetic_dataset
        csvs = list(data_dir.glob("*.csv"))
        expected = len(_PATTERNS) * _N_PER_PATTERN
        assert len(csvs) == expected, (
            f"Expected {expected} CSV files, found {len(csvs)}"
        )

    def test_figure_count(self, synthetic_dataset):
        meta, _, results_dir = synthetic_dataset
        pngs = list(results_dir.glob("*.png"))
        expected = len(_PATTERNS) * _N_PER_PATTERN
        assert len(pngs) == expected

    def test_metadata_json_exists(self, synthetic_dataset):
        _, data_dir, _ = synthetic_dataset
        assert (data_dir / "metadata.json").exists()

    def test_summary_md_exists(self, synthetic_dataset):
        _, _, results_dir = synthetic_dataset
        assert (results_dir / "summary.md").exists()

    def test_one_csv_per_pattern_per_index(self, synthetic_dataset):
        _, data_dir, _ = synthetic_dataset
        for pattern in _PATTERNS:
            for idx in range(1, _N_PER_PATTERN + 1):
                expected = data_dir / f"{pattern}_{idx:02d}.csv"
                assert expected.exists(), f"Missing: {expected.name}"

    def test_one_figure_per_pattern_per_index(self, synthetic_dataset):
        _, _, results_dir = synthetic_dataset
        for pattern in _PATTERNS:
            for idx in range(1, _N_PER_PATTERN + 1):
                expected = results_dir / f"{pattern}_{idx:02d}.png"
                assert expected.exists(), f"Missing: {expected.name}"


# ===========================================================================
# 2. CSV format and columns
# ===========================================================================

class TestCSVFormat:
    """Each CSV must have columns [time, pwm, angle_deg, tau_w]."""

    @pytest.fixture()
    def first_csv(self, synthetic_dataset):
        _, data_dir, _ = synthetic_dataset
        return data_dir / "calm_01.csv"

    def test_csv_has_required_columns(self, first_csv):
        import csv
        with open(first_csv) as fh:
            header = next(csv.reader(fh))
        assert header == ["time", "pwm", "angle_deg", "tau_w"], (
            f"Unexpected columns: {header}"
        )

    def test_csv_no_nan(self, first_csv):
        data = np.genfromtxt(first_csv, delimiter=",", skip_header=1)
        assert not np.isnan(data).any(), "CSV contains NaN values"

    def test_pwm_in_range(self, first_csv):
        data = np.genfromtxt(first_csv, delimiter=",", skip_header=1)
        pwm = data[:, 1]
        assert pwm.min() >= -1e-6 and pwm.max() <= 1.0 + 1e-6, (
            f"PWM out of [0,1]: min={pwm.min():.4f} max={pwm.max():.4f}"
        )

    def test_time_is_monotone_increasing(self, first_csv):
        data = np.genfromtxt(first_csv, delimiter=",", skip_header=1)
        t = data[:, 0]
        assert np.all(np.diff(t) > 0), "Time column is not strictly increasing"

    def test_tau_w_column_is_finite(self, first_csv):
        data = np.genfromtxt(first_csv, delimiter=",", skip_header=1)
        tau_w = data[:, 3]
        assert np.all(np.isfinite(tau_w)), "tau_w column contains inf/nan"

    @pytest.mark.parametrize("pattern", _PATTERNS)
    def test_all_patterns_have_tau_w_column(self, synthetic_dataset, pattern):
        _, data_dir, _ = synthetic_dataset
        import csv
        for idx in range(1, _N_PER_PATTERN + 1):
            path = data_dir / f"{pattern}_{idx:02d}.csv"
            with open(path) as fh:
                header = next(csv.reader(fh))
            assert "tau_w" in header, f"{path.name} missing tau_w column"


# ===========================================================================
# 3. Metadata
# ===========================================================================

class TestMetadata:
    """metadata.json must record seed, pattern info, and physics params."""

    @pytest.fixture()
    def meta(self, synthetic_dataset):
        return synthetic_dataset[0]

    def test_seed_recorded(self, meta):
        assert "seed" in meta
        assert meta["seed"] == 42

    def test_n_per_pattern_recorded(self, meta):
        assert meta["n_per_pattern"] == _N_PER_PATTERN

    def test_physics_params_recorded(self, meta):
        assert "physics_params" in meta
        for key in ("alpha (gain)", "beta (friction)", "gamma (gravity)"):
            assert key in meta["physics_params"]

    def test_pattern_seeds_recorded(self, meta):
        assert "pattern_seeds" in meta
        for p in _PATTERNS:
            assert p in meta["pattern_seeds"]

    def test_files_list_complete(self, meta):
        assert len(meta["files"]) == len(_PATTERNS) * _N_PER_PATTERN

    def test_each_file_entry_has_required_keys(self, meta):
        required = {"csv", "figure", "pattern", "index",
                    "wind_seed", "tau_w_max", "tau_w_mean", "theta_delta"}
        for entry in meta["files"]:
            missing = required - set(entry.keys())
            assert not missing, f"Entry missing keys: {missing}"

    def test_all_patterns_present_in_files(self, meta):
        recorded = {e["pattern"] for e in meta["files"]}
        assert recorded == set(_PATTERNS)


# ===========================================================================
# 4. Reproducibility (NFR-4)
# ===========================================================================

class TestReproducibility:
    """Same seed must produce identical tau_w arrays."""

    def test_same_seed_same_tau_w(self, tmp_path):
        run_a = tmp_path / "run_a"
        run_b = tmp_path / "run_b"

        generate(n_per_pattern=2, seed=99, duration=2.0,
                 data_out_dir=str(run_a / "data"),
                 results_out_dir=str(run_a / "results"))
        generate(n_per_pattern=2, seed=99, duration=2.0,
                 data_out_dir=str(run_b / "data"),
                 results_out_dir=str(run_b / "results"))

        for pattern in _PATTERNS:
            for idx in range(1, 3):
                name = f"{pattern}_{idx:02d}.csv"
                a = np.genfromtxt(run_a / "data" / name,
                                  delimiter=",", skip_header=1)
                b = np.genfromtxt(run_b / "data" / name,
                                  delimiter=",", skip_header=1)
                np.testing.assert_array_equal(
                    a, b,
                    err_msg=f"Non-deterministic output for {name}"
                )

    def test_different_seeds_different_tau_w(self, tmp_path):
        run_a = tmp_path / "seed_99"
        run_b = tmp_path / "seed_77"

        generate(n_per_pattern=1, seed=99, duration=2.0,
                 data_out_dir=str(run_a / "data"),
                 results_out_dir=str(run_a / "results"))
        generate(n_per_pattern=1, seed=77, duration=2.0,
                 data_out_dir=str(run_b / "data"),
                 results_out_dir=str(run_b / "results"))

        # At least the gust pattern should differ (random trigger time)
        a = np.genfromtxt(run_a / "data" / "gust_01.csv",
                          delimiter=",", skip_header=1)
        b = np.genfromtxt(run_b / "data" / "gust_01.csv",
                          delimiter=",", skip_header=1)
        assert not np.array_equal(a, b), \
            "Different seeds produced identical gust trajectories"


# ===========================================================================
# 5. Physical plausibility
# ===========================================================================

class TestPhysicalPlausibility:
    """Wind patterns must produce physically sensible tau_w signals."""

    def _load_tau_w(self, data_dir: Path, pattern: str, idx: int) -> np.ndarray:
        path = data_dir / f"{pattern}_{idx:02d}.csv"
        data = np.genfromtxt(path, delimiter=",", skip_header=1)
        return data[:, 3]

    def test_calm_tau_w_is_small(self, synthetic_dataset):
        """Calm pattern: max|τ_w| < max_wind_torque (20 N·m) and small."""
        _, data_dir, _ = synthetic_dataset
        for idx in range(1, _N_PER_PATTERN + 1):
            tau_w = self._load_tau_w(data_dir, "calm", idx)
            assert tau_w.max() < 5.0, (
                f"calm_{idx:02d}: max τ_w={tau_w.max():.2f} too large for calm"
            )

    def test_gust_tau_w_has_nonzero_peak(self, synthetic_dataset):
        """Gust pattern: must have a significant peak (> 1 N·m)."""
        _, data_dir, _ = synthetic_dataset
        for idx in range(1, _N_PER_PATTERN + 1):
            tau_w = self._load_tau_w(data_dir, "gust", idx)
            assert tau_w.max() > 1.0, (
                f"gust_{idx:02d}: peak too small ({tau_w.max():.2f})"
            )

    def test_sustained_tau_w_has_nonzero_plateau(self, synthetic_dataset):
        """Sustained pattern: second half must have nonzero mean τ_w."""
        _, data_dir, _ = synthetic_dataset
        for idx in range(1, _N_PER_PATTERN + 1):
            tau_w = self._load_tau_w(data_dir, "sustained", idx)
            second_half = tau_w[len(tau_w) // 2:]
            assert np.abs(second_half).mean() > 0.1, (
                f"sustained_{idx:02d}: plateau near zero"
            )

    def test_tau_w_within_physical_bounds(self, synthetic_dataset):
        """All τ_w must be within ±max_wind_torque (20 N·m) after coupling."""
        _, data_dir, _ = synthetic_dataset
        max_bound = 20.0  # max_wind_torque from config
        for pattern in _PATTERNS:
            for idx in range(1, _N_PER_PATTERN + 1):
                tau_w = self._load_tau_w(data_dir, pattern, idx)
                assert np.abs(tau_w).max() <= max_bound + 1e-3, (
                    f"{pattern}_{idx:02d}: |τ_w|={np.abs(tau_w).max():.2f} "
                    f"exceeds max_wind_torque={max_bound}"
                )

    def test_patterns_produce_distinct_tau_w_shapes(self, synthetic_dataset):
        """Different patterns must produce statistically distinct τ_w signals."""
        _, data_dir, _ = synthetic_dataset
        means = {}
        for pattern in _PATTERNS:
            tau_w = self._load_tau_w(data_dir, pattern, 1)
            means[pattern] = float(np.abs(tau_w).mean())

        # calm should have lowest mean
        assert means["calm"] < means["gust"], \
            "calm should have lower mean|τ_w| than gust"
        assert means["calm"] < means["sustained"], \
            "calm should have lower mean|τ_w| than sustained"
