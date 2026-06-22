"""Contract tests for Stage 2 feature extraction."""

from __future__ import annotations

import numpy as np
import pytest

from pahm_model.stage2.features import (
    ALL_FEATURES,
    apply_scaler,
    available_features,
    compute_feature_matrix,
    extract_windows,
    standardize,
)


def test_extract_windows_returns_expected_shape_and_starts():
    signal = np.arange(10, dtype=np.float32)

    windows, starts = extract_windows(signal, window_size=4, hop_size=3)

    assert windows.shape == (3, 4)
    assert windows.dtype == np.float32
    assert starts.tolist() == [0, 3, 6]
    np.testing.assert_array_equal(windows[1], np.array([3, 4, 5, 6], dtype=np.float32))


def test_extract_windows_returns_empty_when_signal_is_too_short():
    windows, starts = extract_windows(np.arange(3), window_size=5, hop_size=1)

    assert windows.shape == (0, 5)
    assert starts.shape == (0,)


@pytest.mark.parametrize(
    ("window_size", "hop_size"),
    [(1, 1), (4, 0)],
)
def test_extract_windows_rejects_invalid_parameters(window_size, hop_size):
    with pytest.raises(ValueError):
        extract_windows(np.arange(10), window_size=window_size, hop_size=hop_size)


def test_compute_feature_matrix_is_deterministic_and_float32():
    signal = np.sin(np.linspace(0, 2 * np.pi, 32, dtype=np.float32))
    feature_names = ("mean", "std", "energy", "dominant_freq")

    x_a, starts_a = compute_feature_matrix(
        signal,
        window_size=16,
        hop_size=8,
        fs=16.0,
        feature_names=feature_names,
    )
    x_b, starts_b = compute_feature_matrix(
        signal,
        window_size=16,
        hop_size=8,
        fs=16.0,
        feature_names=feature_names,
    )

    assert x_a.shape == (3, len(feature_names))
    assert x_a.dtype == np.float32
    np.testing.assert_array_equal(starts_a, starts_b)
    np.testing.assert_allclose(x_a, x_b)
    assert np.all(np.isfinite(x_a))


def test_standardize_and_apply_scaler_keep_contract():
    x_mat = np.array(
        [
            [1.0, 10.0, 5.0],
            [2.0, 20.0, 5.0],
            [3.0, 30.0, 5.0],
        ],
        dtype=np.float32,
    )

    x_scaled, mean, std = standardize(x_mat)
    reapplied = apply_scaler(x_mat, mean, std)

    assert x_scaled.shape == x_mat.shape
    assert x_scaled.dtype == np.float32
    assert mean.dtype == np.float32
    assert std.dtype == np.float32
    np.testing.assert_allclose(x_scaled, reapplied)
    assert std[-1] > 0.0


def test_available_features_matches_canonical_catalogue():
    assert available_features() == ALL_FEATURES
    assert "mean" in ALL_FEATURES
    assert "dominant_freq" in ALL_FEATURES
