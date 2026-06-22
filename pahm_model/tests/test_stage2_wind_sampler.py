"""Contract tests for the Stage 2 wind perturbation sampler."""

from __future__ import annotations

import numpy as np
import pytest

from pahm_model.stage2.wind_sampler import (
    OUWaveformSynthesizer,
    WindPerturbationSampler,
    to_wind_magnitude,
)


class _FakeGMM:
    n_components = 2

    def sample(self, n, random_state=None):
        del random_state
        features = np.array(
            [
                [0.5, 0.1, 1.0],
                [-0.5, 0.2, 2.0],
                [0.0, 0.3, 3.0],
            ],
            dtype=np.float32,
        )[:n]
        labels = np.arange(n, dtype=np.int32) % self.n_components
        return features, labels


class _FakeSynthesizer:
    def synthesize(self, length, bias, amp, freq, rng):
        del rng
        return np.full(length, bias + amp + freq, dtype=np.float32)


def _sampler(seed=42):
    return WindPerturbationSampler(
        gmm=_FakeGMM(),
        scaler_mean=np.zeros(3, dtype=np.float32),
        scaler_std=np.ones(3, dtype=np.float32),
        feature_names=["mean", "std", "dominant_freq"],
        fs=50.0,
        seed=seed,
        synthesizer=_FakeSynthesizer(),
    )


def test_sampler_returns_tau_matrix_and_optional_labels():
    sampler = _sampler()

    tau, labels = sampler.sample(2, 5, return_labels=True)

    assert tau.shape == (2, 5)
    assert tau.dtype == np.float32
    assert labels.shape == (2,)
    assert labels.dtype == np.int32
    np.testing.assert_allclose(tau[0], np.full(5, 1.6, dtype=np.float32))
    np.testing.assert_allclose(tau[1], np.full(5, 1.7, dtype=np.float32))


def test_sampler_rejects_invalid_sample_shape():
    sampler = _sampler()

    with pytest.raises(ValueError):
        sampler.sample(0, 5)
    with pytest.raises(ValueError):
        sampler.sample(2, 0)


def test_sampler_rejects_missing_target_features():
    with pytest.raises(ValueError, match="freq feature"):
        WindPerturbationSampler(
            gmm=_FakeGMM(),
            scaler_mean=np.zeros(2),
            scaler_std=np.ones(2),
            feature_names=["mean", "std"],
        )


def test_ou_synthesizer_is_seed_reproducible_and_finite():
    synth = OUWaveformSynthesizer(fs=50.0)
    rng_a = np.random.default_rng(123)
    rng_b = np.random.default_rng(123)

    tau_a = synth.synthesize(length=20, bias=0.1, amp=0.2, freq=1.5, rng=rng_a)
    tau_b = synth.synthesize(length=20, bias=0.1, amp=0.2, freq=1.5, rng=rng_b)

    assert tau_a.shape == (20,)
    assert tau_a.dtype == np.float32
    assert np.all(np.isfinite(tau_a))
    np.testing.assert_allclose(tau_a, tau_b)


def test_to_wind_magnitude_saturates_and_rejects_invalid_scale():
    tau = np.array([-2.0, -0.5, 0.0, 0.5, 2.0], dtype=np.float32)

    magnitude = to_wind_magnitude(tau, max_wind_torque=1.0)

    np.testing.assert_allclose(magnitude, np.array([1.0, 0.5, 0.0, 0.5, 1.0]))
    with pytest.raises(ValueError):
        to_wind_magnitude(tau, max_wind_torque=0.0)
