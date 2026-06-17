"""Contract tests for the Stage 2 GMM representation."""

from __future__ import annotations

import numpy as np
import pytest

from pahm_model.stage2.gmm_model import BICSweep, GMMWindModel


def _clustered_matrix() -> np.ndarray:
    rng = np.random.default_rng(0)
    left = rng.normal(loc=-2.0, scale=0.15, size=(12, 3))
    right = rng.normal(loc=2.0, scale=0.15, size=(12, 3))
    return np.vstack([left, right]).astype(np.float32)


def test_gmm_fit_predict_and_scores_have_expected_shapes():
    x_mat = _clustered_matrix()
    model = GMMWindModel(n_components=2, n_init=1, random_state=7, max_iter=100)

    returned = model.fit(x_mat)
    labels = model.predict(x_mat)
    probabilities = model.predict_proba(x_mat)
    scores = model.score_samples(x_mat)

    assert returned is model
    assert model.is_fitted
    assert model.converged
    assert labels.shape == (x_mat.shape[0],)
    assert probabilities.shape == (x_mat.shape[0], 2)
    assert scores.shape == (x_mat.shape[0],)
    np.testing.assert_allclose(probabilities.sum(axis=1), 1.0)
    assert isinstance(model.bic(x_mat), float)
    assert isinstance(model.aic(x_mat), float)


def test_gmm_methods_require_fit_first():
    model = GMMWindModel(n_components=2)

    with pytest.raises(RuntimeError):
        model.predict(np.zeros((2, 3), dtype=np.float32))


def test_gmm_save_and_load_round_trip(tmp_path):
    x_mat = _clustered_matrix()
    model = GMMWindModel(n_components=2, n_init=1, random_state=7).fit(x_mat)

    path = model.save(tmp_path / "gmm.pkl")
    loaded = GMMWindModel.load(path)

    assert loaded.is_fitted
    assert loaded.n_components == model.n_components
    np.testing.assert_array_equal(loaded.predict(x_mat), model.predict(x_mat))


def test_gmm_sample_seed_override_is_reproducible():
    x_mat = _clustered_matrix()
    model = GMMWindModel(n_components=2, n_init=1, random_state=7).fit(x_mat)

    samples_a, components_a = model.sample(5, random_state=123)
    samples_b, components_b = model.sample(5, random_state=123)

    assert samples_a.shape == (5, x_mat.shape[1])
    assert components_a.shape == (5,)
    np.testing.assert_allclose(samples_a, samples_b)
    np.testing.assert_array_equal(components_a, components_b)


def test_bic_sweep_records_one_result_per_k():
    x_mat = _clustered_matrix()
    sweep = BICSweep(range(1, 3), n_init=1, random_state=7).run(x_mat)

    results = sweep.results_as_dict()

    assert [row["k"] for row in results] == [1, 2]
    assert sweep.optimal_k("bic") in {1, 2}
    assert sweep.optimal_k("aic") in {1, 2}
    assert len(sweep.delta_bic()) == 1
    assert sweep.elbow_k() in {1, 2}
