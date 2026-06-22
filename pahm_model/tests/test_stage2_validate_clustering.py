"""Contract tests for Stage 2 clustering validation helpers."""

from __future__ import annotations

import numpy as np

from pahm_model.stage2.validate_clustering import (
    align_labels,
    cluster_stats,
    clustering_metrics,
    compute_ari,
    compute_nmi,
    confusion_matrix_counts,
    pca_2d,
    predict_gmm,
)


class _FakeGMM:
    def predict(self, x_mat):
        return np.asarray(x_mat[:, 0] > 0, dtype=np.int64)


def test_ari_and_nmi_are_permutation_invariant_for_perfect_labels():
    y_true = np.array([0, 0, 1, 1, 2, 2])
    y_pred = np.array([2, 2, 0, 0, 1, 1])

    assert compute_ari(y_true, y_pred) == 1.0
    assert compute_nmi(y_true, y_pred) == 1.0
    assert clustering_metrics(y_true, y_pred) == {"ari": 1.0, "nmi": 1.0}


def test_align_labels_and_confusion_matrix_counts():
    y_true = np.array([0, 0, 1, 1, 2, 2])
    y_pred = np.array([1, 1, 2, 2, 0, 0])

    aligned = align_labels(y_true, y_pred, n_classes=3)
    counts = confusion_matrix_counts(y_true, y_pred, n_classes=3)

    np.testing.assert_array_equal(aligned, y_true)
    assert counts.shape == (3, 3)
    assert counts[0, 1] == 2
    assert counts[1, 2] == 2
    assert counts[2, 0] == 2


def test_predict_gmm_delegates_to_model_and_returns_int32():
    x_mat = np.array([[-1.0, 0.0], [2.0, 0.0]], dtype=np.float32)

    labels = predict_gmm(x_mat, _FakeGMM())

    assert labels.dtype == np.int32
    np.testing.assert_array_equal(labels, np.array([0, 1], dtype=np.int32))


def test_cluster_stats_reports_distribution_by_cluster():
    y_pred = np.array([0, 0, 1, 1, 1])
    traj_ids = np.array([0, 1, 1, 2, 2])
    traj_names = ["a", "b", "c"]

    stats = cluster_stats(y_pred, traj_ids, traj_names, n_clusters=2)

    assert stats[0]["n_windows"] == 2
    assert stats[1]["n_windows"] == 3
    assert stats[1]["dominant_traj"] == "c"


def test_pca_2d_returns_two_dimensional_projection():
    z_mu = np.array(
        [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [1.0, 1.0, 1.0],
        ],
        dtype=np.float32,
    )

    projected = pca_2d(z_mu)

    assert projected.shape == (4, 2)
    assert np.all(np.isfinite(projected))
