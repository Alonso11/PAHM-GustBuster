#!/usr/bin/env python3
# Copyright (C) 2024-2026 Team GLMPV
# EL5857 Aprendizaje Automático — Proyecto 2 · Etapa 2
"""
=============================================================================
Autores: David Leiton
         (Bajo la dirección del Prof. Pablo Alvarado Moya)
Curso: EL 5857 Aprendizaje Automático — I Semestre 2026

Auditoría de IA: Generado con asistencia de Claude (Anthropic) revisión manual de los autores.
=============================================================================
Pure clustering-validation functions for E2-06  (FR-10).

All functions are stateless and side-effect-free, making them
trivially unit-testable (NFR-6).

Key functions
-------------
compute_ari          — Adjusted Rand Index (label-permutation invariant).
compute_nmi          — Normalized Mutual Information.
predict_gmm          — GMM hard-assignment predictions.
predict_vae_kmeans   — VAE latent encoding + KMeans clustering.
align_labels         — Majority-vote mapping for confusion matrix display.
classification_report_dict — ARI, NMI, accuracy in one dict.
"""

from __future__ import annotations

import numpy as np
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score


# ---------------------------------------------------------------------------
# Information-theoretic clustering metrics
# ---------------------------------------------------------------------------

def compute_ari(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Adjusted Rand Index between true and predicted cluster labels.

    ARI = 1.0  → perfect agreement.
    ARI = 0.0  → random labelling (expected value).
    ARI < 0.0  → worse than random.

    Invariant to cluster-label permutations.
    """
    return float(adjusted_rand_score(y_true, y_pred))


def compute_nmi(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Normalized Mutual Information between true and predicted labels.

    NMI = 1.0  → perfect agreement.
    NMI = 0.0  → no mutual information.

    Uses arithmetic mean normalisation (average_method="arithmetic").
    Invariant to cluster-label permutations.
    """
    return float(normalized_mutual_info_score(y_true, y_pred,
                                              average_method="arithmetic"))


# ---------------------------------------------------------------------------
# Model predictions
# ---------------------------------------------------------------------------

def predict_gmm(x_scaled: np.ndarray, gmm_model) -> np.ndarray:
    """Return hard cluster assignments from a fitted GMMWindModel.

    Parameters
    ----------
    x_scaled  : (N, F) z-scored feature matrix.
    gmm_model : fitted GMMWindModel instance.

    Returns
    -------
    np.ndarray (N,) int — cluster index per sample.
    """
    return gmm_model.predict(x_scaled).astype(np.int32)


def predict_vae_kmeans(
    x_scaled:  np.ndarray,
    vae_model,
    n_clusters: int = 4,
    device=None,
    seed:      int = 42,
) -> np.ndarray:
    """Encode features with a WindVAE then cluster latent vectors with KMeans.

    The VAE encoder maps each feature window to a deterministic latent
    vector mu(x).  KMeans then partitions these vectors into n_clusters
    groups, providing discrete cluster assignments for ARI/NMI comparison.

    Parameters
    ----------
    x_scaled   : (N, F) z-scored feature matrix.
    vae_model  : fitted WindVAE instance.
    n_clusters : number of KMeans clusters (should match GMM K).
    device     : torch device (inferred from vae_model if None).
    seed       : random state for KMeans.

    Returns
    -------
    np.ndarray (N,) int — cluster index per sample.
    """
    import torch  # pylint: disable=import-outside-toplevel

    if device is None:
        device = next(vae_model.parameters()).device

    x_tensor = torch.tensor(x_scaled, dtype=torch.float32).to(device)
    z_mu     = vae_model.encode_mean(x_tensor).cpu().numpy()  # (N, d)

    km = KMeans(n_clusters=n_clusters, random_state=seed, n_init=10)
    return km.fit_predict(z_mu).astype(np.int32)


# ---------------------------------------------------------------------------
# Label alignment (for confusion matrix display only)
# ---------------------------------------------------------------------------

def align_labels(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    n_classes: int,
) -> np.ndarray:
    """Re-index predicted labels so each cluster maps to its majority true class.

    This alignment is used ONLY for human-readable confusion matrix display.
    ARI and NMI are computed on raw (unaligned) labels because they are
    already invariant to cluster-label permutations.

    Parameters
    ----------
    y_true    : (N,) ground-truth integer labels.
    y_pred    : (N,) predicted cluster indices.
    n_classes : total number of classes / clusters.

    Returns
    -------
    np.ndarray (N,) — y_pred relabelled for readable display.
    """
    mapping = np.zeros(n_classes, dtype=np.int32)
    for cluster_id in range(n_classes):
        mask = y_pred == cluster_id
        if mask.sum() == 0:
            mapping[cluster_id] = cluster_id
            continue
        counts = np.bincount(y_true[mask], minlength=n_classes)
        mapping[cluster_id] = int(np.argmax(counts))
    return mapping[y_pred]


# ---------------------------------------------------------------------------
# Confusion matrix (count-based, no normalisation — caller decides)
# ---------------------------------------------------------------------------

def confusion_matrix_counts(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    n_classes: int,
) -> np.ndarray:
    """Return a (n_classes, n_classes) count matrix.

    Rows = true class, Columns = predicted cluster.
    """
    mat = np.zeros((n_classes, n_classes), dtype=np.int32)
    for true_cls, pred_cls in zip(y_true, y_pred):
        mat[int(true_cls), int(pred_cls)] += 1
    return mat


# ---------------------------------------------------------------------------
# Convenience bundle
# ---------------------------------------------------------------------------

def clustering_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
) -> dict:
    """Return a dict with ARI and NMI for one model.

    Parameters
    ----------
    y_true : (N,) ground-truth integer labels.
    y_pred : (N,) predicted cluster indices.

    Returns
    -------
    dict with keys: ari, nmi.
    """
    return {
        "ari": round(compute_ari(y_true, y_pred), 4),
        "nmi": round(compute_nmi(y_true, y_pred), 4),
    }


# ---------------------------------------------------------------------------
# Real-data exploration (no ground truth)
# ---------------------------------------------------------------------------

def cluster_stats(
    y_pred:      np.ndarray,
    traj_ids:    np.ndarray,
    traj_names:  list,
    n_clusters:  int,
) -> dict:
    """Summarise cluster distribution for exploratory real-data analysis.

    Parameters
    ----------
    y_pred      : (N,) cluster assignments.
    traj_ids    : (N,) trajectory index per window.
    traj_names  : list of trajectory names indexed by traj_ids.
    n_clusters  : number of clusters.

    Returns
    -------
    dict mapping cluster_id → {n_windows, dominant_traj, traj_distribution}.
    """
    stats: dict = {}
    for cid in range(n_clusters):
        mask    = y_pred == cid
        t_ids   = traj_ids[mask]
        counts  = np.bincount(t_ids, minlength=len(traj_names))
        dominant_idx  = int(np.argmax(counts))
        traj_dist = {
            str(traj_names[idx]): int(counts[idx])
            for idx in np.argsort(-counts)[:5]   # top-5 trajectories
            if counts[idx] > 0
        }
        stats[int(cid)] = {
            "n_windows":     int(mask.sum()),
            "dominant_traj": str(traj_names[dominant_idx]),
            "traj_dist_top5": traj_dist,
        }
    return stats


def pca_2d(z_mu: np.ndarray) -> np.ndarray:
    """Project latent vectors to 2D via PCA (no sklearn dependency needed).

    Uses the two largest-variance directions of z_mu.

    Parameters
    ----------
    z_mu : (N, d) latent matrix.

    Returns
    -------
    np.ndarray (N, 2) — 2D projection.
    """
    centered = z_mu - z_mu.mean(axis=0)
    _, _, vt  = np.linalg.svd(centered, full_matrices=False)
    return centered @ vt[:2].T
