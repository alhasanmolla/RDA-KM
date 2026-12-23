"""Baseline clustering implementations used in the stress-test suite."""
from __future__ import annotations

import numpy as np
from sklearn.cluster import KMeans
from sklearn.mixture import GaussianMixture


def fit_kmeans(X: np.ndarray, n_clusters: int, seed: int, max_iter: int = 200, n_init: int = 10):
    model = KMeans(
        n_clusters=n_clusters,
        init="k-means++",
        n_init=n_init,
        max_iter=max_iter,
        tol=1e-4,
        random_state=seed,
        algorithm="lloyd",
    )
    model.fit(X)
    return model.labels_.astype(int), model.cluster_centers_, int(model.n_iter_)


def fit_gmm(X: np.ndarray, n_clusters: int, seed: int, max_iter: int = 150):
    # Diagonal covariance is intentionally used across all dimensions for a
    # stable, computationally comparable Gaussian-mixture baseline.
    model = GaussianMixture(
        n_components=n_clusters,
        covariance_type="diag",
        n_init=2,
        max_iter=max_iter,
        reg_covar=1e-5,
        random_state=seed,
        init_params="kmeans",
    )
    labels = model.fit_predict(X)
    return labels.astype(int), model.means_, int(model.n_iter_)


def fit_trimmed_kmeans(
    X: np.ndarray,
    n_clusters: int,
    seed: int,
    trim_fraction: float,
    max_iter: int = 100,
    tol: float = 1e-5,
):
    """Trimmed K-Means with an oracle trim fraction.

    The benchmark supplies the known synthetic contamination proportion. This
    is an intentionally strong, oracle-informed robust baseline and must be
    labelled as such in any paper table.
    """
    trim_fraction = float(np.clip(trim_fraction, 0.0, 0.8))
    init_model = KMeans(
        n_clusters=n_clusters,
        init="k-means++",
        n_init=5,
        max_iter=100,
        random_state=seed,
        algorithm="lloyd",
    ).fit(X)
    centers = init_model.cluster_centers_.copy()
    n = X.shape[0]
    n_keep = max(n_clusters, int(np.floor(n * (1.0 - trim_fraction))))
    previous_kept = None
    used_iters = 0

    for used_iters in range(1, max_iter + 1):
        d2 = np.maximum(
            np.sum(X * X, axis=1, keepdims=True)
            + np.sum(centers * centers, axis=1)[None, :]
            - 2.0 * X @ centers.T,
            0.0,
        )
        labels_all = np.argmin(d2, axis=1)
        residual = d2[np.arange(n), labels_all]
        keep_idx = np.argpartition(residual, n_keep - 1)[:n_keep]
        keep_mask = np.zeros(n, dtype=bool)
        keep_mask[keep_idx] = True

        new_centers = centers.copy()
        for k in range(n_clusters):
            mask = keep_mask & (labels_all == k)
            if np.any(mask):
                new_centers[k] = X[mask].mean(axis=0)
            else:
                worst_kept = keep_idx[np.argmax(residual[keep_idx])]
                new_centers[k] = X[worst_kept]

        shift = float(np.linalg.norm(new_centers - centers))
        same_keep = previous_kept is not None and np.array_equal(np.sort(keep_idx), previous_kept)
        centers = new_centers
        previous_kept = np.sort(keep_idx)
        if same_keep and shift <= tol * (1.0 + float(np.linalg.norm(centers))):
            break

    d2 = np.maximum(
        np.sum(X * X, axis=1, keepdims=True)
        + np.sum(centers * centers, axis=1)[None, :]
        - 2.0 * X @ centers.T,
        0.0,
    )
    labels_all = np.argmin(d2, axis=1)
    residual = d2[np.arange(n), labels_all]
    keep_idx = np.argpartition(residual, n_keep - 1)[:n_keep]
    labels = labels_all.copy()
    trimmed_mask = np.ones(n, dtype=bool)
    trimmed_mask[keep_idx] = False
    labels[trimmed_mask] = -1
    return labels.astype(int), centers, int(used_iters), int(trimmed_mask.sum())
