"""Reproducible synthetic stress-test datasets for robust clustering."""
from __future__ import annotations

import numpy as np

SCENARIOS = [
    "overlap",
    "unequal_size",
    "anisotropic",
    "high_dimensional",
    "minority_cluster",
    "heavy_tail_noise",
    "structured_noise",
]


def _balanced_sizes(n: int, k: int) -> np.ndarray:
    sizes = np.full(k, n // k, dtype=int)
    sizes[: n % k] += 1
    return sizes


def _base_means(scenario: str, p: int, k: int) -> np.ndarray:
    if k != 4:
        # Generic fallback: place centers on a circle in the first two dimensions.
        angles = np.linspace(0, 2 * np.pi, k, endpoint=False)
        means = np.zeros((k, p))
        means[:, 0] = 4.0 * np.cos(angles)
        if p > 1:
            means[:, 1] = 4.0 * np.sin(angles)
        return means

    means = np.zeros((4, p), dtype=float)
    if scenario == "overlap":
        means[:, :2] = np.array([[-1.7, 0.0], [1.7, 0.0], [0.0, -1.7], [0.0, 1.7]])
    elif scenario in {"unequal_size", "heavy_tail_noise", "structured_noise"}:
        means[:, :2] = np.array([[-4.2, -4.2], [-4.2, 4.2], [4.2, -4.2], [4.2, 4.2]])
    elif scenario == "anisotropic":
        means[:, :2] = np.array([[-4.0, -3.0], [-4.0, 3.0], [4.0, -3.0], [4.0, 3.0]])
    elif scenario == "high_dimensional":
        signs = np.array([[1, 1, 1, 1], [1, -1, -1, 1], [-1, 1, -1, 1], [-1, -1, 1, 1]], dtype=float)
        means[:, :4] = 2.7 * signs
    elif scenario == "minority_cluster":
        means[:, :2] = np.array([[-4.5, -1.0], [0.0, 4.0], [4.5, -1.0], [0.0, -4.5]])
    else:
        raise ValueError(f"Unknown scenario: {scenario}")
    return means


def make_dataset(
    scenario: str,
    contamination: float,
    seed: int,
    n_inliers: int = 900,
    n_features: int = 10,
    n_clusters: int = 4,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
    """Return X, labels (-1 for outliers), true centers, and metadata.

    The inlier sample size is held fixed at n_inliers. The number of added
    contaminants is chosen so that outliers are approximately the requested
    fraction of the final dataset.
    """
    if scenario not in SCENARIOS:
        raise ValueError(f"scenario must be one of {SCENARIOS}")
    if not 0.0 <= contamination < 0.8:
        raise ValueError("contamination must be in [0, 0.8)")
    if n_features < 2:
        raise ValueError("n_features must be >= 2")

    rng = np.random.default_rng(seed)
    p, k = n_features, n_clusters
    means = _base_means(scenario, p, k)

    if scenario in {"unequal_size", "minority_cluster"} and k == 4:
        proportions = np.array([0.55, 0.25, 0.15, 0.05]) if scenario == "unequal_size" else np.array([0.70, 0.20, 0.07, 0.03])
        sizes = np.floor(proportions * n_inliers).astype(int)
        sizes[-1] += n_inliers - int(sizes.sum())
    else:
        sizes = _balanced_sizes(n_inliers, k)

    chunks = []
    y_chunks = []
    for cluster_id, count in enumerate(sizes):
        if scenario == "overlap":
            cov = np.eye(p) * (1.55 ** 2)
        elif scenario in {"unequal_size", "heavy_tail_noise", "structured_noise"}:
            cov = np.eye(p) * (0.95 ** 2)
        elif scenario == "anisotropic":
            # Distinct orientations and condition numbers in the full feature space.
            A = rng.normal(size=(p, p))
            Q, _ = np.linalg.qr(A)
            eigs = np.geomspace(0.18, 3.8, p)
            eigs = np.roll(eigs, cluster_id * max(1, p // k))
            cov = Q @ np.diag(eigs) @ Q.T
        elif scenario == "high_dimensional":
            cov = np.eye(p) * (0.95 ** 2)
            cov[4:, 4:] *= 1.0
        elif scenario == "minority_cluster":
            scale = 0.55 if cluster_id == 3 else 1.05
            cov = np.eye(p) * (scale ** 2)
        else:
            cov = np.eye(p)

        Xi = rng.multivariate_normal(means[cluster_id], cov, size=int(count))
        chunks.append(Xi)
        y_chunks.append(np.full(int(count), cluster_id, dtype=int))

    X_in = np.vstack(chunks)
    y_in = np.concatenate(y_chunks)
    order = rng.permutation(n_inliers)
    X_in, y_in = X_in[order], y_in[order]

    n_out = int(round(n_inliers * contamination / max(1.0 - contamination, 1e-12)))
    if n_out > 0:
        if scenario == "heavy_tail_noise":
            # Multivariate Student-t contamination with low degrees of freedom.
            z = rng.normal(size=(n_out, p))
            chi = rng.chisquare(df=2.0, size=(n_out, 1))
            X_out = 3.0 * z / np.sqrt(np.maximum(chi / 2.0, 1e-12))
        elif scenario == "structured_noise":
            # Coherent nuisance groups midway between legitimate clusters.
            distractor_means = np.zeros((2, p))
            distractor_means[:, :2] = np.array([[0.0, 0.0], [0.0, 6.0]])
            noise_labels = rng.integers(0, 2, size=n_out)
            X_out = np.vstack([
                rng.multivariate_normal(distractor_means[g], np.eye(p) * 0.45**2, size=int(np.sum(noise_labels == g)))
                for g in (0, 1)
            ])
            rng.shuffle(X_out)
        else:
            # Diffuse contamination. Use a wider range in all coordinates.
            X_out = rng.uniform(low=-8.0, high=8.0, size=(n_out, p))

        X = np.vstack([X_in, X_out])
        y = np.concatenate([y_in, np.full(n_out, -1, dtype=int)])
        outlier_mask = np.concatenate([np.zeros(n_inliers, dtype=bool), np.ones(n_out, dtype=bool)])
        perm = rng.permutation(X.shape[0])
        X, y, outlier_mask = X[perm], y[perm], outlier_mask[perm]
    else:
        X, y = X_in, y_in
        outlier_mask = np.zeros(X.shape[0], dtype=bool)

    metadata = {
        "scenario": scenario,
        "seed": int(seed),
        "requested_contamination": float(contamination),
        "actual_contamination": float(np.mean(outlier_mask)),
        "n_inliers": int(n_inliers),
        "n_outliers": int(n_out),
        "n_total": int(X.shape[0]),
        "n_features": int(p),
        "n_clusters": int(k),
        "outlier_type": "student_t_df2" if scenario == "heavy_tail_noise" else ("structured_gaussian" if scenario == "structured_noise" else "uniform"),
    }
    return X.astype(float), y.astype(int), means, metadata
