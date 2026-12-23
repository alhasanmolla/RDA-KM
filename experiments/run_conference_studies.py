"""Conference-grade evaluation: non-oracle robust baselines and 4 UCI datasets."""
from __future__ import annotations

import os
os.environ["OMP_NUM_THREADS"] = "1"

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.datasets import load_breast_cancer, load_digits, load_iris, load_wine
from sklearn.metrics import adjusted_rand_score
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.baselines import fit_kmeans, fit_trimmed_kmeans
from src.datasets import make_dataset
from src.rda_km import RDAKMeans, _kmeans_plus_plus, _squared_distances


def fit_huber_kmeans(X: np.ndarray, k: int, seed: int, max_iter: int = 100) -> np.ndarray:
    """Non-oracle Huber M-estimator K-Means with adaptive median-distance scale."""
    rng = np.random.default_rng(seed)
    best_labels = None
    best_obj = np.inf
    for _ in range(5):
        centers = _kmeans_plus_plus(X, k, rng)
        for _ in range(max_iter):
            d2 = _squared_distances(X, centers)
            d = np.sqrt(d2)
            labels = np.argmin(d, axis=1)
            nearest = d[np.arange(len(X)), labels]
            delta = max(1.5 * float(np.median(nearest)), 1e-6)
            w = np.where(nearest <= delta, 1.0, delta / np.maximum(nearest, 1e-12))
            new_centers = centers.copy()
            for j in range(k):
                m = labels == j
                if np.any(m) and w[m].sum() > 1e-12:
                    new_centers[j] = (w[m, None] * X[m]).sum(axis=0) / w[m].sum()
            if np.linalg.norm(new_centers - centers) <= 1e-5 * (1.0 + np.linalg.norm(centers)):
                centers = new_centers
                break
            centers = new_centers
        d = np.sqrt(_squared_distances(X, centers))
        nearest = np.min(d, axis=1)
        delta = max(1.5 * float(np.median(nearest)), 1e-6)
        obj = float(np.sum(np.where(nearest <= delta, 0.5 * nearest ** 2, delta * (nearest - 0.5 * delta))))
        if obj < best_obj:
            best_obj = obj
            best_labels = np.argmin(d, axis=1)
    return best_labels


def fit_student_t_em(X: np.ndarray, k: int, seed: int, nu: float = 3.0, max_iter: int = 80) -> np.ndarray:
    """Non-oracle diagonal Student-t Mixture Model via EM."""
    rng = np.random.default_rng(seed)
    n, p = X.shape
    means = _kmeans_plus_plus(X, k, rng)
    vars_ = np.ones((k, p), dtype=float)
    pis = np.full(k, 1.0 / k)

    for _ in range(max_iter):
        # E-step: compute Mahalanobis distances
        mahal = np.empty((n, k), dtype=float)
        log_det = np.sum(np.log(np.maximum(vars_, 1e-6)), axis=1)
        for j in range(k):
            diff = X - means[j]
            mahal[:, j] = np.sum((diff * diff) / np.maximum(vars_[j], 1e-6), axis=1)
        log_prob = (
            np.log(np.maximum(pis, 1e-12))[None, :]
            - 0.5 * log_det[None, :]
            - 0.5 * (nu + p) * np.log1p(mahal / nu)
        )
        log_prob -= np.max(log_prob, axis=1, keepdims=True)
        resp = np.exp(np.clip(log_prob, -700.0, 0.0))
        resp /= np.maximum(resp.sum(axis=1, keepdims=True), 1e-300)
        u = (nu + p) / (nu + mahal)

        # M-step
        nk = resp.sum(axis=0)
        pis = np.maximum(nk / n, 1e-6)
        pis /= pis.sum()
        ru = resp * u
        denom = np.maximum(ru.sum(axis=0), 1e-12)
        new_means = (ru.T @ X) / denom[:, None]
        for j in range(k):
            diff = X - new_means[j]
            vars_[j] = np.maximum((ru[:, j, None] * (diff * diff)).sum(axis=0) / max(nk[j], 1e-6), 1e-4)
        if np.linalg.norm(new_means - means) <= 1e-4 * (1.0 + np.linalg.norm(means)):
            means = new_means
            break
        means = new_means
    return np.argmax(resp, axis=1)


def _contaminate(X: np.ndarray, y: np.ndarray, cont: float, seed: int):
    if cont <= 0.0:
        return X, y, np.ones(len(X), dtype=bool)
    rng = np.random.default_rng(seed)
    n_in = len(X)
    n_out = int(round(n_in * cont / (1.0 - cont)))
    out = rng.standard_t(df=2, size=(n_out, X.shape[1])) * 4.0
    X_all = np.vstack([X, out])
    y_all = np.concatenate([y, np.full(n_out, -1, dtype=int)])
    inlier_mask = np.concatenate([np.ones(n_in, dtype=bool), np.zeros(n_out, dtype=bool)])
    return X_all, y_all, inlier_mask


def run_uci_with_robust_baselines(out_dir: Path) -> pd.DataFrame:
    loaders = {
        "iris": load_iris,
        "wine": load_wine,
        "breast_cancer": load_breast_cancer,
        "digits": load_digits,
    }
    rows = []
    for name, loader in loaders.items():
        data = loader()
        X_base = StandardScaler().fit_transform(data.data)
        y_base = data.target
        k = int(np.unique(y_base).size)
        for cont in [0.0, 0.1, 0.2]:
            for seed in range(10):
                X, y, in_mask = _contaminate(X_base, y_base, cont, seed * 31 + len(name))
                y_in = y[in_mask]

                rda = RDAKMeans(n_clusters=k, random_state=seed).fit(X).labels_
                km10, _, _ = fit_kmeans(X, k, seed, 200, n_init=10)
                huber = fit_huber_kmeans(X, k, seed)
                t_em = fit_student_t_em(X, k, seed)
                tkm, _, _, _ = fit_trimmed_kmeans(X, k, seed, cont, max_iter=100)

                for mname, pred in [
                    ("RDA-KM", rda),
                    ("KMeans++ (10 restarts)", km10),
                    ("Huber K-Means", huber),
                    ("Student-t EM (diag)", t_em),
                    ("Trimmed K-Means (oracle)", tkm),
                ]:
                    rows.append({
                        "dataset": name,
                        "contamination": cont,
                        "seed": seed,
                        "method": mname,
                        "inlier_ari": float(adjusted_rand_score(y_in, pred[in_mask])),
                    })
    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "uci_conference_per_seed.csv", index=False)
    summary = (
        df.groupby(["dataset", "contamination", "method"], as_index=False)["inlier_ari"]
        .agg(["mean", "std"])
        .reset_index()
    )
    summary.to_csv(out_dir / "uci_conference_summary.csv", index=False)
    return summary


def run_synthetic_robust_baselines(out_dir: Path) -> pd.DataFrame:
    rows = []
    for scenario in ["heavy_tail_noise", "structured_noise"]:
        for cont in [0.0, 0.1, 0.2, 0.3]:
            for seed in range(10):
                X, y, _, _ = make_dataset(
                    scenario=scenario,
                    n_inliers=900,
                    n_features=10,
                    n_clusters=4,
                    contamination=cont,
                    seed=seed,
                )
                in_mask = y != -1
                y_in = y[in_mask]
                rda = RDAKMeans(n_clusters=4, random_state=seed).fit(X).labels_
                huber = fit_huber_kmeans(X, 4, seed)
                t_em = fit_student_t_em(X, 4, seed)
                for mname, pred in [
                    ("RDA-KM", rda),
                    ("Huber K-Means", huber),
                    ("Student-t EM (diag)", t_em),
                ]:
                    rows.append({
                        "scenario": scenario,
                        "contamination": cont,
                        "seed": seed,
                        "method": mname,
                        "inlier_ari": float(adjusted_rand_score(y_in, pred[in_mask])),
                    })
    df = pd.DataFrame(rows)
    summary = (
        df.groupby(["scenario", "contamination", "method"], as_index=False)["inlier_ari"]
        .agg(["mean", "std"])
        .reset_index()
    )
    summary.to_csv(out_dir / "synthetic_robust_baselines.csv", index=False)
    return summary


if __name__ == "__main__":
    out = ROOT / "results_extra"
    out.mkdir(parents=True, exist_ok=True)
    uci_path = out / "uci_conference_summary.csv"
    uci = pd.read_csv(uci_path) if uci_path.exists() else run_uci_with_robust_baselines(out)
    syn = run_synthetic_robust_baselines(out)
    print("UCI summary:\n", uci.to_string(index=False))
    print("\nSynthetic robust baselines:\n", syn.to_string(index=False))
