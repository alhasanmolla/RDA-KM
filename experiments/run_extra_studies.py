"""Real-world dataset validation and hyperparameter sensitivity studies for RDA-KM."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.datasets import load_breast_cancer, load_iris, load_wine
from sklearn.metrics import adjusted_rand_score
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.baselines import fit_gmm, fit_kmeans, fit_trimmed_kmeans
from src.rda_km import RDAKMeans


def _contaminate(X: np.ndarray, y: np.ndarray, cont: float, seed: int):
    if cont <= 0.0:
        return X, y, np.ones(len(X), dtype=bool)
    rng = np.random.default_rng(seed)
    n_in = len(X)
    n_out = int(round(n_in * cont / (1.0 - cont)))
    # Heavy-tailed t(df=2) outliers scaled to 4x feature std
    out = rng.standard_t(df=2, size=(n_out, X.shape[1])) * 4.0
    X_all = np.vstack([X, out])
    y_all = np.concatenate([y, np.full(n_out, -1, dtype=int)])
    inlier_mask = np.concatenate([np.ones(n_in, dtype=bool), np.zeros(n_out, dtype=bool)])
    return X_all, y_all, inlier_mask


def run_real_world(out_dir: Path) -> pd.DataFrame:
    loaders = {
        "iris": load_iris,
        "wine": load_wine,
        "breast_cancer": load_breast_cancer,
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

                rda = RDAKMeans(n_clusters=k, random_state=seed).fit(X)
                km1_l, _, _ = fit_kmeans(X, k, seed, 200, n_init=1)
                km10_l, _, _ = fit_kmeans(X, k, seed, 200, n_init=10)
                gmm_l, _, _ = fit_gmm(X, k, seed, 150)
                tkm_l, _, _, _ = fit_trimmed_kmeans(X, k, seed, cont, max_iter=100)

                for mname, pred in [
                    ("RDA-KM", rda.labels_),
                    ("KMeans++ (1 restart)", km1_l),
                    ("KMeans++ (10 restarts)", km10_l),
                    ("GMM-diag", gmm_l),
                    ("Trimmed K-Means (oracle)", tkm_l),
                ]:
                    rows.append({
                        "dataset": name,
                        "n_inliers": int(in_mask.sum()),
                        "n_features": int(X.shape[1]),
                        "n_clusters": k,
                        "contamination": cont,
                        "seed": seed,
                        "method": mname,
                        "inlier_ari": float(adjusted_rand_score(y_in, pred[in_mask])),
                    })
    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "real_world_per_seed.csv", index=False)
    summary = (
        df.groupby(["dataset", "contamination", "method"], as_index=False)["inlier_ari"]
        .agg(["mean", "std"])
        .reset_index()
    )
    summary.to_csv(out_dir / "real_world_summary.csv", index=False)
    return summary


def run_sensitivity(out_dir: Path) -> pd.DataFrame:
    from src.datasets import make_dataset

    grid = {
        "q": [0.6, 0.7, 0.8, 0.9],
        "gamma": [0.75, 1.0, 1.5, 2.0],
        "alpha": [0.75, 0.85, 0.92],
        "kappa": [1.0, 1.5, 2.0, 2.5],
    }
    defaults = {"q": 0.8, "gamma": 1.0, "alpha": 0.85, "kappa": 1.5}
    rows = []
    for param, values in grid.items():
        for val in values:
            cfg = dict(defaults)
            cfg[param] = val
            for scenario in ["heavy_tail_noise", "overlap"]:
                for seed in range(10):
                    X, y, _, _ = make_dataset(
                        scenario=scenario,
                        n_inliers=900,
                        n_features=10,
                        n_clusters=4,
                        contamination=0.2,
                        seed=seed,
                    )
                    model = RDAKMeans(
                        n_clusters=4,
                        q=cfg["q"],
                        gamma=cfg["gamma"],
                        alpha=cfg["alpha"],
                        kappa=cfg["kappa"],
                        random_state=seed,
                    ).fit(X)
                    in_mask = y != -1
                    ari = float(adjusted_rand_score(y[in_mask], model.labels_[in_mask]))
                    rows.append({
                        "param": param,
                        "value": val,
                        "scenario": scenario,
                        "seed": seed,
                        "inlier_ari": ari,
                    })
    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "sensitivity_per_seed.csv", index=False)
    summary = (
        df.groupby(["param", "value", "scenario"], as_index=False)["inlier_ari"]
        .agg(["mean", "std"])
        .reset_index()
    )
    summary.to_csv(out_dir / "sensitivity_summary.csv", index=False)
    return summary


if __name__ == "__main__":
    out = ROOT / "results_extra"
    out.mkdir(parents=True, exist_ok=True)
    rw_path = out / "real_world_summary.csv"
    if rw_path.exists():
        rw = pd.read_csv(rw_path)
    else:
        rw = run_real_world(out)
    sens = run_sensitivity(out)
    print("Real-world summary:\n", rw.to_string(index=False))
    print("\nSensitivity summary:\n", sens.to_string(index=False))
