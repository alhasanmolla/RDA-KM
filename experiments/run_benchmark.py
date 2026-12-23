from __future__ import annotations

import argparse
import csv
import json
import os
import platform
import sys
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import sklearn
from scipy.optimize import linear_sum_assignment
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.baselines import fit_gmm, fit_kmeans, fit_trimmed_kmeans
from src.datasets import SCENARIOS, make_dataset
from src.rda_km import RDAKMeans


FIELDNAMES = [
    "dataset_id", "scenario", "outlier_type", "seed", "requested_contamination",
    "actual_contamination", "n_total", "n_inliers", "n_outliers", "n_features",
    "n_clusters", "method", "inlier_ari", "inlier_nmi", "full_ari", "full_nmi",
    "center_rmse", "inlier_cluster_count", "mean_weight_inlier", "mean_weight_outlier",
    "trimmed_count", "n_iter", "runtime_sec", "status", "error", "traceback",
]


def _load_config(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as f:
        cfg = json.load(f)
    return cfg


def _center_rmse(pred_centers: np.ndarray, true_centers: np.ndarray) -> float:
    pred_centers = np.asarray(pred_centers, dtype=float)
    true_centers = np.asarray(true_centers, dtype=float)
    cost = np.sum((pred_centers[:, None, :] - true_centers[None, :, :]) ** 2, axis=2)
    row_ind, col_ind = linear_sum_assignment(cost)
    return float(np.sqrt(np.mean(cost[row_ind, col_ind])))


def _metrics(y_true: np.ndarray, y_pred: np.ndarray, true_centers: np.ndarray, pred_centers: np.ndarray) -> dict:
    inlier_mask = y_true != -1
    y_in = y_true[inlier_mask]
    p_in = y_pred[inlier_mask]
    return {
        "inlier_ari": float(adjusted_rand_score(y_in, p_in)),
        "inlier_nmi": float(normalized_mutual_info_score(y_in, p_in)),
        "full_ari": float(adjusted_rand_score(y_true, y_pred)),
        "full_nmi": float(normalized_mutual_info_score(y_true, y_pred)),
        "center_rmse": _center_rmse(pred_centers, true_centers),
        "inlier_cluster_count": int(np.unique(p_in).size),
    }


def _fit_method(method: str, X: np.ndarray, cfg: dict, seed: int, contamination: float):
    k = int(cfg["n_clusters"])
    if method == "RDA-KM":
        model = RDAKMeans(
            n_clusters=k,
            q=float(cfg["q"]),
            gamma=float(cfg["gamma"]),
            alpha=float(cfg["alpha"]),
            kappa=float(cfg["kappa"]),
            inner_iters=int(cfg["inner_iters"]),
            max_hard_iters=int(cfg["max_hard_iters"]),
            n_init=int(cfg.get("n_init", 10)),
            random_state=seed,
            tol=float(cfg.get("tol", 1e-5)),
        ).fit(X)
        extras = {
            "n_iter": int(model.n_iter_),
            "mean_weight_inlier": np.nan,
            "mean_weight_outlier": np.nan,
            "trimmed_count": 0,
            "weights": model.sample_weights_,
        }
        return model.labels_, model.cluster_centers_, extras

    if method == "KMeans++ (1 restart)":
        labels, centers, n_iter = fit_kmeans(X, k, seed, int(cfg.get("baseline_max_iter", 200)), n_init=1)
        return labels, centers, {"n_iter": n_iter, "mean_weight_inlier": np.nan,
                                "mean_weight_outlier": np.nan, "trimmed_count": 0, "weights": None}

    if method == "KMeans++ (10 restarts)":
        labels, centers, n_iter = fit_kmeans(X, k, seed, int(cfg.get("baseline_max_iter", 200)), n_init=10)
        return labels, centers, {"n_iter": n_iter, "mean_weight_inlier": np.nan,
                                "mean_weight_outlier": np.nan, "trimmed_count": 0, "weights": None}

    if method == "GMM-diag":
        labels, centers, n_iter = fit_gmm(X, k, seed, int(cfg.get("gmm_max_iter", 150)))
        return labels, centers, {"n_iter": n_iter, "mean_weight_inlier": np.nan,
                                "mean_weight_outlier": np.nan, "trimmed_count": 0, "weights": None}

    if method == "Trimmed K-Means (oracle)":
        labels, centers, n_iter, trimmed_count = fit_trimmed_kmeans(
            X, k, seed, contamination,
            max_iter=int(cfg.get("trimmed_max_iter", 100)),
            tol=float(cfg.get("tol", 1e-5)),
        )
        return labels, centers, {"n_iter": n_iter, "mean_weight_inlier": np.nan,
                                "mean_weight_outlier": np.nan, "trimmed_count": trimmed_count, "weights": None}

    raise ValueError(f"Unknown method: {method}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run RDA-KM synthetic stress-test benchmark")
    parser.add_argument("--config", type=Path, default=ROOT / "config.json")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results")
    parser.add_argument("--smoke", action="store_true", help="Run a small pipeline test (not research evidence)")
    parser.add_argument("--limit-cases", type=int, default=None, help="Run only first N dataset-seed combinations")
    args = parser.parse_args()

    cfg = _load_config(args.config)
    if args.smoke:
        cfg = dict(cfg)
        cfg["scenarios"] = ["overlap", "high_dimensional"]
        cfg["contamination_levels"] = [0.0, 0.2]
        cfg["seeds"] = [0, 1]
        cfg["n_inliers"] = 240
        cfg["inner_iters"] = 2
        cfg["max_hard_iters"] = 30
        cfg["baseline_max_iter"] = 50
        cfg["gmm_max_iter"] = 50
        cfg["trimmed_max_iter"] = 40

    scenarios = cfg.get("scenarios", SCENARIOS)
    for scenario in scenarios:
        if scenario not in SCENARIOS:
            raise ValueError(f"Unknown scenario '{scenario}'. Allowed: {SCENARIOS}")
    methods = cfg.get("methods", [
        "RDA-KM", "KMeans++ (1 restart)", "KMeans++ (10 restarts)", "GMM-diag", "Trimmed K-Means (oracle)"
    ])
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    result_path = output_dir / "per_seed_results.csv"
    config_path = output_dir / "config_used.json"
    config_path.write_text(json.dumps(cfg, indent=2), encoding="utf-8")

    run_meta = {
        "started_utc": datetime.now(timezone.utc).isoformat(),
        "python": sys.version,
        "platform": platform.platform(),
        "numpy": np.__version__,
        "scikit_learn": sklearn.__version__,
        "smoke_test": bool(args.smoke),
        "config_file": str(args.config),
        "output_dir": str(output_dir),
    }

    cases = [(scenario, float(cont), int(seed))
             for scenario in scenarios
             for cont in cfg["contamination_levels"]
             for seed in cfg["seeds"]]
    if args.limit_cases is not None:
        cases = cases[:max(0, int(args.limit_cases))]

    print("=" * 76)
    print("RDA-KM STRESS-TEST BENCHMARK")
    print(f"Cases: {len(cases)} | Methods: {methods}")
    print(f"Output: {output_dir}")
    print(f"Smoke test: {args.smoke} (smoke results are only pipeline checks)")
    print("=" * 76, flush=True)

    # Start a clean run to avoid silently mixing results from different configs.
    write_header = True
    completed = 0
    with result_path.open("w", newline="", encoding="utf-8") as f, threadpool_limits(limits=1):
        writer = csv.DictWriter(f, fieldnames=FIELDNAMES)
        if write_header:
            writer.writeheader()
            f.flush()

        for case_idx, (scenario, contamination, seed) in enumerate(cases, start=1):
            p = int(cfg.get("n_features", 10))
            if scenario == "high_dimensional":
                p = max(p, int(cfg.get("high_dimensional_features", 50)))
            X, y, true_centers, data_meta = make_dataset(
                scenario=scenario,
                contamination=contamination,
                seed=seed,
                n_inliers=int(cfg.get("n_inliers", 900)),
                n_features=p,
                n_clusters=int(cfg["n_clusters"]),
            )
            dataset_id = f"{scenario}|cont={contamination:.3f}|seed={seed}"
            print(f"[{case_idx}/{len(cases)}] {dataset_id} | n={len(X)} p={X.shape[1]}", flush=True)

            for method in methods:
                start = time.perf_counter()
                row = {key: "" for key in FIELDNAMES}
                row.update({
                    "dataset_id": dataset_id,
                    "scenario": scenario,
                    "outlier_type": data_meta["outlier_type"],
                    "seed": seed,
                    "requested_contamination": contamination,
                    "actual_contamination": data_meta["actual_contamination"],
                    "n_total": data_meta["n_total"],
                    "n_inliers": data_meta["n_inliers"],
                    "n_outliers": data_meta["n_outliers"],
                    "n_features": data_meta["n_features"],
                    "n_clusters": data_meta["n_clusters"],
                    "method": method,
                    "status": "failed",
                    "error": "",
                    "traceback": "",
                    "mean_weight_inlier": np.nan,
                    "mean_weight_outlier": np.nan,
                    "trimmed_count": 0,
                    "n_iter": np.nan,
                    "runtime_sec": np.nan,
                })
                try:
                    pred, centers, extras = _fit_method(method, X, cfg, seed, contamination)
                    metric_values = _metrics(y, pred, true_centers, centers)
                    row.update(metric_values)
                    row.update({
                        "n_iter": extras["n_iter"],
                        "trimmed_count": extras["trimmed_count"],
                    })
                    weights = extras.get("weights")
                    if weights is not None:
                        inlier_mask = y != -1
                        outlier_mask = ~inlier_mask
                        row["mean_weight_inlier"] = float(np.mean(weights[inlier_mask]))
                        row["mean_weight_outlier"] = float(np.mean(weights[outlier_mask])) if np.any(outlier_mask) else np.nan
                    row["status"] = "ok"
                except Exception as exc:  # Keep the complete run and log failures per method.
                    row["error"] = f"{type(exc).__name__}: {exc}"
                    row["traceback"] = traceback.format_exc(limit=4)
                row["runtime_sec"] = float(time.perf_counter() - start)
                writer.writerow(row)
                f.flush()
                print(f"    {method}: {row['status']} | ARI(inlier)={row.get('inlier_ari', np.nan)} | {row['runtime_sec']:.2f}s", flush=True)
                completed += 1

    run_meta["finished_utc"] = datetime.now(timezone.utc).isoformat()
    run_meta["completed_method_fits"] = completed
    run_meta["expected_method_fits"] = len(cases) * len(methods)
    run_meta["result_file"] = str(result_path)
    (output_dir / "run_metadata.json").write_text(json.dumps(run_meta, indent=2), encoding="utf-8")

    print("\nBenchmark finished.")
    print(f"Raw rows: {result_path}")
    print("Next: python experiments/analyze_results.py --input results/per_seed_results.csv --output-dir results")


if __name__ == "__main__":
    main()
