from __future__ import annotations

import argparse
import itertools
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon



def _holm_adjust(p_values: list[float]) -> list[float]:
    """Holm step-down family-wise error correction."""
    p = np.asarray(p_values, dtype=float)
    m = len(p)
    if m == 0:
        return []
    order = np.argsort(p)
    adjusted_sorted = np.empty(m, dtype=float)
    running = 0.0
    for rank, idx in enumerate(order):
        candidate = min(1.0, (m - rank) * p[idx])
        running = max(running, candidate)
        adjusted_sorted[rank] = running
    adjusted = np.empty(m, dtype=float)
    for rank, idx in enumerate(order):
        adjusted[idx] = adjusted_sorted[rank]
    return adjusted.tolist()


def _paired_sign_flip_pvalue(diffs: np.ndarray) -> float:
    """Exact two-sided paired sign-flip test for small paired samples."""
    diffs = np.asarray(diffs, dtype=float)
    diffs = diffs[np.isfinite(diffs)]
    n = len(diffs)
    if n == 0 or np.allclose(diffs, 0.0):
        return 1.0
    if n > 18:
        try:
            return float(wilcoxon(diffs, zero_method="pratt", alternative="two-sided", method="auto").pvalue)
        except Exception:
            return float(wilcoxon(diffs, alternative="two-sided").pvalue)
    observed = abs(float(np.mean(diffs)))
    extreme = 0
    total = 2 ** n
    for signs in itertools.product((-1.0, 1.0), repeat=n):
        permuted = abs(float(np.mean(diffs * np.asarray(signs))))
        if permuted >= observed - 1e-12:
            extreme += 1
    return float(extreme / total)


def _bootstrap_ci(diffs: np.ndarray, n_boot: int, confidence: float, seed: int) -> tuple[float, float]:
    diffs = np.asarray(diffs, dtype=float)
    diffs = diffs[np.isfinite(diffs)]
    if len(diffs) == 0:
        return np.nan, np.nan
    if len(diffs) == 1:
        return float(diffs[0]), float(diffs[0])
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(diffs), size=(n_boot, len(diffs)))
    means = diffs[idx].mean(axis=1)
    tail = (1.0 - confidence) / 2.0
    lo, hi = np.quantile(means, [tail, 1.0 - tail])
    return float(lo), float(hi)


def _aggregate(df: pd.DataFrame, keys: list[str]) -> pd.DataFrame:
    metrics = [
        "inlier_ari", "inlier_nmi", "full_ari", "full_nmi", "center_rmse",
        "runtime_sec", "mean_weight_inlier", "mean_weight_outlier", "trimmed_count",
    ]
    existing = [m for m in metrics if m in df.columns]
    grouped = df.groupby(keys, dropna=False)[existing].agg(["mean", "std", "count"])
    grouped.columns = [f"{metric}_{stat}" for metric, stat in grouped.columns]
    return grouped.reset_index()


def _paired_tests(df: pd.DataFrame, reference: str, n_boot: int, confidence: float) -> pd.DataFrame:
    ok = df[df["status"] == "ok"].copy()
    rows = []
    scenarios = sorted(ok["scenario"].unique())
    levels = sorted(ok["requested_contamination"].unique())
    methods = [m for m in sorted(ok["method"].unique()) if m != reference]

    for method in methods:
        for scenario in scenarios:
            for cont in levels:
                sub = ok[(ok["scenario"] == scenario) & (ok["requested_contamination"] == cont)]
                pivot = sub.pivot_table(index="seed", columns="method", values="inlier_ari", aggfunc="mean")
                if method not in pivot.columns or reference not in pivot.columns:
                    continue
                paired = pivot[[method, reference]].dropna()
                diffs = (paired[method] - paired[reference]).to_numpy(dtype=float)
                if len(diffs) == 0:
                    continue
                pval = _paired_sign_flip_pvalue(diffs)
                ci_low, ci_high = _bootstrap_ci(diffs, n_boot, confidence, seed=20261217 + len(rows))
                rows.append({
                    "comparison": f"{method} - {reference}",
                    "method": method,
                    "reference": reference,
                    "scenario": scenario,
                    "requested_contamination": float(cont),
                    "n_pairs": int(len(diffs)),
                    "mean_ari_difference": float(np.mean(diffs)),
                    "median_ari_difference": float(np.median(diffs)),
                    "ci95_low": ci_low,
                    "ci95_high": ci_high,
                    "wins": int(np.sum(diffs > 1e-12)),
                    "ties": int(np.sum(np.abs(diffs) <= 1e-12)),
                    "losses": int(np.sum(diffs < -1e-12)),
                    "p_value": pval,
                })

        # Overall paired comparison across all paired dataset-seed combinations.
        pivot = ok.pivot_table(index=["scenario", "requested_contamination", "seed"],
                               columns="method", values="inlier_ari", aggfunc="mean")
        if method in pivot.columns and reference in pivot.columns:
            paired = pivot[[method, reference]].dropna()
            diffs = (paired[method] - paired[reference]).to_numpy(dtype=float)
            if len(diffs):
                pval = _paired_sign_flip_pvalue(diffs)
                ci_low, ci_high = _bootstrap_ci(diffs, n_boot, confidence, seed=20261217 + len(rows))
                rows.append({
                    "comparison": f"{method} - {reference}",
                    "method": method,
                    "reference": reference,
                    "scenario": "ALL_SCENARIOS",
                    "requested_contamination": np.nan,
                    "n_pairs": int(len(diffs)),
                    "mean_ari_difference": float(np.mean(diffs)),
                    "median_ari_difference": float(np.median(diffs)),
                    "ci95_low": ci_low,
                    "ci95_high": ci_high,
                    "wins": int(np.sum(diffs > 1e-12)),
                    "ties": int(np.sum(np.abs(diffs) <= 1e-12)),
                    "losses": int(np.sum(diffs < -1e-12)),
                    "p_value": pval,
                })

    out = pd.DataFrame(rows)
    if not out.empty:
        # Correct all method × condition hypotheses together; overall rows are
        # reported separately and are not included in the correction family.
        mask = out["scenario"] != "ALL_SCENARIOS"
        out["p_holm"] = np.nan
        out.loc[mask, "p_holm"] = _holm_adjust(out.loc[mask, "p_value"].tolist())
        overall = out[~mask]
        if not overall.empty:
            out.loc[~mask, "p_holm"] = _holm_adjust(overall["p_value"].tolist())
    return out


def _make_plots(df: pd.DataFrame, outdir: Path) -> None:
    ok = df[df["status"] == "ok"].copy()
    if ok.empty:
        return
    for scenario in sorted(ok["scenario"].unique()):
        sub = ok[ok["scenario"] == scenario]
        fig, ax = plt.subplots(figsize=(8.5, 5.2))
        for method in sorted(sub["method"].unique()):
            m = sub[sub["method"] == method].groupby("requested_contamination")["inlier_ari"].mean().sort_index()
            ax.plot(m.index, m.values, marker="o", linewidth=1.8, label=method)
        ax.set_title(f"Inlier ARI vs contamination — {scenario}")
        ax.set_xlabel("Requested contamination fraction")
        ax.set_ylabel("Mean inlier ARI")
        ax.set_ylim(-0.05, 1.05)
        ax.grid(True, alpha=0.25)
        ax.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(outdir / f"ari_vs_contamination_{scenario}.png", dpi=160)
        plt.close(fig)

    runtime = ok.groupby("method")["runtime_sec"].median().sort_values()
    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    runtime.plot(kind="bar", ax=ax)
    ax.set_title("Median runtime by method")
    ax.set_xlabel("")
    ax.set_ylabel("Median runtime (seconds)")
    ax.tick_params(axis="x", rotation=20)
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(outdir / "runtime_by_method.png", dpi=160)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze RDA-KM stress-test outputs")
    parser.add_argument("--input", type=Path, default=Path("results/per_seed_results.csv"))
    parser.add_argument("--output-dir", type=Path, default=Path("results"))
    args = parser.parse_args()

    input_path = args.input.resolve()
    outdir = args.output_dir.resolve()
    outdir.mkdir(parents=True, exist_ok=True)
    if not input_path.exists():
        raise FileNotFoundError(f"Could not find {input_path}. Run the benchmark first.")

    df = pd.read_csv(input_path)
    if "status" not in df.columns:
        raise ValueError("CSV does not contain a 'status' field")
    ok = df[df["status"] == "ok"].copy()
    if ok.empty:
        raise RuntimeError("No successful method runs found. Check the error column in per_seed_results.csv")

    summary = _aggregate(ok, ["scenario", "requested_contamination", "method"])
    summary.to_csv(outdir / "summary.csv", index=False)

    scenario_summary = _aggregate(ok, ["scenario", "method"])
    scenario_summary.to_csv(outdir / "scenario_summary.csv", index=False)

    overall_summary = _aggregate(ok, ["method"])
    overall_summary.to_csv(outdir / "overall_summary.csv", index=False)

    with (outdir / "config_used.json").open("r", encoding="utf-8") as f:
        cfg = json.load(f)
    analysis_cfg = cfg.get("analysis", {})
    n_boot = int(analysis_cfg.get("bootstrap_replicates", 10000))
    confidence = float(analysis_cfg.get("confidence_level", 0.95))
    reference = analysis_cfg.get("reference_method", "KMeans++ (10 restarts)")
    tests = _paired_tests(ok, reference, n_boot, confidence)
    tests.to_csv(outdir / "paired_tests.csv", index=False)

    _make_plots(ok, outdir)

    n_failed = int((df["status"] != "ok").sum())
    note_lines = [
        "RDA-KM STRESS-TEST ANALYSIS NOTES",
        "================================",
        f"Successful method fits: {len(ok)}",
        f"Failed method fits: {n_failed}",
        f"Paired-test reference: {reference}",
        "Primary metric: inlier_ari (outliers excluded from clustering-quality calculation).",
        "Secondary metrics: inlier_nmi, full-data ARI/NMI, centroid RMSE and runtime.",
        "Trimmed K-Means is oracle-informed: it is given the true synthetic contamination fraction.",
        "RDA-KM does not explicitly reject points; its sample weights are influence weights, not outlier labels.",
        "The exact sign-flip paired test is used for small seed groups; larger pooled comparisons use Wilcoxon.",
        "Holm correction is applied across all method × scenario × contamination paired tests (pooled overall rows are adjusted separately).",
        "Synthetic results are controlled stress-test evidence, not proof of real-world superiority.",
        "Do not claim a benchmark win unless effect sizes, confidence intervals, corrected p-values and runtime all support it.",
    ]
    (outdir / "analysis_notes.txt").write_text("\n".join(note_lines), encoding="utf-8")

    print("Analysis complete.")
    print(f"Summary: {outdir / 'summary.csv'}")
    print(f"Paired tests: {outdir / 'paired_tests.csv'}")
    print(f"Plots and notes: {outdir}")
    print("\nMain comparison rows (ALL_SCENARIOS):")
    if not tests.empty:
        cols = ["comparison", "n_pairs", "mean_ari_difference", "ci95_low", "ci95_high", "p_value", "p_holm"]
        print(tests[tests["scenario"] == "ALL_SCENARIOS"][cols].to_string(index=False))


if __name__ == "__main__":
    main()
