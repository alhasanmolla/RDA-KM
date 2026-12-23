# Robust Deterministic Annealing K-Means (RDA-KM)

**Author:** Al Hasan Molla (Independent Researcher)

This repository contains the reference implementation, theoretical analysis, synthetic stress-test benchmark, real-world UCI evaluations, and conference manuscript for **Robust Deterministic Annealing K-Means (RDA-KM): Redescending Majorization-Minimization with 50%-Breakdown Adaptive Scaling**.

---

## Overview

Classical K-Means++ minimizes squared Euclidean distances, assigning unbounded influence to outliers and collapsing under heavy-tailed contamination. **RDA-KM** addresses this without requiring oracle knowledge of the contamination rate $\epsilon$:

1. **Redescending Generalized Power-Log Loss ($\rho_{\theta,\gamma}(s)$):** Matches quadratic loss inside the core scale $\theta$ and decays smoothly beyond $\theta$, yielding redescending influence $\psi(r) \to 0$ as $r \to \infty$ for $\gamma > 0.5$.
2. **Majorization–Minimization (MM) Reweighting:** Guarantees monotonic descent of the annealed free-energy surrogate and hard-assignment objective at fixed scale $\theta$.
3. **50%-Breakdown Adaptive Scale:** Caps the $q$-quantile distance estimate using a median + MAD bound so contamination below $50\%$ cannot inflate $\theta$.
4. **Localized Deterministic Annealing & Inlier-Guided Recovery:** Cools from a localized within-cluster temperature and restricts empty-cluster recovery to high-weight points ($w_i \ge 0.5$).

---

## Repository Structure

```text
RDA_KM/
├── config.json                         # Benchmark configuration (7 scenarios, 4 contamination levels, 10 seeds)
├── requirements.txt                    # Python dependencies
├── src/
│   ├── rda_km.py                       # RDAKMeans implementation and power-log loss/weight functions
│   ├── baselines.py                    # KMeans++ (1 & 10 restarts), GMM-diag, and oracle Trimmed K-Means
│   └── datasets.py                     # 7 synthetic stress-test dataset generators
├── experiments/
│   ├── run_benchmark.py                # 280-dataset synthetic stress-test runner
│   ├── analyze_results.py              # Paired statistical tests (bootstrap CI, sign-flip/Wilcoxon, Holm) & plots
│   ├── run_conference_studies.py       # Non-oracle robust baselines (Huber K-Means, Student-t EM) & 4 UCI datasets
│   └── run_extra_studies.py            # Additional UCI and hyperparameter sensitivity studies
├── tests/
│   └── test_core.py                    # Unit tests for loss continuity, weight bounds, and outlier downweighting
├── paper/
│   ├── rda_km_conference_paper.tex     # Publication-ready conference manuscript (LaTeX)
│   ├── rda_km_conference_paper.html    # Rendered HTML preview of the manuscript
│   └── academic_print.css              # Print stylesheet for HTML manuscript
├── results_full/                       # Generated 280-dataset benchmark CSVs, statistical tests, and figures
└── results_extra/                      # Generated UCI, Huber/Student-t, and sensitivity study CSVs
```

---

## Installation & Unit Tests

```bash
pip install -r requirements.txt
pytest -q
```

---

## Reproducing All Results

### 1. 280-Dataset Synthetic Stress-Test Benchmark & Statistical Analysis

Evaluates 7 scenarios (`overlap`, `unequal_size`, `anisotropic`, `high_dimensional`, `minority_cluster`, `heavy_tail_noise`, `structured_noise`) across contamination levels $\{0.0, 0.1, 0.2, 0.3\}$ and 10 seeds (`0–9`), comparing **RDA-KM**, **KMeans++ (1 restart)**, **KMeans++ (10 restarts)**, **GMM-diag**, and **Trimmed K-Means (oracle)**.

```bash
python experiments/run_benchmark.py --config config.json --output-dir results_full
python experiments/analyze_results.py --input results_full/per_seed_results.csv --output-dir results_full
```

Key outputs in `results_full/`:
- `per_seed_results.csv` — Raw per-seed metrics across all 1,400 method fits.
- `overall_summary.csv` & `scenario_summary.csv` & `summary.csv` — Aggregated mean/std tables.
- `paired_tests.csv` — Paired ARI differences vs. KMeans++ (10 restarts) with 95% percentile-bootstrap CIs, exact sign-flip / Wilcoxon $p$-values, and Holm-adjusted $p$-values.
- `ari_vs_contamination_*.png` & `runtime_by_method.png` — Figures.

### 2. Non-Oracle Robust Baselines & UCI Real-World Benchmarks

Compares **RDA-KM** against **Huber K-Means**, **Student-$t$ EM (diag)**, **KMeans++ (10 restarts)**, and **Trimmed K-Means (oracle)** on four standardized UCI datasets (`iris`, `wine`, `breast_cancer`, `digits`) under $t_2$ contamination, as well as `heavy_tail_noise` and `structured_noise`.

```bash
python experiments/run_conference_studies.py
```

### 3. Hyperparameter Sensitivity Study

Evaluates stability across $q \in \{0.6, 0.7, 0.8, 0.9\}$, $\gamma \in \{0.75, 1.0, 1.5, 2.0\}$, $\alpha \in \{0.75, 0.85, 0.92\}$, and $\kappa \in \{1.0, 1.5, 2.0, 2.5\}$.

```bash
python experiments/run_extra_studies.py
```
