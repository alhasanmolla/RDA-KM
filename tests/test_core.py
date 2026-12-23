import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.rda_km import RDAKMeans, robust_power_log_loss, robust_weight


def test_loss_continuity_and_weight_bounds():
    theta = 2.5
    eps = 1e-8
    left = robust_power_log_loss(np.array([theta - eps]), theta, 1.0)[0]
    right = robust_power_log_loss(np.array([theta + eps]), theta, 1.0)[0]
    assert abs(left - right) < 1e-6
    weights = robust_weight(np.array([0.0, theta, 3 * theta, 100 * theta]), theta, 1.0)
    assert np.all(weights > 0)
    assert np.all(weights <= 1)
    assert np.all(np.diff(weights) <= 1e-12)


def test_rda_km_fit_smoke():
    rng = np.random.default_rng(123)
    X = np.vstack([
        rng.normal(loc=(-3, 0), scale=0.6, size=(80, 2)),
        rng.normal(loc=(3, 0), scale=0.6, size=(80, 2)),
        rng.uniform(-8, 8, size=(20, 2)),
    ])
    model = RDAKMeans(n_clusters=2, random_state=7, inner_iters=2, max_hard_iters=30)
    model.fit(X)
    labels = model.predict(X)
    assert labels.shape == (len(X),)
    assert model.cluster_centers_.shape == (2, 2)
    assert np.isfinite(model.cluster_centers_).all()
    assert np.isfinite(model.sample_weights_).all()


def test_rda_km_outlier_downweighting():
    rng = np.random.default_rng(42)
    inliers = np.vstack([
        rng.normal(loc=(-4, 0), scale=0.5, size=(90, 2)),
        rng.normal(loc=(4, 0), scale=0.5, size=(90, 2)),
    ])
    outliers = rng.normal(loc=(0, 30), scale=2.0, size=(20, 2))
    X = np.vstack([inliers, outliers])
    model = RDAKMeans(n_clusters=2, random_state=42).fit(X)
    assert model.sample_weights_[:180].mean() > model.sample_weights_[180:].mean()
    assert model.predict(X[:5]).shape == (5,)
