"""Robust Deterministic Annealing K-Means (RDA-KM).

Implements RDA-KM with a redescending generalized power-log loss,
Majorization-Minimization (MM) reweighting, 50%-breakdown median+MAD
adaptive scaling, and localized deterministic annealing.
"""
from __future__ import annotations

import numpy as np


def robust_power_log_loss(squared_distance: np.ndarray, theta: float, gamma: float) -> np.ndarray:
    """Generalized power-log loss rho_{theta,gamma}(s)."""
    if theta <= 0:
        raise ValueError("theta must be positive")
    if gamma <= 0.5:
        raise ValueError("gamma must be > 0.5 for a redescending score")

    s = np.maximum(np.asarray(squared_distance, dtype=float), 0.0)
    out = s.copy()
    mask = s > theta
    ratio = np.maximum(s[mask] / theta, 1.0)
    if abs(gamma - 1.0) < 1e-10:
        out[mask] = theta * (1.0 + np.log(ratio))
    else:
        out[mask] = theta + (theta / (1.0 - gamma)) * (np.power(ratio, 1.0 - gamma) - 1.0)
    return out


def robust_weight(squared_distance: np.ndarray, theta: float, gamma: float) -> np.ndarray:
    """Derivative rho'(s), used as the MM reweighting coefficient."""
    s = np.maximum(np.asarray(squared_distance, dtype=float), 0.0)
    w = np.ones_like(s)
    mask = s > theta
    w[mask] = np.power(s[mask] / theta, -gamma)
    return w


def _squared_distances(X: np.ndarray, centers: np.ndarray) -> np.ndarray:
    # Numerical-stable equivalent of ||x-c||^2 using the Gram identity.
    x2 = np.sum(X * X, axis=1, keepdims=True)
    c2 = np.sum(centers * centers, axis=1)[None, :]
    d2 = x2 + c2 - 2.0 * (X @ centers.T)
    return np.maximum(d2, 0.0)


def _kmeans_plus_plus(X: np.ndarray, n_clusters: int, rng: np.random.Generator) -> np.ndarray:
    n = X.shape[0]
    if n < n_clusters:
        raise ValueError("n_samples must be >= n_clusters")
    centers = np.empty((n_clusters, X.shape[1]), dtype=float)
    first = int(rng.integers(n))
    centers[0] = X[first]
    closest_d2 = np.sum((X - centers[0]) ** 2, axis=1)
    chosen = {first}

    for k in range(1, n_clusters):
        total = float(closest_d2.sum())
        if not np.isfinite(total) or total <= 1e-15:
            candidates = np.array([i for i in range(n) if i not in chosen], dtype=int)
            idx = int(rng.choice(candidates)) if candidates.size else int(rng.integers(n))
        else:
            probs = closest_d2 / total
            idx = int(rng.choice(n, p=probs))
            if idx in chosen:
                # Avoid duplicate seeds where possible.
                candidates = np.array([i for i in range(n) if i not in chosen], dtype=int)
                if candidates.size:
                    idx = int(rng.choice(candidates))
        centers[k] = X[idx]
        chosen.add(idx)
        new_d2 = np.sum((X - centers[k]) ** 2, axis=1)
        closest_d2 = np.minimum(closest_d2, new_d2)
    return centers


class RDAKMeans:
    """Robust deterministic-annealing K-Means.

    Parameters
    ----------
    n_clusters: number of clusters.
    q: quantile used to estimate the initial robust distance scale.
    gamma: power-log tail parameter (> 0.5).
    alpha: geometric cooling factor in (0, 1).
    kappa: multiplier applied to the q-quantile to obtain theta.
    inner_iters: MM updates at each temperature.
    max_hard_iters: final hard-assignment refinement limit.
    random_state: random seed.
    tol: centroid movement tolerance.
    """
    def __init__(
        self,
        n_clusters: int = 4,
        q: float = 0.8,
        gamma: float = 1.0,
        alpha: float = 0.85,
        kappa: float = 1.5,
        inner_iters: int = 3,
        max_hard_iters: int = 100,
        n_init: int = 10,
        random_state: int | None = None,
        tol: float = 1e-5,
    ) -> None:
        if n_clusters < 1:
            raise ValueError("n_clusters must be >= 1")
        if not 0.0 < q < 1.0:
            raise ValueError("q must be in (0, 1)")
        if gamma <= 0.5:
            raise ValueError("gamma must be > 0.5")
        if not 0.0 < alpha < 1.0:
            raise ValueError("alpha must be in (0, 1)")
        if kappa <= 0 or inner_iters < 1 or max_hard_iters < 1 or n_init < 1:
            raise ValueError("kappa, inner_iters, max_hard_iters and n_init must be positive")
        self.n_clusters = int(n_clusters)
        self.q = float(q)
        self.gamma = float(gamma)
        self.alpha = float(alpha)
        self.kappa = float(kappa)
        self.inner_iters = int(inner_iters)
        self.max_hard_iters = int(max_hard_iters)
        self.n_init = int(n_init)
        self.random_state = random_state
        self.tol = float(tol)

    def fit(self, X: np.ndarray) -> "RDAKMeans":
        X = np.asarray(X, dtype=float)
        if X.ndim != 2 or not np.isfinite(X).all():
            raise ValueError("X must be a finite 2D array")
        if X.shape[0] < self.n_clusters:
            raise ValueError("n_samples must be >= n_clusters")

        rng = np.random.default_rng(self.random_state)

        def _robust_theta(nearest_sq: np.ndarray) -> float:
            med = float(np.median(nearest_sq))
            mad = float(np.median(np.abs(nearest_sq - med)))
            # Cap the q-quantile using a 50%-breakdown median+MAD bound so heavy
            # high-dimensional contamination cannot inflate theta.
            q_est = float(np.quantile(nearest_sq, self.q))
            mad_bound = med + 2.0 * 1.4826 * mad
            return max(self.kappa * min(q_est, max(mad_bound, 2.0 * med)), 1e-10)

        def _recover_empty_center(nearest_sq: np.ndarray, weights: np.ndarray) -> np.ndarray:
            inlier_candidates = np.where(weights >= 0.5)[0]
            if inlier_candidates.size > 0:
                idx = int(inlier_candidates[np.argmax(nearest_sq[inlier_candidates])])
            else:
                idx = int(np.argmax(weights * nearest_sq))
            return X[idx]

        # Select the best K-Means++ initialization under the robust power-log objective.
        best_centers = None
        best_obj = np.inf
        best_nearest = None
        for _ in range(self.n_init):
            cand = _kmeans_plus_plus(X, self.n_clusters, rng)
            cand_d2 = _squared_distances(X, cand)
            cand_nearest = np.min(cand_d2, axis=1)
            cand_theta = _robust_theta(cand_nearest)
            cand_obj = float(np.sum(robust_power_log_loss(cand_nearest, cand_theta, self.gamma)))
            if cand_obj < best_obj:
                best_obj = cand_obj
                best_centers = cand
                best_nearest = cand_nearest

        centers = best_centers
        nearest_initial = best_nearest
        theta = _robust_theta(nearest_initial)

        # Cool geometrically from a localized within-cluster scale so soft
        # assignments refine boundaries without merging minority clusters.
        med_init = float(np.median(nearest_initial))
        tau = max(min(0.05 * med_init, 0.05 * theta), 1e-10)
        tau_min = max(tau * 0.05, 1e-10)
        temperatures = []
        while tau > tau_min:
            temperatures.append(tau)
            tau *= self.alpha
        temperatures.append(tau_min)

        total_updates = 0
        for tau in temperatures:
            for _ in range(self.inner_iters):
                d2 = _squared_distances(X, centers)
                nearest_d2_soft = np.min(d2, axis=1)
                theta = _robust_theta(nearest_d2_soft)
                losses = robust_power_log_loss(d2, theta, self.gamma)
                logits = -losses / max(tau, 1e-12)
                logits -= np.max(logits, axis=1, keepdims=True)
                exp_logits = np.exp(np.clip(logits, -700.0, 0.0))
                responsibilities = exp_logits / np.maximum(exp_logits.sum(axis=1, keepdims=True), 1e-300)
                weights_mat = robust_weight(d2, theta, self.gamma)
                coeff = responsibilities * weights_mat
                denom = coeff.sum(axis=0)

                nearest_weights_soft = robust_weight(nearest_d2_soft, theta, self.gamma)
                new_centers = centers.copy()
                for k in range(self.n_clusters):
                    if denom[k] > 1e-12:
                        new_centers[k] = (coeff[:, k, None] * X).sum(axis=0) / denom[k]
                    else:
                        new_centers[k] = _recover_empty_center(nearest_d2_soft, nearest_weights_soft)

                shift = float(np.linalg.norm(new_centers - centers))
                centers = new_centers
                total_updates += 1
                if shift <= self.tol * (1.0 + float(np.linalg.norm(centers))):
                    break

        # Final hard-assignment MM refinement.
        hard_iters = 0
        for hard_iters in range(1, self.max_hard_iters + 1):
            d2 = _squared_distances(X, centers)
            nearest_d2_pre = np.min(d2, axis=1)
            theta = _robust_theta(nearest_d2_pre)
            losses = robust_power_log_loss(d2, theta, self.gamma)
            labels = np.argmin(losses, axis=1)
            nearest_d2 = d2[np.arange(X.shape[0]), labels]
            weights = robust_weight(nearest_d2, theta, self.gamma)
            new_centers = centers.copy()

            for k in range(self.n_clusters):
                mask = labels == k
                if np.any(mask):
                    wk = weights[mask]
                    denom = float(wk.sum())
                    if denom > 1e-12:
                        new_centers[k] = (wk[:, None] * X[mask]).sum(axis=0) / denom
                    else:
                        new_centers[k] = _recover_empty_center(nearest_d2, weights)
                else:
                    new_centers[k] = _recover_empty_center(nearest_d2, weights)

            shift = float(np.linalg.norm(new_centers - centers))
            centers = new_centers
            if shift <= self.tol * (1.0 + float(np.linalg.norm(centers))):
                break

        final_d2 = _squared_distances(X, centers)
        final_losses = robust_power_log_loss(final_d2, theta, self.gamma)
        final_labels = np.argmin(final_losses, axis=1)
        final_nearest_d2 = final_d2[np.arange(X.shape[0]), final_labels]

        self.cluster_centers_ = centers
        self.labels_ = final_labels
        self.theta_ = theta
        self.sample_weights_ = robust_weight(final_nearest_d2, theta, self.gamma)
        self.n_iter_ = total_updates + hard_iters
        self.n_temperature_levels_ = len(temperatures)
        self.temperature_schedule_ = np.asarray(temperatures, dtype=float)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        if not hasattr(self, "cluster_centers_"):
            raise RuntimeError("Call fit before predict")
        X = np.asarray(X, dtype=float)
        d2 = _squared_distances(X, self.cluster_centers_)
        losses = robust_power_log_loss(d2, self.theta_, self.gamma)
        return np.argmin(losses, axis=1)
