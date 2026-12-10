import numpy as np
from scipy.special import logit


def _kmeans_plusplus_missing(Y, K, rng):
    """initialisation k-means++ calculant les distances uniquement sur les coordonnées observées."""
    n, d = Y.shape
    obs = ~np.isnan(Y)
    centers = np.empty((K, d))

    col_means = np.nanmean(Y, axis=0)
    col_means = np.where(np.isnan(col_means), 0.0, col_means)

    first_idx = rng.integers(0, n)
    centers[0] = np.where(obs[first_idx], Y[first_idx], col_means)

    min_sq_dists = np.full(n, np.inf)
    for k in range(1, K):
        valid = obs & ~np.isnan(centers[k - 1])
        n_valid = np.maximum(valid.sum(axis=1), 1)
        diff = np.where(valid, Y - centers[k - 1], 0.0)
        sq_dists = np.sum(diff ** 2, axis=1) * (d / n_valid)
        min_sq_dists = np.minimum(min_sq_dists, sq_dists)

        total = np.sum(min_sq_dists)
        if total <= 0 or not np.isfinite(total):
            idx = rng.integers(0, n)
        else:
            probs = min_sq_dists / total
            idx = rng.choice(n, p=probs)
        centers[k] = np.where(obs[idx], Y[idx], col_means)

    return centers


def initialize_parameters(Y, C, K, rng, covariance_type="diag", mnar_model="MNARz"):
    """
    initialisation de pi^[0], mu^[0], sigma^[0] et psi^[0] (ligne 2 de l'algorithme 1).
    """
    n, d = Y.shape

    col_means = np.nanmean(Y, axis=0)
    col_means = np.where(np.isnan(col_means), 0.0, col_means)
    Y_init = np.where(np.isnan(Y), col_means, Y)

    pi = np.ones(K) / K
    mu = _kmeans_plusplus_missing(Y, K, rng) + rng.normal(0, 0.1, size=(K, d))

    if covariance_type == "diag":
        base_var = np.nanvar(Y, axis=0)
        base_var = np.where(np.isnan(base_var) | (base_var < 1e-2), 1.0, base_var)
        Sigma = np.array([np.diag(base_var.copy()) for _ in range(K)])
    else:
        base_cov = np.cov(Y_init, rowvar=False) + 1e-2 * np.eye(d)
        if base_cov.ndim == 0:
            base_cov = np.array([[float(base_cov)]])
        Sigma = np.array([base_cov.copy() for _ in range(K)])

    # initialisation douce de psi autour du taux de manque empirique
    if mnar_model == "MNARz":
        p_miss_emp = float(np.clip(C.mean(), 0.05, 0.95))
        alpha = logit(p_miss_emp) + rng.normal(0, 0.1, size=(K, 1))
        psi = np.repeat(alpha, d, axis=1)
    else:
        p_miss_emp = np.clip(C.mean(axis=0), 0.05, 0.95)
        psi = np.tile(logit(p_miss_emp), (K, 1)) + rng.normal(0, 0.1, size=(K, d))

    return pi, mu, Sigma, psi