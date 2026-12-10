import numpy as np
from scipy.special import expit, logit, logsumexp
from scipy.stats import multivariate_normal

from .initialization import initialize_parameters
from .missing_model import fit_glm_binomial_additive_C13


def em_mnarz_single_run(
    Y,
    K,
    r_max=500,
    tol=1e-8,
    covariance_type="diag",
    mnar_model="MNARz",
    seed=42,
):
    """
    algorithme 1 em algorithm for gaussian mixture and mnarz model (sportisse et al., 2024).

    paramètres
    ----------
    covariance_type {"diag", "full"}
        - "diag" (défaut) indépendance conditionnelle sachant le cluster (eq. 9 & annexe c.1).
        - "full" matrices de covariance pleines.
    mnar_model {"mnarz", "mnarzj", "mnarz_additive"}
        - "mnarz" (défaut) un paramètre alpha_k par cluster (eq. 3 & algorithme 1).
        - "mnarzj" un paramètre psi_kj par couple (cluster, variable) (eq. c.15).
        - "mnarz_additive" modèle additif alpha_k + beta_j (eq. c13).
    """
    rng = np.random.default_rng(seed)
    n, d = Y.shape

    C = np.isnan(Y).astype(float)
    obs_mask = C == 0
    obs_idx_list = [np.where(C[i] == 0)[0] for i in range(n)]
    mis_idx_list = [np.where(C[i] == 1)[0] for i in range(n)]

    pi, mu, Sigma, psi = initialize_parameters(
        Y, C, K, rng, covariance_type=covariance_type, mnar_model=mnar_model
    )

    loglik_history = []

    for r in range(1, r_max + 1):
        # e-step
        y_tilde = np.zeros((n, K, d))
        Sigma_tilde = np.zeros((n, K, d, d))
        log_t_unnorm = np.zeros((n, K))

        if covariance_type == "diag":
            # version vectorisée rapide sous indépendance conditionnelle (annexe c.1, p. 16)
            vars_kd = np.array([np.diag(Sigma[k]) for k in range(K)])  # (k, d)
            Y_clean = np.where(obs_mask, Y, 0.0)

            for k in range(K):
                y_tilde[:, k, :] = np.where(obs_mask, Y_clean, mu[k][None, :])
                Sigma_tilde[:, k, :, :] = np.einsum(
                    "ij,jl->ijl", C, np.diag(vars_kd[k])
                )

                log_pi_k = np.log(np.maximum(pi[k], 1e-300))
                sq_err = np.where(
                    obs_mask,
                    np.log(2.0 * np.pi * vars_kd[k][None, :])
                    + ((Y_clean - mu[k][None, :]) ** 2) / vars_kd[k][None, :],
                    0.0,
                )
                log_phi_obs = -0.5 * np.sum(sq_err, axis=1)

                p_miss_k = np.clip(expit(psi[k]), 1e-12, 1.0 - 1e-12)
                log_miss_k = np.sum(
                    C * np.log(p_miss_k)[None, :]
                    + (1.0 - C) * np.log(1.0 - p_miss_k)[None, :],
                    axis=1,
                )
                log_t_unnorm[:, k] = log_pi_k + log_phi_obs + log_miss_k
        else:
            for i in range(n):
                obs = obs_idx_list[i]
                mis = mis_idx_list[i]
                n_obs, n_mis = len(obs), len(mis)
                y_i_obs = Y[i, obs]

                for k in range(K):
                    mu_k, Sigma_k = mu[k], Sigma[k]
                    mu_obs, mu_mis = mu_k[obs], mu_k[mis]
                    Sigma_obs_obs = Sigma_k[np.ix_(obs, obs)]
                    Sigma_mis_obs = Sigma_k[np.ix_(mis, obs)]
                    Sigma_obs_mis = Sigma_k[np.ix_(obs, mis)]
                    Sigma_mis_mis = Sigma_k[np.ix_(mis, mis)]

                    if n_mis > 0 and n_obs > 0:
                        inv_Sigma_obs = np.linalg.inv(Sigma_obs_obs)
                        mu_tilde_mis = mu_mis + Sigma_mis_obs @ inv_Sigma_obs @ (y_i_obs - mu_obs)
                        Sigma_tilde_mis = Sigma_mis_mis - Sigma_mis_obs @ inv_Sigma_obs @ Sigma_obs_mis
                    elif n_mis > 0:
                        mu_tilde_mis = mu_mis.copy()
                        Sigma_tilde_mis = Sigma_mis_mis.copy()
                    else:
                        mu_tilde_mis = np.array([])
                        Sigma_tilde_mis = np.zeros((0, 0))

                    y_tilde[i, k, obs] = y_i_obs
                    if n_mis > 0:
                        y_tilde[i, k, mis] = mu_tilde_mis
                        Sigma_tilde[i, k][np.ix_(mis, mis)] = Sigma_tilde_mis

                    log_pi_k = np.log(np.maximum(pi[k], 1e-300))
                    if n_obs > 0:
                        log_phi_obs = multivariate_normal.logpdf(
                            y_i_obs, mean=mu_obs, cov=Sigma_obs_obs, allow_singular=True
                        )
                    else:
                        log_phi_obs = 0.0

                    p_miss_k = np.clip(expit(psi[k]), 1e-12, 1.0 - 1e-12)
                    log_miss_k = np.sum(
                        C[i] * np.log(p_miss_k) + (1.0 - C[i]) * np.log(1.0 - p_miss_k)
                    )
                    log_t_unnorm[i, k] = log_pi_k + log_phi_obs + log_miss_k

        log_norm_i = logsumexp(log_t_unnorm, axis=1, keepdims=True)
        t_ik = np.exp(log_t_unnorm - log_norm_i)
        obs_loglik = float(np.sum(log_norm_i))
        loglik_history.append(obs_loglik)

        # m-step
        for k in range(K):
            N_k = np.maximum(np.sum(t_ik[:, k]), 1e-12)
            pi[k] = N_k / n
            mu[k] = np.sum(t_ik[:, k][:, None] * y_tilde[:, k, :], axis=0) / N_k

            diff = y_tilde[:, k, :] - mu[k]
            if covariance_type == "diag":
                diag_tilde = np.diagonal(Sigma_tilde[:, k], axis1=1, axis2=2)  # (n, d)
                var_k = (
                    np.sum(t_ik[:, k][:, None] * (diff ** 2 + diag_tilde), axis=0) / N_k
                    + 1e-6
                )
                Sigma[k] = np.diag(var_k)
            else:
                weighted_outer = np.einsum("i,ij,il->jl", t_ik[:, k], diff, diff)
                weighted_Sigma_tilde = np.einsum("i,ijl->jl", t_ik[:, k], Sigma_tilde[:, k])
                Sigma[k] = (weighted_outer + weighted_Sigma_tilde) / N_k + 1e-6 * np.eye(d)

            if mnar_model == "MNARz":
                # eq. (3) taux de manque scalaire alpha_k partagé par toutes les variables j
                p_hat_k = np.sum(t_ik[:, k][:, None] * C) / (d * N_k)
                p_hat_k = float(np.clip(p_hat_k, 1e-6, 1.0 - 1e-6))
                psi[k, :] = logit(p_hat_k)
            elif mnar_model == "MNARzj":
                p_hat_kj = np.sum(t_ik[:, k][:, None] * C, axis=0) / N_k
                p_hat_kj = np.clip(p_hat_kj, 1e-6, 1.0 - 1e-6)
                psi[k, :] = logit(p_hat_kj)

        if mnar_model == "MNARz_additive":
            psi = fit_glm_binomial_additive_C13(C, t_ik)

        if r > 1 and abs(loglik_history[-1] - loglik_history[-2]) < tol:
            break

    # critères bic et icl (éq. 8, p. 6)
    nu_gmm = (K - 1) + 2 * K * d if covariance_type == "diag" else (K - 1) + K * d + K * (d * (d + 1) // 2)
    nu_mnar = K if mnar_model == "MNARz" else ((K + d - 1) if mnar_model == "MNARz_additive" else (K * d))
    nu = nu_gmm + nu_mnar

    bic = -2.0 * obs_loglik + nu * np.log(n)
    labels = np.argmax(t_ik, axis=1)
    z_map = np.eye(K)[labels]
    entropy_term = np.sum(z_map * np.log(np.maximum(t_ik, 1e-300)))
    icl = obs_loglik - 0.5 * nu * np.log(n) + entropy_term

    return {
        "pi": pi,
        "mu": mu,
        "Sigma": Sigma,
        "psi": psi,
        "t_ik": t_ik,
        "labels": labels,
        "loglik_history": loglik_history,
        "obs_loglik": obs_loglik,
        "bic": bic,
        "icl": icl,
    }


def fit_mnarz_multistart(
    Y,
    K,
    n_init=30,
    r_max=500,
    covariance_type="diag",
    mnar_model="MNARz",
):
    """
    stratégie small-em 30 départs courts (25 itérations) puis convergence complète
    des 5 meilleurs candidats.
    """
    candidates = []
    for s in range(n_init):
        res = em_mnarz_single_run(
            Y,
            K=K,
            r_max=25,
            tol=1e-6,
            covariance_type=covariance_type,
            mnar_model=mnar_model,
            seed=s,
        )
        candidates.append((res["obs_loglik"], s))

    candidates.sort(key=lambda x: x[0], reverse=True)
    best_res = None
    for _, best_seed in candidates[:5]:
        res = em_mnarz_single_run(
            Y,
            K=K,
            r_max=r_max,
            tol=1e-8,
            covariance_type=covariance_type,
            mnar_model=mnar_model,
            seed=best_seed,
        )
        if best_res is None or res["obs_loglik"] > best_res["obs_loglik"]:
            best_res = res

    return best_res