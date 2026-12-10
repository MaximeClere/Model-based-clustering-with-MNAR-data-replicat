import numpy as np
from scipy.optimize import minimize
from scipy.special import expit


def fit_glm_binomial_additive_C13(C, t_ik):
    """
    résout l'équation (c13) dans le cas où le modèle logistique est additif
        logit p(c_ij = 1 | z_ik = 1) = alpha_k + beta_j
    en construisant explicitement la matrice empilée h^{mnarz} de taille (n*d, k + d - 1)
    avec les poids a priori t_ik.
    """
    n, d = C.shape
    K = t_ik.shape[1]

    # vecteur cible c = (c_.1, ..., c_.d) de taille (n * d,)
    c_vec = C.T.reshape(-1)
    # poids empilés pour chaque variable j = 1..d, répétés k fois -> taille (n * d, k)
    weights_mat = np.tile(t_ik, (d, 1))

    # matrice de design h^{mnarz} indicateurs de cluster (k) + indicateurs de variable (d - 1)
    # pour chaque (j, i, k), la probabilité dépend de alpha_k + beta_j (avec beta_0 = 0 pour identifiabilité)
    def neg_weighted_loglik(params):
        alpha = params[:K]  # effets cluster (k,)
        beta = np.concatenate([[0.0], params[K:]])  # effets variable (d,)
        # matrice (k, d) des logits psi_kj = alpha_k + beta_j
        eta = alpha[:, None] + beta[None, :]
        p = expit(eta)
        eps = 1e-12
        p = np.clip(p, eps, 1 - eps)
        # log-vraisemblance pondérée sum_{i,j,k} t_ik * [c_ij log(p_kj) + (1 - c_ij) log(1 - p_kj)]
        # on regroupe par (k, j) grâce aux statistiques suffisantes
        N_k = t_ik.sum(axis=0)[:, None]  # (k, 1)
        S_kj = t_ik.T @ C  # (k, d) = sum_i t_ik * c_ij
        ll = np.sum(S_kj * np.log(p) + (N_k - S_kj) * np.log(1 - p))
        return -ll

    x0 = np.zeros(K + d - 1)
    res = minimize(neg_weighted_loglik, x0, method="BFGS")
    alpha_hat = res.x[:K]
    beta_hat = np.concatenate([[0.0], res.x[K:]])
    psi_hat = alpha_hat[:, None] + beta_hat[None, :]  # (k, d)
    return psi_hat