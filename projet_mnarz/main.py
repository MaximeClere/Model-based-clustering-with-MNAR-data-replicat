from pathlib import Path
import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.metrics import adjusted_rand_score

from mnarz_gmm import fit_mnarz_multistart


def main(data_dir: str = "."):
    base_path = Path(data_dir)
    print("Recherche des CSV dans :", base_path.resolve())

    datasets = [
        "synthetic_data_MCAR",
        "synthetic_data_MNARzj",
        "synthetic_data_MNARykzj",
        "synthetic_data_MNARyz",
        "synthetic_data_MNARy",
    ]

    results_ari = {}

    for name in datasets:
        csv_path = base_path / f"{name}.csv"
        df = pd.read_csv(csv_path, sep=None, engine="python")

        # extraction des vraies classes et sélection dynamique des variables y1..yd
        z_true = df["Z"].to_numpy()
        y_cols = [col for col in df.columns if col.startswith("Y")]
        Y = df[y_cols].to_numpy(dtype=float)
        K = int(df["Z"].nunique())

        # estimation par em sous mnar_z avec covariance diagonale
        res = fit_mnarz_multistart(
            Y,
            K=K,
            n_init=30,
            r_max=500,
            covariance_type="diag",
            mnar_model="MNARz",
        )

        ari = adjusted_rand_score(z_true, res["labels"])
        results_ari[name] = ari

        # vérifications par fichier
        diffs = np.diff(res["loglik_history"])
        print(f"=== {name} ===")
        print(f"ARI (qualité du clustering) : {ari:.4f}")
        print(f"Log-vraisemblance observée monotone croissante ? {np.all(diffs >= -1e-9)}")
        print(f"BIC : {res['bic']:.2f} | ICL : {res['icl']:.2f}")
        print("Taux de manque estimés rho(psi_k) :\n", np.round(expit(res["psi"]), 3))
        print()

    # récapitulatif des ari
    print("=== Récapitulatif des ARI ===")
    for name, ari in results_ari.items():
        print(f"{name:<25} : {ari:.4f}")


if __name__ == "__main__":
    # passer le chemin du dossier contenant les csv si différent du répertoire courant
    main(data_dir="data")