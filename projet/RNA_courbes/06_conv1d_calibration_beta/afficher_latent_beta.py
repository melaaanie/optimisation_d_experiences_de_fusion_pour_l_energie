# 06_conv1d_calibration_beta/afficher_latent_beta.py
#
# Espace latent du CVAE Conv1D pour chaque β de la calibration (modèles déjà entraînés dans
# resultats/beta_*/cvae_laser.weights.h5, rien n'est réentraîné). Les 2100 profils des familles
# de test passent dans l'encodeur, puis, pour chaque β :
#   - ACP du latent (z moyen) par diagonalisation de la matrice de covariance, comme dans
#     04_conv1d_beta_constant/afficher_latent.py ;
#   - importance de chaque dimension = part de la variance du latent qu'elle porte ;
#   - recherche de clusters : k-means sur les axes de l'ACP qui portent 95 % de la variance,
#     pour k = 2 à 6, jugé par le score de silhouette. On compare au même calcul sur un nuage
#     gaussien de même covariance (qui n'a aucun cluster) : si les deux scores sont proches,
#     les « clusters » trouvés par le k-means ne sont qu'un découpage arbitraire d'un nuage continu.
#
# Figures (dans resultats/) :
#   latent_acp_par_beta.png       ACP (couleur : écart moyen modifié − original) et importance des dims
#   latent_clusters_par_beta.png  densité des points dans le plan de l'ACP et score de silhouette
#   latent_parametres.png         ACP pour β = 1e-4, colorée par les paramètres des modifications
#
# Lancement : python 06_conv1d_calibration_beta/afficher_latent_beta.py

import importlib.util
import os

import numpy as np
import matplotlib.pyplot as plt
from scipy.cluster.vq import kmeans2

_DOSSIER = os.path.dirname(os.path.abspath(__file__))

# On reprend le réseau et le chargement des données du script de calibration
_spec = importlib.util.spec_from_file_location(
    "calibration", os.path.join(_DOSSIER, "calibration_beta_conv1d.py"))
g = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(g)

FICHIER_ACP = os.path.join(g.DOSSIER_SORTIE, "latent_acp_par_beta.png")
FICHIER_CLUSTERS = os.path.join(g.DOSSIER_SORTIE, "latent_clusters_par_beta.png")
FICHIER_PARAMETRES = os.path.join(g.DOSSIER_SORTIE, "latent_parametres.png")

VALEURS_K = range(2, 7)        # nombres de clusters testés par le k-means
PART_VARIANCE_GARDEE = 0.95    # axes de l'ACP gardés pour le k-means
BETA_PARAMETRES = 1e-4         # β utilisé pour latent_parametres.png
PARAMETRES_AFFICHES = ("t_plateau_choc", "p_plateau_choc", "t_fin")   # les plus liés aux axes


def acp(z_mean):
    """ACP par diagonalisation de la matrice de covariance. Renvoie les coordonnées sur tous
    les axes (triés du plus au moins important) et la part de variance de chaque axe."""
    covariance = np.cov(z_mean, rowvar=False)
    valeurs_propres, vecteurs_propres = np.linalg.eigh(covariance)
    tri = np.argsort(valeurs_propres)[::-1]
    valeurs_propres, vecteurs_propres = valeurs_propres[tri], vecteurs_propres[:, tri]
    projection = (z_mean - z_mean.mean(axis=0)) @ vecteurs_propres
    return projection, valeurs_propres / valeurs_propres.sum()


def kmeans(X, k, essais=10):
    """k-means (scipy), on garde le meilleur de plusieurs départs."""
    meilleur = None
    for essai in range(essais):
        centres, etiquettes = kmeans2(X, k, minit="++", seed=essai)
        inertie = ((X - centres[etiquettes]) ** 2).sum()
        if meilleur is None or inertie < meilleur[0]:
            meilleur = (inertie, etiquettes)
    return meilleur[1]


def silhouette(X, etiquettes):
    """Score de silhouette moyen : proche de 1 = clusters bien séparés, proche de 0 = pas de
    séparation nette. a = distance moyenne aux points de son cluster, b = distance moyenne au
    cluster voisin le plus proche, s = (b − a) / max(a, b)."""
    distances = np.sqrt(((X[:, None, :] - X[None, :, :]) ** 2).sum(axis=-1))
    clusters = np.unique(etiquettes)
    un_parmi = (etiquettes[:, None] == clusters[None, :]).astype(float)   # (n, k)
    taille = un_parmi.sum(axis=0)
    somme = distances @ un_parmi                                         # (n, k)
    propre = np.searchsorted(clusters, etiquettes)
    lignes = np.arange(len(X))
    a = somme[lignes, propre] / np.maximum(taille[propre] - 1, 1)
    moyenne_autres = somme / taille
    moyenne_autres[lignes, propre] = np.inf
    b = moyenne_autres.min(axis=1)
    return np.mean((b - a) / np.maximum(a, b))


def main():
    # Données : mêmes familles de test que pendant l'entraînement
    originals, updates, _, _ = g.charger_dataset(g.FICHIER_DATASET)
    rng = np.random.default_rng(g.GRAINE)
    indices_test = rng.permutation(len(originals))[:max(1, int(0.2 * len(originals)))]
    x_orig = np.repeat(originals[indices_test], g.TAILLE_GROUPE, axis=0)
    x_mod = updates[indices_test].reshape(-1, g.NB_POINTS)
    couleur = (x_mod - x_orig).mean(axis=1)          # écart moyen modifié − original (TW)
    v = np.percentile(np.abs(couleur), 98)
    identite = np.zeros(len(x_mod), dtype=bool)
    identite[::g.TAILLE_GROUPE] = True               # 1er profil de chaque famille = l'original lui-même
    famille = np.repeat(np.arange(len(indices_test)), g.TAILLE_GROUPE)

    # Paramètres des modifications : variation relative par rapport au parent de la famille
    dataset = np.load(g.FICHIER_DATASET, allow_pickle=True).item()
    noms = list(dataset["provenance_groupes"][0]["parametres_sorties"][0])
    parametres = np.array([[p[n] for n in noms]
                           for i in indices_test
                           for p in dataset["provenance_groupes"][i]["parametres_sorties"]])
    parent = np.repeat(parametres[::g.TAILLE_GROUPE], g.TAILLE_GROUPE, axis=0)
    variation = 100 * (parametres - parent) / np.where(parent != 0, np.abs(parent), 1)

    resultats = []
    for beta in g.VALEURS_BETA:
        cvae, encodeur, _ = g.construire_cvae()
        cvae([x_orig[:2], x_mod[:2]])                # construit le modèle avant de charger les poids
        cvae.load_weights(os.path.join(g.DOSSIER_SORTIE, f"beta_{g.nom_beta(beta)}", "cvae_laser.weights.h5"))
        z_mean, _, _ = encodeur.predict([x_orig, x_mod], batch_size=512, verbose=0)

        variance = z_mean.var(axis=0)
        projection, part = acp(z_mean)
        nb_axes = int(np.searchsorted(np.cumsum(part), PART_VARIANCE_GARDEE) + 1)
        X = projection[:, :nb_axes]

        # Référence sans cluster : nuage gaussien de même covariance que le latent
        X_gauss = np.random.default_rng(0).normal(size=X.shape) * X.std(axis=0)
        sil = [silhouette(X, kmeans(X, k)) for k in VALEURS_K]
        sil_gauss = [silhouette(X_gauss, kmeans(X_gauss, k)) for k in VALEURS_K]

        # Part de la variance du latent expliquée par la famille (l'original) : un CVAE bien
        # conditionné code la modification, pas la famille, donc cette part doit rester faible
        moy_famille = np.array([X[famille == f].mean(axis=0) for f in range(famille.max() + 1)])
        part_famille = (moy_famille[famille] ** 2).sum() / (X ** 2).sum()

        resultats.append(dict(beta=beta, importance=100 * variance / variance.sum(), projection=projection,
                              part=part, nb_axes=nb_axes, sil=sil, sil_gauss=sil_gauss,
                              part_famille=part_famille))
        print(f"β = {g.nom_beta(beta)} : {nb_axes} axes pour {100 * PART_VARIANCE_GARDEE:.0f} % de la variance, "
              f"part due à la famille {100 * part_famille:.0f} %")
        print("   silhouette (k = " + ", ".join(map(str, VALEURS_K)) + ") : latent "
              + " ".join(f"{s:.2f}" for s in sil) + " | nuage gaussien " + " ".join(f"{s:.2f}" for s in sil_gauss))
        for a in range(2):
            correlation = [np.corrcoef(projection[:, a], variation[:, i])[0, 1]
                           if variation[:, i].std() > 0 else 0 for i in range(len(noms))]
            ordre = np.argsort(np.abs(correlation))[::-1][:3]
            print(f"   axe {a + 1} lié à : " + ", ".join(f"{noms[i]} ({correlation[i]:+.2f})" for i in ordre))

    n = len(resultats)

    # --- Figure 1 : ACP et importance des dimensions pour chaque β ---
    fig, axes = plt.subplots(2, n, figsize=(4.6 * n, 8.6), squeeze=False, layout="constrained",
                             gridspec_kw={"height_ratios": [1.25, 1]})
    for j, r in enumerate(resultats):
        ax = axes[0, j]
        p = r["projection"]
        nuage = ax.scatter(p[:, 0], p[:, 1], c=couleur, cmap="coolwarm", vmin=-v, vmax=v, s=5, alpha=0.8)
        ax.scatter(p[identite, 0], p[identite, 1], marker="x", color="black", s=14, linewidth=0.8,
                   label="profil non modifié")
        ax.set_title(f"β = {g.nom_beta(r['beta'])}")
        ax.set_xlabel(f"axe 1 ({100 * r['part'][0]:.0f} % de la variance)")
        ax.set_ylabel(f"axe 2 ({100 * r['part'][1]:.0f} %)")
        ax.set_aspect("equal", adjustable="datalim")
        ax.grid(alpha=0.3)
        ax_i = axes[1, j]
        ax_i.bar(np.arange(g.LATENT_DIM), r["importance"], color="tab:blue")
        ax_i.set_xticks(np.arange(g.LATENT_DIM))
        ax_i.tick_params(axis="x", labelsize=8)
        ax_i.set_ylim(0, 100 * max(rr["importance"].max() for rr in resultats) * 1.1 / 100)
        ax_i.set_xlabel("dimension du latent")
        ax_i.set_title(f"{(r['importance'] > 1).sum()} dimensions utilisées (> 1 %)")
        ax_i.grid(axis="y", alpha=0.3)
    axes[0, 0].legend(loc="upper left", fontsize=8)
    axes[1, 0].set_ylabel("part de la variance du latent (%)")
    fig.colorbar(nuage, ax=axes[0, :], label="écart moyen modifié − original (TW)", shrink=0.8)
    fig.suptitle("Espace latent du CVAE Conv1D selon β · ACP des 2100 profils de test (en haut), "
                 "importance de chaque dimension (en bas)")
    fig.savefig(FICHIER_ACP, dpi=150)
    plt.close(fig)
    print(f"Figure : {FICHIER_ACP}")

    # --- Figure 2 : y a-t-il des clusters ? ---
    fig, axes = plt.subplots(2, n, figsize=(4.6 * n, 8.2), squeeze=False, layout="constrained",
                             gridspec_kw={"height_ratios": [1.25, 1]})
    for j, r in enumerate(resultats):
        ax = axes[0, j]
        p = r["projection"]
        lim = np.percentile(np.abs(p[:, :2]), 99.5)
        ax.hist2d(p[:, 0], p[:, 1], bins=40, range=[[-lim, lim], [-lim, lim]], cmap="viridis")
        ax.set_title(f"β = {g.nom_beta(r['beta'])} : densité des points")
        ax.set_xlabel("axe 1 de l'ACP")
        ax.set_ylabel("axe 2 de l'ACP")
        ax.set_aspect("equal")
        ax_s = axes[1, j]
        ax_s.plot(list(VALEURS_K), r["sil"], "o-", color="tab:blue", label="latent")
        ax_s.plot(list(VALEURS_K), r["sil_gauss"], "s--", color="tab:orange",
                  label="nuage gaussien\nde même covariance")
        ax_s.set_ylim(0, 0.5)
        ax_s.set_xticks(list(VALEURS_K))
        ax_s.set_xlabel("nombre de clusters k (k-means)")
        ax_s.set_title(f"k-means sur {r['nb_axes']} axes de l'ACP")
        ax_s.grid(alpha=0.3)
    axes[1, 0].set_ylabel("score de silhouette")
    axes[1, 0].legend(fontsize=9)
    fig.suptitle("Y a-t-il des clusters dans le latent ? En haut : densité dans le plan de l'ACP. "
                 "En bas : silhouette du k-means, latent contre nuage sans cluster")
    fig.savefig(FICHIER_CLUSTERS, dpi=150)
    plt.close(fig)
    print(f"Figure : {FICHIER_CLUSTERS}")

    # --- Figure 3 : ce que les axes représentent (β = BETA_PARAMETRES) ---
    r = next(rr for rr in resultats if np.isclose(rr["beta"], BETA_PARAMETRES))
    p = r["projection"]
    fig, axes = plt.subplots(1, len(PARAMETRES_AFFICHES), figsize=(5.2 * len(PARAMETRES_AFFICHES), 4.8),
                             layout="constrained")
    for ax, nom in zip(np.atleast_1d(axes), PARAMETRES_AFFICHES):
        valeurs = variation[:, noms.index(nom)]
        w = np.percentile(np.abs(valeurs), 98)
        nuage = ax.scatter(p[:, 0], p[:, 1], c=valeurs, cmap="coolwarm", vmin=-w, vmax=w, s=5, alpha=0.8)
        fig.colorbar(nuage, ax=ax, label=f"variation de {nom} (%)")
        ax.set_title(nom)
        ax.set_xlabel("axe 1 de l'ACP")
        ax.set_ylabel("axe 2 de l'ACP")
        ax.set_aspect("equal", adjustable="datalim")
        ax.grid(alpha=0.3)
    fig.suptitle(f"β = {g.nom_beta(BETA_PARAMETRES)} : ACP du latent colorée par la variation de chaque "
                 "paramètre de la modification (par rapport au profil original)")
    fig.savefig(FICHIER_PARAMETRES, dpi=150)
    plt.close(fig)
    print(f"Figure : {FICHIER_PARAMETRES}")


if __name__ == "__main__":
    main()
