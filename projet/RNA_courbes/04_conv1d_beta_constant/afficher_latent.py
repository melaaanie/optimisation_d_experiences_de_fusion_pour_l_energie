# 04_conv1d_beta_constant/afficher_latent.py
#
# Affichage simple de l'espace latent du modèle déjà entraîné (resultats/cvae_laser.weights.h5),
# sans réentraîner. Les profils de toutes les familles de test passent dans l'encodeur, puis :
#   - à gauche : ACP du latent (z moyen de chaque profil) sur ses 2 premiers axes. L'ACP est faite
#     en diagonalisant la matrice de covariance du latent (16 × 16) ;
#   - à droite : importance de chaque dimension du latent = variance de z moyen sur les profils
#     de test, en % du total. Une dimension qui ne varie pas ne sert à rien au décodeur.
# Figures enregistrées dans resultats/latent_acp.png et resultats/latent_covariance.png
# (la matrice de covariance elle-même, dont les valeurs sont aussi dans resultats/latent_covariance.csv).
# Enfin, resultats/latent_parcours.png : on se déplace pas à pas le long de l'axe 1 puis de l'axe 2
# de l'ACP, et pour chaque position le décodeur génère un profil à partir d'un même original.
#
# Lancement : python 04_conv1d_beta_constant/afficher_latent.py

import importlib.util
import os

import numpy as np
import matplotlib.pyplot as plt

_DOSSIER = os.path.dirname(os.path.abspath(__file__))

# On reprend le réseau et le chargement des données du script de la version 04
_spec = importlib.util.spec_from_file_location(
    "generateur", os.path.join(_DOSSIER, "generateur_conv1d_constant.py"))
g = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(g)

FICHIER_POIDS = os.path.join(g.DOSSIER_SORTIE, "cvae_laser.weights.h5")
FICHIER_FIGURE = os.path.join(g.DOSSIER_SORTIE, "latent_acp.png")
FICHIER_COVARIANCE = os.path.join(g.DOSSIER_SORTIE, "latent_covariance.png")
FICHIER_COVARIANCE_CSV = os.path.join(g.DOSSIER_SORTIE, "latent_covariance.csv")
FICHIER_PARCOURS = os.path.join(g.DOSSIER_SORTIE, "latent_parcours.png")

# Réglages du parcours du latent (latent_parcours.png)
POSITIONS_PARCOURS = np.linspace(-2.5, 2.5, 7)   # positions testées sur chaque axe de l'ACP
FAMILLE_PARCOURS = 0          # quelle famille de test fournit l'original (0 à 99 ; 0 = famille 474)
ZONE_AFFICHEE = (0, 500)    # indices des points affichés (zone de l'impulsion principale)


def main():
    # Données : mêmes familles de test que pendant l'entraînement
    originals, updates, _, _ = g.charger_dataset(g.FICHIER_DATASET)
    rng = np.random.default_rng(g.GRAINE)
    indices_groupes = rng.permutation(len(originals))
    indices_test = indices_groupes[:max(1, int(0.2 * len(originals)))]
    x_orig = np.repeat(originals[indices_test], g.TAILLE_GROUPE, axis=0)
    x_mod = updates[indices_test].reshape(-1, g.NB_POINTS)

    # Modèle : on reconstruit le réseau et on recharge les poids enregistrés
    cvae, encodeur, decodeur = g.construire_cvae()
    cvae([x_orig[:2], x_mod[:2]])            # construit le modèle avant de charger les poids
    cvae.load_weights(FICHIER_POIDS)
    z_mean, _, _ = encodeur.predict([x_orig, x_mod], batch_size=512, verbose=0)

    # Importance de chaque dimension : variance de z moyen sur les profils de test
    variance = z_mean.var(axis=0)
    importance = 100 * variance / variance.sum()

    # ACP par diagonalisation de la matrice de covariance
    centre = z_mean.mean(axis=0)
    covariance = np.cov(z_mean, rowvar=False)              # (16, 16) : une ligne/colonne par dimension
    valeurs_propres, vecteurs_propres = np.linalg.eigh(covariance)   # eigh : matrice symétrique
    tri = np.argsort(valeurs_propres)[::-1]                # de la plus grande à la plus petite
    valeurs_propres, vecteurs_propres = valeurs_propres[tri], vecteurs_propres[:, tri]
    part = 100 * valeurs_propres / valeurs_propres.sum()   # part de la variance de chaque axe
    projection = (z_mean - centre) @ vecteurs_propres[:, :2]   # coordonnées sur les axes 1 et 2

    couleur = (x_mod - x_orig).mean(axis=1)          # écart moyen modifié − original (TW)
    v = np.percentile(np.abs(couleur), 98)

    fig, (ax, ax_imp) = plt.subplots(1, 2, figsize=(14, 5.5), gridspec_kw={"width_ratios": [1.1, 1]})

    nuage = ax.scatter(projection[:, 0], projection[:, 1], c=couleur, cmap="coolwarm",
                       vmin=-v, vmax=v, s=7, alpha=0.8)
    fig.colorbar(nuage, ax=ax, label="écart moyen modifié − original (TW)")
    ax.set_xlabel(f"axe 1 de l'ACP ({part[0]:.0f} % de la variance)")
    ax.set_ylabel(f"axe 2 de l'ACP ({part[1]:.0f} % de la variance)")
    ax.set_title(f"ACP du latent · {len(z_mean)} profils des familles de test")
    ax.grid(alpha=0.3)

    barres = ax_imp.bar(np.arange(g.LATENT_DIM), importance, color="tab:blue")
    ax_imp.bar_label(barres, fmt="%.0f %%", fontsize=8)
    ax_imp.set_xticks(np.arange(g.LATENT_DIM))
    ax_imp.set_xlabel("dimension du latent")
    ax_imp.set_ylabel("part de la variance du latent (%)")
    ax_imp.set_title("Quelle dimension du latent est la plus importante ?")
    ax_imp.grid(axis="y", alpha=0.3)

    fig.suptitle("Espace latent du CVAE Conv1D (version 04, β constant)", fontsize=13)
    fig.tight_layout()
    fig.savefig(FICHIER_FIGURE, dpi=150)
    print(f"Figure : {FICHIER_FIGURE}")

    print("\nImportance des dimensions (variance de z moyen) :")
    for d in np.argsort(importance)[::-1]:       # dans le terminal : de la plus à la moins importante
        print(f"  dimension {d:2d} : {importance[d]:5.1f} %")
    print(f"\nACP : les 2 premiers axes expliquent {part[0]:.0f} % + {part[1]:.0f} % de la variance du latent")
    print("\nCoefficients des axes de l'ACP (= vecteurs propres de la covariance, de norme 1) :")
    print("  dim |  axe 1 |  axe 2")
    for d in range(g.LATENT_DIM):
        print(f"  {d:3d} | {vecteurs_propres[d, 0]:+.3f} | {vecteurs_propres[d, 1]:+.3f}")

    tracer_covariance(covariance)
    tracer_parcours(projection, couleur, v, centre, vecteurs_propres, decodeur, originals, indices_test)
    # les valeurs de la matrice, lisibles dans un tableur (séparateur « ; »)
    entete = "dim;" + ";".join(f"dim{j}" for j in range(g.LATENT_DIM))
    lignes = [f"dim{i};" + ";".join(f"{c:.6f}" for c in covariance[i]) for i in range(g.LATENT_DIM)]
    with open(FICHIER_COVARIANCE_CSV, "w") as f:
        f.write("\n".join([entete] + lignes) + "\n")
    print(f"Valeurs : {FICHIER_COVARIANCE_CSV}")

    plt.show()


def tracer_parcours(projection, couleur, v, centre, vecteurs_propres, decodeur, originals, indices_test):
    """Parcours du latent : on se place à des positions régulières le long de l'axe 1 de l'ACP
    (l'autre axe à 0), puis le long de l'axe 2. Ces positions n'ont pas besoin de correspondre à
    un profil de test : pour chacune, on reconstruit le z correspondant,
        z = centre + a · (axe 1) + b · (axe 2)     (les autres directions restent à leur moyenne)
    et le décodeur génère le profil modifié qu'il associe à ce z, pour UN MÊME profil original.
    On voit ainsi ce que change le fait de se déplacer dans le latent."""
    famille = int(indices_test[FAMILLE_PARCOURS])
    original = originals[famille]
    n = len(POSITIONS_PARCOURS)
    parcours = {}
    for a in range(2):                                      # axe 1 puis axe 2
        coords = np.zeros((n, 2))
        coords[:, a] = POSITIONS_PARCOURS
        z = centre + coords @ vecteurs_propres[:, :2].T     # (n, 16)
        profils = decodeur.predict([np.repeat(original[None], n, axis=0), z.astype(np.float32)], verbose=0)
        parcours[a] = (coords, profils)

    teintes = plt.get_cmap("viridis")(np.linspace(0, 1, n))
    fig = plt.figure(figsize=(17, 9))
    grille = fig.add_gridspec(2, 2, width_ratios=[1, 1.6])
    ax = fig.add_subplot(grille[:, 0])
    ax.scatter(projection[:, 0], projection[:, 1], c=couleur, cmap="coolwarm", vmin=-v, vmax=v, s=6, alpha=0.3)
    for a, marqueur in [(0, "o"), (1, "s")]:
        coords = parcours[a][0]
        ax.plot(coords[:, 0], coords[:, 1], color="black", linewidth=1, zorder=2)
        ax.scatter(coords[:, 0], coords[:, 1], c=teintes, marker=marqueur, s=90, edgecolor="black", zorder=3,
                   label=f"parcours le long de l'axe {a + 1}")
    ax.set_xlabel("axe 1 de l'ACP")
    ax.set_ylabel("axe 2 de l'ACP")
    ax.set_title("Positions testées dans le latent\n(fond : profils de test, colorés par l'écart moyen)")
    ax.set_aspect("equal", adjustable="datalim")
    ax.legend(loc="upper left", fontsize=9)
    ax.grid(alpha=0.3)

    for a in range(2):
        axp = fig.add_subplot(grille[a, 1])
        axp.plot(original, color="grey", linewidth=2.5, alpha=0.6, label="original (condition)")
        for k, position in enumerate(POSITIONS_PARCOURS):
            axp.plot(parcours[a][1][k], color=teintes[k], linewidth=1.3, label=f"axe {a + 1} = {position:+.1f}")
        axp.set_xlim(*ZONE_AFFICHEE)
        axp.set_title(f"Profils générés le long de l'axe {a + 1} (même original : famille de test {famille})")
        axp.set_ylabel("puissance (TW)")
        axp.grid(alpha=0.3)
        axp.legend(fontsize=8, ncol=2, loc="upper left")
    axp.set_xlabel("indice du point")
    fig.suptitle("Se déplacer dans le latent : que change le profil généré ? (version 04)", fontsize=13)
    fig.tight_layout()
    fig.savefig(FICHIER_PARCOURS, dpi=130)
    print(f"Figure : {FICHIER_PARCOURS}")


def tracer_covariance(covariance):
    """Matrice de covariance du latent : la case (i, j) vaut cov(dim i, dim j) sur les profils de
    test. La diagonale contient la variance de chaque dimension (le même chiffre que le graphique
    d'importance), hors diagonale on voit si deux dimensions varient ensemble."""
    n = len(covariance)
    borne = np.abs(covariance).max()
    fig, ax = plt.subplots(figsize=(10, 8.5))
    image = ax.imshow(covariance, cmap="RdBu_r", vmin=-borne, vmax=borne)
    fig.colorbar(image, ax=ax, label="covariance")
    for i in range(n):
        for j in range(n):
            valeur = covariance[i, j]
            texte = "0" if abs(valeur) < 0.005 else f"{valeur:.2f}"
            ax.text(j, i, texte, ha="center", va="center", fontsize=7,
                    color="white" if abs(valeur) > 0.6 * borne else "black")
    ax.set_xticks(np.arange(n))
    ax.set_yticks(np.arange(n))
    ax.set_xlabel("dimension du latent")
    ax.set_ylabel("dimension du latent")
    ax.set_title("Matrice de covariance du latent (z moyen des profils de test)\n"
                 "diagonale : variance de chaque dimension · hors diagonale : covariance entre deux dimensions")
    fig.tight_layout()
    fig.savefig(FICHIER_COVARIANCE, dpi=150)
    print(f"Figure : {FICHIER_COVARIANCE}")


if __name__ == "__main__":
    main()
