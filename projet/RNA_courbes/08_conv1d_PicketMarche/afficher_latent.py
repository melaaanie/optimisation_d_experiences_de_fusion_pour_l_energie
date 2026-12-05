# 08_conv1d_PicketMarche/afficher_latent.py
#
# Copie de 07_conv1d_MarchePicket/afficher_latent.py pour le dataset PicketMarche (3 types :
# picket, marche, picket + marche). Changements marqués « # ← PicketMarche ».
#
# --- En-tête du 07 ---
#
# Affichage simple de l'espace latent du modèle déjà entraîné (resultats/cvae_laser.weights.h5),
# sans réentraîner. Reprend 04_conv1d_beta_constant/afficher_latent.py, adapté au dataset
# MarchePicket (changements marqués « # ← MarchePicket ») :
#   - mêmes familles de test que generateur_conv1d_marche_picket.py (20 % de chaque type) ;
#   - le nuage de l'ACP est coloré par type (marche / picket) ;
#   - le parcours du latent est fait pour un original de chaque type ;
#   - on affiche la part de la variance de chaque dimension expliquée par le type (η²) :
#     proche de 1 = la dimension sépare marches et pickets, proche de 0 = elle ne les distingue pas.
#
# Les profils de toutes les familles de test passent dans l'encodeur, puis :
#   - à gauche : ACP du latent (z moyen de chaque profil) sur ses 2 premiers axes. L'ACP est faite
#     en diagonalisant la matrice de covariance du latent (16 × 16) ;
#   - à droite : importance de chaque dimension du latent = variance de z moyen sur les profils
#     de test, en % du total. Une dimension qui ne varie pas ne sert à rien au décodeur.
# Figures enregistrées dans resultats/latent_acp.png et resultats/latent_covariance.png
# (la matrice de covariance elle-même, dont les valeurs sont aussi dans resultats/latent_covariance.csv).
# Enfin, resultats/latent_parcours.png : on se déplace pas à pas le long de l'axe 1 puis de l'axe 2
# de l'ACP, et pour chaque position le décodeur génère un profil à partir d'un même original.
#
# Lancement : python 08_conv1d_PicketMarche/afficher_latent.py

import importlib.util
import os

import numpy as np
import matplotlib.pyplot as plt

_DOSSIER = os.path.dirname(os.path.abspath(__file__))

# On reprend le réseau et le chargement des données du script de la version 08
_spec = importlib.util.spec_from_file_location(
    "generateur", os.path.join(_DOSSIER, "generateur_conv1d_picket_marche.py"))   # ← PicketMarche
g = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(g)

FICHIER_POIDS = os.path.join(g.DOSSIER_SORTIE, "cvae_laser.weights.h5")
FICHIER_FIGURE = os.path.join(g.DOSSIER_SORTIE, "latent_acp.png")
FICHIER_COVARIANCE = os.path.join(g.DOSSIER_SORTIE, "latent_covariance.png")
FICHIER_COVARIANCE_CSV = os.path.join(g.DOSSIER_SORTIE, "latent_covariance.csv")
FICHIER_PARCOURS = os.path.join(g.DOSSIER_SORTIE, "latent_parcours.png")

# Réglages du parcours du latent (latent_parcours.png)
POSITIONS_PARCOURS = np.linspace(-2.5, 2.5, 7)   # positions testées sur chaque axe de l'ACP
FAMILLE_PARCOURS = 0          # quelle famille de test de chaque type fournit l'original (0 à 19)
ZONE_AFFICHEE = (0, 512)      # ← PicketMarche : tout le pulse (axe de CAS1)

COULEURS_TYPES = {"marche": "tab:blue", "picket": "tab:red", "picket_marche": "tab:green"}   # ← PicketMarche


def separation_par_type():
    """← MarchePicket : exactement la même séparation train / test que generateur_conv1d_marche_picket.py
    (20 % de chaque type en test, même graine, même ordre de tirage)."""
    types = np.array([
        p["parametres_grossiers"]["type"]
        for p in np.load(g.FICHIER_DATASET, allow_pickle=True).item()["provenance_groupes"]
    ])
    rng = np.random.default_rng(g.GRAINE)
    indices_test = []
    for nom_type in np.unique(types):
        indices_type = rng.permutation(np.flatnonzero(types == nom_type))
        nb_test = max(1, int(0.2 * len(indices_type)))
        indices_test.extend(indices_type[:nb_test])
    return types, np.array(indices_test)


def main():
    # Données : mêmes familles de test que pendant l'entraînement
    originals, updates, _, _ = g.charger_dataset(g.FICHIER_DATASET)   # déjà normalisées famille par famille
    types, indices_test = separation_par_type()                        # ← MarchePicket
    x_orig = np.repeat(originals[indices_test], g.TAILLE_GROUPE, axis=0)
    x_mod = updates[indices_test].reshape(-1, g.NB_POINTS)
    type_profil = np.repeat(types[indices_test], g.TAILLE_GROUPE)      # ← MarchePicket : type de chaque profil

    # Modèle : on reconstruit le réseau et on recharge les poids enregistrés
    cvae, encodeur, decodeur = g.construire_cvae()
    cvae([x_orig[:2], x_mod[:2]])            # construit le modèle avant de charger les poids
    cvae.load_weights(FICHIER_POIDS)
    z_mean, _, _ = encodeur.predict([x_orig, x_mod], batch_size=512, verbose=0)

    # Importance de chaque dimension : variance de z moyen sur les profils de test
    variance = z_mean.var(axis=0)
    importance = 100 * variance / variance.sum()

    # ← MarchePicket : part de la variance de chaque dimension expliquée par le type (η²)
    moyennes_type = np.zeros_like(z_mean)
    for nom_type in np.unique(type_profil):
        masque = type_profil == nom_type
        moyennes_type[masque] = z_mean[masque].mean(axis=0)
    eta2 = moyennes_type.var(axis=0) / np.maximum(variance, 1e-12)

    # ACP par diagonalisation de la matrice de covariance
    centre = z_mean.mean(axis=0)
    covariance = np.cov(z_mean, rowvar=False)              # (16, 16) : une ligne/colonne par dimension
    valeurs_propres, vecteurs_propres = np.linalg.eigh(covariance)   # eigh : matrice symétrique
    tri = np.argsort(valeurs_propres)[::-1]                # de la plus grande à la plus petite
    valeurs_propres, vecteurs_propres = valeurs_propres[tri], vecteurs_propres[:, tri]
    part = 100 * valeurs_propres / valeurs_propres.sum()   # part de la variance de chaque axe
    projection = (z_mean - centre) @ vecteurs_propres[:, :2]   # coordonnées sur les axes 1 et 2

    fig, (ax, ax_imp) = plt.subplots(1, 2, figsize=(14, 5.5), gridspec_kw={"width_ratios": [1.1, 1]})

    # ← MarchePicket : nuage coloré par type
    for nom_type, couleur in COULEURS_TYPES.items():
        masque = type_profil == nom_type
        ax.scatter(projection[masque, 0], projection[masque, 1], color=couleur, s=7, alpha=0.6,
                   label=f"{nom_type} ({masque.sum()} profils)")
    ax.legend(markerscale=3)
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

    fig.suptitle("Espace latent du CVAE Conv1D (version 08, picket / marche / picket + marche)", fontsize=13)
    fig.tight_layout()
    fig.savefig(FICHIER_FIGURE, dpi=150)
    print(f"Figure : {FICHIER_FIGURE}")

    print("\nImportance des dimensions (variance de z moyen) et part expliquée par le type (η²) :")
    for d in np.argsort(importance)[::-1]:       # dans le terminal : de la plus à la moins importante
        print(f"  dimension {d:2d} : {importance[d]:5.1f} %   η² type = {eta2[d]:.2f}")
    eta2_global = (moyennes_type.var(axis=0).sum() / variance.sum())
    print(f"\nPart de la variance totale du latent expliquée par le type : {eta2_global:.2f}")
    print("(proche de 0 : les types occupent la même zone du latent, pas de clusters)")
    print(f"\nACP : les 2 premiers axes expliquent {part[0]:.0f} % + {part[1]:.0f} % de la variance du latent")
    print("\nCoefficients des axes de l'ACP (= vecteurs propres de la covariance, de norme 1) :")
    print("  dim |  axe 1 |  axe 2")
    for d in range(g.LATENT_DIM):
        print(f"  {d:3d} | {vecteurs_propres[d, 0]:+.3f} | {vecteurs_propres[d, 1]:+.3f}")

    tracer_covariance(covariance)
    tracer_parcours(projection, type_profil, centre, vecteurs_propres, decodeur,
                    originals, types, indices_test)
    # les valeurs de la matrice, lisibles dans un tableur (séparateur « ; »)
    entete = "dim;" + ";".join(f"dim{j}" for j in range(g.LATENT_DIM))
    lignes = [f"dim{i};" + ";".join(f"{c:.6f}" for c in covariance[i]) for i in range(g.LATENT_DIM)]
    with open(FICHIER_COVARIANCE_CSV, "w") as f:
        f.write("\n".join([entete] + lignes) + "\n")
    print(f"Valeurs : {FICHIER_COVARIANCE_CSV}")

    plt.show()


def tracer_parcours(projection, type_profil, centre, vecteurs_propres, decodeur, originals, types, indices_test):
    """Parcours du latent : on se place à des positions régulières le long de l'axe 1 de l'ACP
    (l'autre axe à 0), puis le long de l'axe 2. Ces positions n'ont pas besoin de correspondre à
    un profil de test : pour chacune, on reconstruit le z correspondant,
        z = centre + a · (axe 1) + b · (axe 2)     (les autres directions restent à leur moyenne)
    et le décodeur génère le profil modifié qu'il associe à ce z, pour UN MÊME profil original.
    ← MarchePicket : on le fait pour un original de chaque type (une colonne par type), ce qui
    montre si un même déplacement dans le latent a le même effet sur une marche et sur un picket."""
    noms_types = list(COULEURS_TYPES)
    familles = {t: int(indices_test[types[indices_test] == t][FAMILLE_PARCOURS]) for t in noms_types}
    n = len(POSITIONS_PARCOURS)
    parcours = {}
    for a in range(2):                                      # axe 1 puis axe 2
        coords = np.zeros((n, 2))
        coords[:, a] = POSITIONS_PARCOURS
        z = (centre + coords @ vecteurs_propres[:, :2].T).astype(np.float32)   # (n, 16)
        for t in noms_types:
            original = originals[familles[t]]
            profils = decodeur.predict([np.repeat(original[None], n, axis=0), z], verbose=0)
            parcours[a, t] = (coords, profils)

    teintes = plt.get_cmap("viridis")(np.linspace(0, 1, n))
    fig = plt.figure(figsize=(7 + 7 * len(noms_types), 9))                       # ← PicketMarche
    grille = fig.add_gridspec(2, 1 + len(noms_types), width_ratios=[1] + [1.1] * len(noms_types))
    ax = fig.add_subplot(grille[:, 0])
    for nom_type, couleur in COULEURS_TYPES.items():
        masque = type_profil == nom_type
        ax.scatter(projection[masque, 0], projection[masque, 1], color=couleur, s=6, alpha=0.2)
    for a, marqueur in [(0, "o"), (1, "s")]:
        coords = parcours[a, noms_types[0]][0]
        ax.plot(coords[:, 0], coords[:, 1], color="black", linewidth=1, zorder=2)
        ax.scatter(coords[:, 0], coords[:, 1], c=teintes, marker=marqueur, s=90, edgecolor="black", zorder=3,
                   label=f"parcours le long de l'axe {a + 1}")
    ax.set_xlabel("axe 1 de l'ACP")
    ax.set_ylabel("axe 2 de l'ACP")
    ax.set_title("Positions testées dans le latent\n(fond : profils de test, bleu = marche, "
                 "rouge = picket, vert = picket + marche)")
    ax.set_aspect("equal", adjustable="datalim")
    ax.legend(loc="upper left", fontsize=9)
    ax.grid(alpha=0.3)

    for a in range(2):
        for k_type, t in enumerate(noms_types):
            axp = fig.add_subplot(grille[a, 1 + k_type])
            axp.plot(originals[familles[t]], color="grey", linewidth=2.5, alpha=0.6, label="original (condition)")
            for k, position in enumerate(POSITIONS_PARCOURS):
                axp.plot(parcours[a, t][1][k], color=teintes[k], linewidth=1.3,
                         label=f"axe {a + 1} = {position:+.1f}")
            axp.set_xlim(*ZONE_AFFICHEE)
            axp.set_title(f"Axe {a + 1} · {t} (famille de test {familles[t]})")
            axp.set_ylabel("puissance normalisée")
            axp.grid(alpha=0.3)
            if a == 1:
                axp.set_xlabel("indice du point")
            if k_type == 0:
                axp.legend(fontsize=8, ncol=2, loc="upper left")
    fig.suptitle("Se déplacer dans le latent : que change le profil généré ? (version 08)", fontsize=13)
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
