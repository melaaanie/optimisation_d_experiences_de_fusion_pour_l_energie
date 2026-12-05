# 08_conv1d_PicketMarche/inference_pulse_brut.py
#
# Expérience : on envoie le pulse CAS1 ENTIER dans le CVAE PicketMarche, d'un seul coup, sans le
# découper en motifs. Rien n'est réentraîné. (Copie du script du 07, changements « # ← PicketMarche ».)
#
# Ce qu'on donne au réseau : les 512 points du pulse CAS1, divisés par leur maximum (comme les
# familles à l'entraînement). Ici le réseau a été entraîné sur le MÊME axe de temps que CAS1
# (0 à 16,46 ns, 512 points), avec des pickets, des marches et des picket + marche. Le pulse CAS1
# contient en plus un pied, un kidder, un plateau et une extinction, qu'il n'a jamais vus.
#
# Deux sorties :
#   1. génération : z tiré dans N(0, I), le décodeur produit NB_VARIATIONS pulses à partir du
#      pulse CAS1 ; on les compare aux vraies variations du groupe CAS1 (celles du nucknuck) ;
#   2. latent : on encode les vraies paires (original, variation) de quelques groupes CAS1 et on
#      les place dans l'ACP du latent des profils de test (marches et pickets). Si les points CAS1
#      tombent hors du nuage, l'encodeur ne sait pas où les mettre.
#
# Figures dans resultats/inference_brut/.
# Lancement (après l'entraînement) : python 08_conv1d_PicketMarche/inference_pulse_brut.py

import importlib.util
import os

import numpy as np
import matplotlib.pyplot as plt

_DOSSIER = os.path.dirname(os.path.abspath(__file__))

# On reprend le réseau et les données du script d'entraînement (sans le relancer)
_spec = importlib.util.spec_from_file_location(
    "generateur", os.path.join(_DOSSIER, "generateur_conv1d_picket_marche.py"))   # ← PicketMarche
g = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(g)


# ============================================================
# CONFIGURATION
# ============================================================

FICHIER_CAS1 = os.path.join(g._RACINE, "BaseDeDonnees", "dataset_Choc_CAS1_500", "dataset_Choc_CAS1.npy")
INDICE_PULSE = 0          # groupe CAS1 dont on prend l'original (et les vraies variations pour comparer)
NB_VARIATIONS = 50        # pulses générés
NB_GROUPES_LATENT = 20    # groupes CAS1 encodés pour la figure du latent
GRAINE = 0

DOSSIER_BRUT = os.path.join(g.DOSSIER_SORTIE, "inference_brut")
AFFICHER = True


def finir_figure(fig, nom):
    chemin = os.path.join(DOSSIER_BRUT, nom)
    fig.tight_layout()
    fig.savefig(chemin, dpi=150)
    if AFFICHER:
        plt.show()
    plt.close(fig)
    print(f"Figure : {chemin}")


def rugosite(profils):
    """RMS de la dérivée seconde : plus c'est grand, plus les profils sont bruités."""
    return np.sqrt(np.mean(np.diff(profils, n=2, axis=-1) ** 2, axis=-1))


def separation_par_type():
    """Mêmes familles de test que generateur_conv1d_marche_picket.py."""
    types = np.array([
        p["parametres_grossiers"]["type"]
        for p in np.load(g.FICHIER_DATASET, allow_pickle=True).item()["provenance_groupes"]
    ])
    rng = np.random.default_rng(g.GRAINE)
    indices_test = []
    for nom_type in np.unique(types):
        indices_type = rng.permutation(np.flatnonzero(types == nom_type))
        indices_test.extend(indices_type[:max(1, int(0.2 * len(indices_type)))])
    return types, np.array(indices_test)


def main():
    os.makedirs(DOSSIER_BRUT, exist_ok=True)
    rng = np.random.default_rng(GRAINE)

    # ---------- Modèle ----------
    cvae, encodeur, decodeur = g.construire_cvae()
    zeros = np.zeros((1, g.NB_POINTS), dtype=np.float32)
    cvae([zeros, zeros])
    cvae.load_weights(os.path.join(g.DOSSIER_SORTIE, "cvae_laser.weights.h5"))

    # ---------- Pulse CAS1 entier, normalisé comme à l'entraînement ----------
    cas1 = np.load(FICHIER_CAS1, allow_pickle=True).item()
    temps = cas1["temps"] * 1e9
    originaux_cas1 = np.asarray(cas1["original"], dtype=np.float32)
    updates_cas1 = np.asarray(cas1["update"], dtype=np.float32)
    if originaux_cas1.shape[1] != g.NB_POINTS:
        raise ValueError(f"Le pulse CAS1 a {originaux_cas1.shape[1]} points, le réseau en attend {g.NB_POINTS}.")

    facteur = originaux_cas1[INDICE_PULSE].max()
    pulse = originaux_cas1[INDICE_PULSE] / facteur
    vraies_variations = updates_cas1[INDICE_PULSE] / facteur

    # ---------- 1. Génération ----------
    z = rng.normal(size=(NB_VARIATIONS, g.LATENT_DIM)).astype(np.float32)
    condition = np.repeat(pulse[np.newaxis, :], NB_VARIATIONS, axis=0)
    generes = decodeur.predict([condition, z], verbose=0)

    # Reconstruction : on encode les vraies variations puis on décode (z « idéal » pour ce pulse)
    cond_vraies = np.repeat(pulse[np.newaxis, :], len(vraies_variations), axis=0)
    z_vraies, _, _ = encodeur.predict([cond_vraies, vraies_variations], verbose=0)
    reconstruits = decodeur.predict([cond_vraies, z_vraies], verbose=0)

    print(f"\nPulse CAS1 n°{INDICE_PULSE} envoyé entier (max {facteur:.0f} TW)")
    print("-----------------------------------------------")
    print(f"{'':28} {'écart moyen à l original (TW)':>32} {'rugosité':>10}")
    for nom, profils in [("Vraies variations CAS1", vraies_variations),
                         ("Reconstruites (z encodé)", reconstruits),
                         ("Générées (z ~ N(0, I))", generes)]:
        ecart = np.mean(np.abs(profils - pulse)) * facteur
        print(f"{nom:28} {ecart:>32.2f} {rugosite(profils).mean():>10.4f}")

    fig, axes = plt.subplots(2, 2, figsize=(16, 10))
    zooms = [("Pulse entier", None),
             ("Zoom picket", (0.0, 1.5)),
             ("Zoom kidder", (5.5, 11.5)),
             ("Zoom choc", (12.5, 14.6))]
    for ax, (titre, zone) in zip(axes.ravel(), zooms):
        for i, p in enumerate(vraies_variations):
            ax.plot(temps, p * facteur, color="grey", alpha=0.35, linewidth=0.8,
                    label="Vraies variations CAS1" if i == 0 else None)
        for i, p in enumerate(generes):
            ax.plot(temps, p * facteur, color="tab:blue", alpha=0.25, linewidth=0.8,
                    label="Générées par le CVAE" if i == 0 else None)
        ax.plot(temps, pulse * facteur, color="black", linewidth=1.5, label="Original (condition)")
        if zone is not None:
            dans = (temps >= zone[0]) & (temps <= zone[1])
            haut = max(generes[:, dans].max(), vraies_variations[:, dans].max(), pulse[dans].max()) * facteur
            bas = min(generes[:, dans].min(), 0.0) * facteur
            ax.set_xlim(*zone)
            ax.set_ylim(bas - 0.05 * haut, 1.1 * haut)
        ax.set_title(titre)
        ax.set_xlabel("Temps (ns)")
        ax.set_ylabel("Puissance (TW)")
        ax.grid(alpha=0.25)
    axes[0, 0].legend()
    fig.suptitle(f"Pulse CAS1 n°{INDICE_PULSE} envoyé entier dans le CVAE picket / marche / picket + marche",
                 fontsize=14)
    finir_figure(fig, f"1_generation_pulse_{INDICE_PULSE}.png")

    # Écart moyen généré − original : où le réseau modifie-t-il le pulse ?
    fig, ax = plt.subplots(figsize=(14, 5))
    ax.plot(temps, (vraies_variations - pulse).std(axis=0) * facteur, color="grey", linewidth=2,
            label="Vraies variations CAS1")
    ax.plot(temps, (generes - pulse).std(axis=0) * facteur, color="tab:blue", linewidth=2,
            label="Générées par le CVAE")
    ax2 = ax.twinx()
    ax2.plot(temps, pulse * facteur, color="black", alpha=0.3, linewidth=1)
    ax2.set_ylabel("Pulse original (TW)", color="grey")
    ax.set_title("Où les variations se produisent : écart-type point par point")
    ax.set_xlabel("Temps (ns)")
    ax.set_ylabel("Écart-type des variations (TW)")
    ax.legend(loc="upper left")
    ax.grid(alpha=0.25)
    finir_figure(fig, f"2_dispersion_pulse_{INDICE_PULSE}.png")

    # ---------- 2. Latent : où tombent les vraies paires CAS1 ? ----------
    originals_u, updates_u, _, _ = g.charger_dataset(g.FICHIER_DATASET)
    types, indices_test = separation_par_type()
    x_orig = np.repeat(originals_u[indices_test], g.TAILLE_GROUPE, axis=0)
    x_mod = updates_u[indices_test].reshape(-1, g.NB_POINTS)
    type_profil = np.repeat(types[indices_test], g.TAILLE_GROUPE)
    z_unit, _, _ = encodeur.predict([x_orig, x_mod], batch_size=512, verbose=0)

    groupes = rng.choice(len(originaux_cas1), NB_GROUPES_LATENT, replace=False)
    facteurs = originaux_cas1[groupes].max(axis=1, keepdims=True)
    o_cas1 = np.repeat(originaux_cas1[groupes] / facteurs, updates_cas1.shape[1], axis=0)
    m_cas1 = (updates_cas1[groupes] / facteurs[:, :, np.newaxis]).reshape(-1, g.NB_POINTS)
    z_cas1, _, _ = encodeur.predict([o_cas1, m_cas1], batch_size=512, verbose=0)

    # ACP faite sur les profils de test (marches + pickets), CAS1 projeté dans les mêmes axes
    centre = z_unit.mean(axis=0)
    valeurs, vecteurs = np.linalg.eigh(np.cov(z_unit, rowvar=False))
    tri = np.argsort(valeurs)[::-1]
    valeurs, vecteurs = valeurs[tri], vecteurs[:, tri]
    part = 100 * valeurs / valeurs.sum()
    proj_unit = (z_unit - centre) @ vecteurs[:, :2]
    proj_cas1 = (z_cas1 - centre) @ vecteurs[:, :2]

    dist_unit = np.linalg.norm(z_unit - centre, axis=1)
    dist_cas1 = np.linalg.norm(z_cas1 - centre, axis=1)
    print("\nLatent : distance au centre du nuage d'entraînement (norme de z − centre)")
    print(f"  profils de test PicketMarche  : médiane {np.median(dist_unit):.2f}, "
          f"95e centile {np.percentile(dist_unit, 95):.2f}")
    print(f"  paires CAS1                   : médiane {np.median(dist_cas1):.2f}, "
          f"95e centile {np.percentile(dist_cas1, 95):.2f}")

    fig, (ax, ax_h) = plt.subplots(1, 2, figsize=(15, 6), gridspec_kw={"width_ratios": [1.2, 1]})
    for nom_type, couleur in [("marche", "tab:blue"), ("picket", "tab:red"),
                              ("picket_marche", "tab:green")]:   # ← PicketMarche
        masque = type_profil == nom_type
        ax.scatter(proj_unit[masque, 0], proj_unit[masque, 1], s=6, alpha=0.3, color=couleur,
                   label=f"test {nom_type}")
    ax.scatter(proj_cas1[:, 0], proj_cas1[:, 1], s=14, color="black", marker="x",
               label=f"paires CAS1 ({NB_GROUPES_LATENT} groupes)")
    ax.set_xlabel(f"axe 1 de l'ACP ({part[0]:.0f} %)")
    ax.set_ylabel(f"axe 2 de l'ACP ({part[1]:.0f} %)")
    ax.set_title("Pulses CAS1 entiers encodés dans le latent PicketMarche")
    ax.legend(markerscale=2)
    ax.grid(alpha=0.3)

    bornes = np.linspace(0, max(dist_unit.max(), dist_cas1.max()), 40)
    ax_h.hist(dist_unit, bins=bornes, alpha=0.6, density=True, label="profils de test PicketMarche")
    ax_h.hist(dist_cas1, bins=bornes, alpha=0.6, density=True, color="black", label="paires CAS1")
    ax_h.set_xlabel("distance au centre du latent (toutes dimensions)")
    ax_h.set_ylabel("densité")
    ax_h.set_title("Les paires CAS1 sont-elles dans le nuage ?")
    ax_h.legend()
    ax_h.grid(alpha=0.3)
    finir_figure(fig, "3_latent_cas1.png")

    np.savez(os.path.join(DOSSIER_BRUT, f"resultats_pulse_{INDICE_PULSE}.npz"),
             temps_ns=temps, original=pulse * facteur, generes=generes * facteur,
             reconstruits=reconstruits * facteur, vraies_variations=vraies_variations * facteur,
             z_cas1=z_cas1, groupes_cas1=groupes)


if __name__ == "__main__":
    main()
