"""
CNN de SEGMENTATION 1D : pour chaque point de la courbe, le réseau prédit à quel MOTIF il appartient.

    courbe (1024 points) -> U-Net 1D -> 1024 étiquettes (RIEN, PICKET, RAMPE_PIED, KIDDER, ...)

Ensuite, les paramètres se lisent directement sur la sortie :
    - les TEMPS     = les endroits où l'étiquette change (ex. fin du KIDDER = t_debut_plateau_fin)
    - les PUISSANCES = le niveau de la courbe dans chaque zone (ex. niveau du PLATEAU_FIN)

Avantage : le réseau apprend à quoi ressemble LOCALEMENT chaque motif, pas "le 3e paramètre du cas 1".
Une courbe avec un autre enchaînement donnera simplement une autre suite d'étiquettes.

Les étiquettes "vraies" sont calculées à partir de parametres.json, avec exactement les mêmes
limites que la fonction nucknuck() de nucknuck_Choc_CAS1.py.

Lancement :  python cnn_segmentation.py        (options : --epochs 200  --sans-affichage)
"""
import argparse
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import keras
from keras import layers

from cnn2 import charger_avec_cache, preparer_entree, STRUCTURE_SEQUENCE, NB_POINTS_COURBE

DOSSIER_SORTIE = Path("./resultats_cnn_segmentation")
CACHE = Path("./resultats_sequence_res/cache_RES.npz")   # même cache que cnn2.py / cnn_simple.py
GRAINE = 42
keras.utils.set_random_seed(GRAINE)

# ==============================================================================
# 1. LES MOTIFS
# ==============================================================================
MOTIFS = ["RIEN", "PICKET", "RAMPE_PIED", "KIDDER", "PLATEAU_FIN", "PALIER_AVT_CHOC", "CHOC"]
NB_MOTIFS = len(MOTIFS)
# RIEN en gris neutre, puis une couleur fixe par motif (toujours la même d'une figure à l'autre)
COULEURS = ["#d9d8d4", "#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#6250d6"]


def params_du_dossier(Y_params_un):
    """Remet la matrice (8, 4) du cache sous forme de dictionnaire {nom: valeur}."""
    d = {}
    for e, (_, cles) in enumerate(STRUCTURE_SEQUENCE):
        for j, cle in enumerate(cles):
            if cle is not None:
                d[cle] = float(Y_params_un[e, j])
    return d


def etiquettes_vraies(p, axe_temps):
    """
    Étiquette de chaque point, avec les mêmes conditions que nucknuck() :
        t <= t_ini ou t >= t_fin            -> RIEN
        t_ini < t <= t_picket               -> PICKET
        t_plateau < t <= t_foot             -> RAMPE_PIED      (droite de 0 à p_plateau)
        t_foot < t <= t_debut_plateau_fin   -> KIDDER          (montée arctan)
        t_debut_plateau_fin < t <= t_plateau_fin -> PLATEAU_FIN (niveau p_plateau_fin)
        t_plateau_fin < t <= t_plateau_choc -> PALIER_AVT_CHOC (niveau p_plateau_avt_choc)
        t_plateau_choc < t < t_fin          -> CHOC            (niveau p_plateau_choc)
        sinon (entre picket et rampe)       -> RIEN
    """
    t = axe_temps
    lab = np.zeros(len(t), dtype=np.int32)
    lab[(t > p["t_ini"]) & (t <= p["t_picket"])] = 1
    lab[(t > p["t_plateau"]) & (t <= p["t_foot"])] = 2
    lab[(t > p["t_foot"]) & (t <= p["t_debut_plateau_fin"])] = 3
    lab[(t > p["t_debut_plateau_fin"]) & (t <= p["t_plateau_fin"])] = 4
    lab[(t > p["t_plateau_fin"]) & (t <= p["t_plateau_choc"])] = 5
    lab[(t > p["t_plateau_choc"]) & (t < p["t_fin"])] = 6
    lab[(t <= p["t_ini"]) | (t >= p["t_fin"])] = 0
    return lab


# ==============================================================================
# 2. LECTURE DES PARAMÈTRES SUR LA SEGMENTATION
# ==============================================================================
def segments(lab):
    """Découpe une suite d'étiquettes en zones continues : [(motif, i_debut, i_fin), ...]."""
    ruptures = np.flatnonzero(np.diff(lab)) + 1
    debuts = np.r_[0, ruptures]
    fins = np.r_[ruptures, len(lab)] - 1
    return [(int(lab[a]), int(a), int(b)) for a, b in zip(debuts, fins)]


def nettoyer(lab, max_points=2):
    """
    Supprime les erreurs isolées du réseau : une zone de <= max_points points entourée du MÊME
    motif des deux côtés (A B A -> A A A).
    Une zone courte entre deux motifs DIFFÉRENTS est gardée : dans RES, un palier avant choc
    peut vraiment ne durer qu'un ou deux points.
    """
    lab = lab.copy()
    zones = segments(lab)
    for k in range(1, len(zones) - 1):
        m, a, b = zones[k]
        if b - a + 1 <= max_points and zones[k - 1][0] == zones[k + 1][0]:
            lab[a:b + 1] = zones[k - 1][0]
    return lab


# Ce qu'on mesure dépend seulement du TYPE de zone, pas de sa position dans la courbe
TYPE_ZONE = {"PICKET": "pic",
             "RAMPE_PIED": "montee", "KIDDER": "montee",
             "PLATEAU_FIN": "palier", "PALIER_AVT_CHOC": "palier", "CHOC": "palier"}


def decrire_zones(lab, courbe, axe_temps):
    """
    Description GÉNÉRIQUE d'une courbe : la liste de ses zones, dans l'ordre où elles apparaissent.
    Ne suppose ni l'ordre ni le nombre de motifs (deux plateaux -> deux zones PLATEAU_FIN).

    Chaque zone contient : motif, t_debut, t_fin, nb_points, et selon son type :
        pic    -> p_max
        montee -> p_debut, p_fin
        palier -> niveau (médiane de la zone), p_max
    Les limites sont placées au milieu entre deux points. Les zones RIEN ne sont pas listées.
    """
    dt = float(axe_temps[1] - axe_temps[0])
    zones = []
    for m, a, b in segments(nettoyer(lab)):
        if m == 0:
            continue
        nom = MOTIFS[m]
        morceau = courbe[a:b + 1]
        z = {"motif": nom, "t_debut": float(axe_temps[a]) - dt / 2, "t_fin": float(axe_temps[b]) + dt / 2,
             "nb_points": int(b - a + 1)}
        if TYPE_ZONE[nom] == "pic":
            z["p_max"] = float(np.max(morceau))
        elif TYPE_ZONE[nom] == "montee":
            z["p_debut"], z["p_fin"] = float(morceau[0]), float(morceau[-1])
            z["p_max"] = float(np.max(morceau))   # plus fiable que p_fin : le lissage de nucknuck crée un creux en fin de rampe
        else:
            z["niveau"], z["p_max"] = float(np.median(morceau)), float(np.max(morceau))
        zones.append(z)
    return zones


def afficher_zones(zones, titre):
    print(f"\n {titre}")
    for k, z in enumerate(zones, 1):
        if "niveau" in z:
            mesure = f"niveau {z['niveau']:7.2f} TW"
        elif "p_debut" in z:
            mesure = f"{z['p_debut']:6.2f} -> {z['p_fin']:6.2f} TW"
        else:
            mesure = f"max {z['p_max']:7.2f} TW"
        print(f"   {k}. {z['motif']:<16} {z['t_debut']:6.2f} -> {z['t_fin']:6.2f} ns   {mesure}")


# SEULE partie propre au cas 1 : comment les noms de parametres.json se lisent sur la liste de zones.
# (pour un autre enchaînement, on garde decrire_zones() tel quel et on change seulement cette table)
# Chaque paramètre : une liste de (motif, mesure) essayés dans l'ordre (le 2e sert si le 1er motif est absent).
CORRESPONDANCE_CAS1 = {
    "t_picket":            [("PICKET", "t_fin")],
    "t_plateau":           [("RAMPE_PIED", "t_debut")],
    "t_foot":              [("RAMPE_PIED", "t_fin")],
    "t_debut_plateau_fin": [("KIDDER", "t_fin")],
    "t_plateau_fin":       [("PLATEAU_FIN", "t_fin")],
    "t_plateau_choc":      [("PALIER_AVT_CHOC", "t_fin"), ("CHOC", "t_debut")],   # palier parfois absent
    "t_fin":               [("CHOC", "t_fin")],
    "p_plateau":           [("RAMPE_PIED", "p_max")],     # la rampe monte jusqu'à p_plateau
    "p_plateau_fin":       [("PLATEAU_FIN", "niveau")],
    "p_plateau_avt_choc":  [("PALIER_AVT_CHOC", "niveau")],
    "p_plateau_choc":      [("CHOC", "p_max")],           # le max résiste mieux au lissage des bords
}


def vers_parametres_cas1(zones):
    """
    Traduit la liste générique de zones en paramètres du cas 1 (NaN si le motif est absent).
    Si un motif apparaît plusieurs fois (ce qui n'arrive pas dans le cas 1), on prend sa plus longue zone.
    """
    plus_longue = {}
    for z in zones:
        if z["motif"] not in plus_longue or z["nb_points"] > plus_longue[z["motif"]]["nb_points"]:
            plus_longue[z["motif"]] = z
    resultat = {}
    for cle, choix in CORRESPONDANCE_CAS1.items():
        resultat[cle] = next((plus_longue[m][champ] for m, champ in choix if m in plus_longue), np.nan)
    return resultat


# ==============================================================================
# 3. LE RÉSEAU : U-NET 1D
# ==============================================================================
def bloc(x, filtres):
    x = layers.Conv1D(filtres, 5, padding="same", activation="relu")(x)
    x = layers.Conv1D(filtres, 5, padding="same", activation="relu")(x)
    return x


def construire_unet(nb_canaux):
    """
    Partie descendante : on réduit la résolution pour "voir" de grands morceaux de courbe.
    Partie montante    : on remonte à 1024 points, en recollant (skip connections) les détails
                         fins de la partie descendante -> limites précises au point près.
    """
    entree = keras.Input(shape=(NB_POINTS_COURBE, nb_canaux))
    c1 = bloc(entree, 32)                                  # 1024 points
    c2 = bloc(layers.MaxPooling1D(2)(c1), 64)              # 512
    c3 = bloc(layers.MaxPooling1D(2)(c2), 96)              # 256
    c4 = bloc(layers.MaxPooling1D(2)(c3), 128)             # 128
    fond = bloc(layers.MaxPooling1D(2)(c4), 128)           # 64

    u4 = bloc(layers.Concatenate()([layers.UpSampling1D(2)(fond), c4]), 128)
    u3 = bloc(layers.Concatenate()([layers.UpSampling1D(2)(u4), c3]), 96)
    u2 = bloc(layers.Concatenate()([layers.UpSampling1D(2)(u3), c2]), 64)
    u1 = bloc(layers.Concatenate()([layers.UpSampling1D(2)(u2), c1]), 32)
    sortie = layers.Conv1D(NB_MOTIFS, 1, activation="softmax", name="motif_par_point")(u1)

    modele = keras.Model(entree, sortie, name="UNet1D_segmentation")
    # NB : pas de metrics=["accuracy"] (bloque TF 2.18 / Keras 3.12), on la calcule à la main.
    modele.compile(optimizer=keras.optimizers.Adam(1e-3), loss="sparse_categorical_crossentropy")
    return modele


# ==============================================================================
# 4. PROGRAMME PRINCIPAL
# ==============================================================================
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dossier-res", type=Path, default=Path("./RES"))
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--sans-affichage", action="store_true")
    parser.add_argument("--sans-canal-temps", action="store_true",
                        help="Ne pas donner le temps en entrée : le réseau ne peut alors reconnaître les motifs "
                             "que par leur FORME, pas par leur position (test de généralisation)")
    args = parser.parse_args()
    sortie = Path(str(DOSSIER_SORTIE) + ("_sans_temps" if args.sans_canal_temps else ""))
    sortie.mkdir(parents=True, exist_ok=True)
    CACHE.parent.mkdir(parents=True, exist_ok=True)

    # --- Données ---
    X, _, Y_params, axe_temps, noms = charger_avec_cache(args.dossier_res, CACHE)
    P = [params_du_dossier(y) for y in Y_params]
    L = np.stack([etiquettes_vraies(p, axe_temps) for p in P])        # (N, 1024)

    rng = np.random.default_rng(GRAINE)                               # même découpage que les autres scripts
    idx = rng.permutation(len(X))
    n_tr, n_va = int(0.70 * len(X)), int(0.15 * len(X))
    i_tr, i_va, i_te = idx[:n_tr], idx[n_tr:n_tr + n_va], idx[n_tr + n_va:]
    print(f"{len(i_tr)} Train | {len(i_va)} Validation | {len(i_te)} Test")

    X_in = preparer_entree(X, float(X[i_tr].max()))   # canaux : P/max, log(1+P), temps
    if args.sans_canal_temps:
        X_in = X_in[..., :2]
    print(f"Entrée : {X_in.shape[-1]} canaux" + (" (SANS le canal temps)" if args.sans_canal_temps else ""))

    # Les motifs courts (picket, palier avant choc) ont très peu de points : on leur donne plus
    # de poids, sinon le réseau a intérêt à les ignorer.
    freq = np.bincount(L[i_tr].ravel(), minlength=NB_MOTIFS) / L[i_tr].size
    poids_motif = 1.0 / np.sqrt(freq + 1e-6)
    poids_motif /= poids_motif.mean()
    print("Proportion de points par motif :",
          ", ".join(f"{m} {100 * f:.1f}%" for m, f in zip(MOTIFS, freq)))
    SW = poids_motif[L].astype(np.float32)                            # (N, 1024)

    # --- Entraînement ---
    modele = construire_unet(X_in.shape[-1])
    print(f"U-Net 1D : {modele.count_params():,} paramètres")
    hist = modele.fit(
        X_in[i_tr], L[i_tr], sample_weight=SW[i_tr],
        validation_data=(X_in[i_va], L[i_va], SW[i_va]),
        epochs=args.epochs, batch_size=16, verbose=2,
        callbacks=[
            keras.callbacks.EarlyStopping(monitor="val_loss", patience=25, restore_best_weights=True, verbose=1),
            keras.callbacks.ReduceLROnPlateau(monitor="val_loss", patience=8, factor=0.5, min_lr=1e-5, verbose=1),
        ],
    )

    # --- Évaluation : 1) étiquettes point par point ---
    L_pred = np.argmax(modele.predict(X_in[i_te], verbose=0), axis=-1)
    L_vrai = L[i_te]
    print("\n" + "=" * 70)
    print(f" 1) MOTIF PRÉDIT POINT PAR POINT (jeu de test : {len(i_te)} courbes)")
    print("=" * 70)
    print(f" Points bien étiquetés : {100 * np.mean(L_pred == L_vrai):.2f} %")
    for m, nom in enumerate(MOTIFS):
        masque = L_vrai == m
        print(f"   {nom:<16} : {100 * np.mean(L_pred[masque] == m):6.2f} % de ses points reconnus")

    # --- Évaluation : 2) paramètres lus sur la segmentation ---
    # Étape générique (aucune hypothèse sur l'ordre) puis traduction en noms du cas 1
    courbes_te = X[i_te, :, 0]
    zones_pred = [decrire_zones(L_pred[k], courbes_te[k], axe_temps) for k in range(len(i_te))]
    zones_vrai = [decrire_zones(L_vrai[k], courbes_te[k], axe_temps) for k in range(len(i_te))]
    lus_pred = [vers_parametres_cas1(z) for z in zones_pred]
    lus_ideal = [vers_parametres_cas1(z) for z in zones_vrai]
    vrais = [P[i] for i in i_te]
    cles = list(lus_pred[0].keys())

    k_ex = int(np.argsort(np.mean(L_pred != L_vrai, axis=1))[len(i_te) // 2])   # une courbe "médiane"
    print("\n" + "=" * 70)
    print(f" EXEMPLE DE DESCRIPTION GÉNÉRIQUE : {noms[i_te[k_ex]]}")
    print("=" * 70)
    afficher_zones(zones_pred[k_ex], "Zones trouvées par le réseau :")
    afficher_zones(zones_vrai[k_ex], "Vraies zones :")

    print("\n" + "=" * 70)
    print(" 2) PARAMÈTRES LUS SUR LA SEGMENTATION (jeu de test)")
    print("=" * 70)
    print(" 'Plancher' = erreur obtenue en lisant les VRAIES étiquettes : c'est le mieux possible")
    print(" avec cette méthode (limite due à l'écart entre points, au lissage de nucknuck...).")
    print(f"\n{'Paramètre':<22} | {'MAE réseau':>12} | {'Plancher':>12} | {'Écart-type':>12} | {'Ratés':>5}")
    print("-" * 75)
    for c in cles:
        u = "ns" if c.startswith("t_") else "TW"
        v = np.array([d[c] for d in vrais])
        p = np.array([d[c] for d in lus_pred])
        i = np.array([d[c] for d in lus_ideal])
        ok = ~np.isnan(p)
        mae = np.mean(np.abs(p[ok] - v[ok])) if ok.any() else np.nan
        plancher = np.nanmean(np.abs(i - v))
        print(f"{c:<22} | {mae:9.3f} {u} | {plancher:9.3f} {u} | {v.std():9.3f} {u} | {np.sum(~ok):5d}")
    print("-" * 75)
    print(" Écart-type ≈ 0 : paramètre constant dans RES.  Ratés : motif non trouvé sur la courbe.")

    # --- Figures ---
    # Figure 1 : apprentissage
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(hist.history["loss"], lw=2, color=COULEURS[1], label="Train")
    ax.plot(hist.history["val_loss"], lw=2, ls="--", color=COULEURS[2], label="Validation")
    ax.set_yscale("log"); ax.set_xlabel("Époque"); ax.set_ylabel("Perte (entropie croisée)")
    ax.set_title("Apprentissage du U-Net"); ax.legend(); ax.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(sortie / "1_apprentissage.png", dpi=150); plt.close(fig)

    # Figure 2 : courbes coloriées par motif (meilleur / médian / pire cas du test)
    erreur = np.mean(L_pred != L_vrai, axis=1)
    ordre = np.argsort(erreur)
    cas = [(ordre[0], "Meilleur cas"), (ordre[len(ordre) // 2], "Cas médian"), (ordre[-1], "Pire cas")]
    fig, axes = plt.subplots(len(cas), 1, figsize=(12, 3.6 * len(cas)), squeeze=False)
    for ax, (k, titre) in zip(axes[:, 0], cas):
        courbe = courbes_te[k]
        # bande de fond = motif PRÉDIT
        for m, a, b in segments(L_pred[k]):
            ax.axvspan(axe_temps[a], axe_temps[b], color=COULEURS[m], alpha=0.35, lw=0)
        # traits verticaux = VRAIES limites entre motifs
        for _, a, _ in segments(L_vrai[k])[1:]:
            ax.axvline(axe_temps[a], color="#52514e", ls="--", lw=1)
        ax.plot(axe_temps, courbe, color="#1a1a19", lw=1.6)
        ax.set_yscale("symlog", linthresh=1.0)   # pour voir à la fois le plateau (~1 TW) et le choc (~400 TW)
        t_fin_vrai = vrais[k]["t_fin"]
        ax.set_xlim(0, t_fin_vrai + 0.4)
        ax.set_title(f"{titre} : {noms[i_te[k]]}  ({100 * (1 - erreur[k]):.1f} % des points bien étiquetés)")
        ax.set_xlabel("Temps (ns)"); ax.set_ylabel("Puissance (TW)")
        ax.grid(alpha=0.25)
    legende = [Patch(color=c, alpha=0.6, label=n) for c, n in zip(COULEURS, MOTIFS)]
    legende.append(plt.Line2D([], [], color="#52514e", ls="--", label="vraie limite"))
    fig.suptitle("Fond coloré = motif prédit par le réseau ; pointillés = vraies limites", y=0.995, fontsize=11)
    fig.legend(handles=legende, loc="upper center", bbox_to_anchor=(0.5, 0.97),
               ncol=len(legende), fontsize=9, frameon=False)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(sortie / "2_courbes_segmentees.png", dpi=150)
    plt.close(fig)

    # Figure 3 : paramètres lus vs vrais (seulement ceux qui varient)
    cles_var = [c for c in cles if np.std([d[c] for d in vrais]) > 1e-5]
    cols = 4; lignes = int(np.ceil(len(cles_var) / cols))
    fig, axes = plt.subplots(lignes, cols, figsize=(4 * cols, 3.6 * lignes), squeeze=False)
    for ax, c in zip(axes.ravel(), cles_var):
        v = np.array([d[c] for d in vrais]); p = np.array([d[c] for d in lus_pred])
        ax.scatter(v, p, s=22, color=COULEURS[1], edgecolors="white", linewidths=0.6)
        lim = [np.nanmin([v.min(), np.nanmin(p)]), np.nanmax([v.max(), np.nanmax(p)])]
        ax.plot(lim, lim, color="#52514e", ls="--", lw=1)
        u = "ns" if c.startswith("t_") else "TW"
        ax.set_title(f"{c}  (MAE {np.nanmean(np.abs(p - v)):.3f} {u})", fontsize=9)
        ax.set_xlabel("Vrai"); ax.set_ylabel("Lu sur la segmentation"); ax.grid(alpha=0.3)
    for ax in axes.ravel()[len(cles_var):]:
        ax.axis("off")
    fig.suptitle("Paramètres lus sur la segmentation vs vrais (jeu de test)")
    fig.tight_layout()
    fig.savefig(sortie / "3_parametres_lus_vs_vrais.png", dpi=150)
    if not args.sans_affichage:
        plt.show()
    plt.close(fig)

    modele.save(sortie / "unet_segmentation.keras")
    print(f"\nRésultats sauvegardés dans {sortie.resolve()}")


if __name__ == "__main__":
    main()
