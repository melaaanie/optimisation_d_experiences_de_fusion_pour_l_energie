"""
U-Net 1D : pour chaque point d'une courbe, le réseau donne
    - sortie "motif"     : le motif de la zone qui contient le point (RIEN, PICKET, PLATEAU, ...)
    - sortie "frontiere" : la probabilité qu'une limite de zone passe par ce point

La 2e sortie règle le problème de deux zones identiques qui se suivent (PLATEAU 80 TW puis PLATEAU
380 TW) : la segmentation seule y voit UNE zone PLATEAU, la carte des frontières y met un pic.
Les zones sont ensuite découpées aux pics de frontière ET aux changements de motif (segmenter()).

Entrée du réseau : la courbe ramenée sur NB_POINTS points entre 0 et la fin du signal, puissance
divisée par son maximum -> le réseau ne voit que la FORME (durée et puissance quelconques).

Lancement :  python unet_segmentation.py  [--base ./base] [--epochs 60]
             (créer la base avant :  python generer_base.py)
Sortie    :  ./modele/unet.keras  + loss.png + exemples_validation.png
"""
import argparse
import json
from pathlib import Path
import numpy as np
from scipy.signal import find_peaks

from motifs import MOTIFS, MOTIF_VIDE, recette_vers_zones

DOSSIER_SCRIPT = Path(__file__).resolve().parent
NB_POINTS = 1024          # divisible par 16 (4 réductions par 2)
SIGMA_FRONTIERE = 2.0     # largeur (en points) du pic de frontière à apprendre
SEUIL_FRONTIERE = 0.35    # hauteur minimale d'un pic de frontière
LONGUEUR_MIN = 4          # une zone de moins de LONGUEUR_MIN points est fusionnée à sa voisine
DISTANCE_FUSION = 12      # deux coupures à moins de 12 points (~1 % de la courbe) n'en font qu'une
GRAINE = 42


# ==============================================================================
# 1. ENTRÉE DU RÉSEAU (identique à l'entraînement et sur un vrai shot)
# ==============================================================================
def fenetre(temps, puissance):
    """
    Grille régulière de NB_POINTS points entre 0 et la fin du signal (+3 %).
    Fin du signal = dernier point au-dessus d'un seuil : 0,1 % du max, ou 3 fois le niveau du bruit
    s'il y en a (estimé sur les différences entre points voisins), sinon le bruit de la traîne
    serait pris pour du signal.
    """
    puissance = np.asarray(puissance, dtype=float)
    bruit = 1.4826 * np.median(np.abs(np.diff(puissance))) / np.sqrt(2)
    lisse = np.convolve(puissance, np.ones(5) / 5, mode="same")
    utiles = np.nonzero(lisse > max(1e-3 * np.max(puissance), 3 * bruit))[0]
    t_der = float(temps[utiles[-1]])
    t_fin = t_der + 0.03 * (t_der - float(temps[0])) + 1e-9
    grille = np.linspace(0.0, t_fin, NB_POINTS)
    return grille, np.interp(grille, temps, puissance, left=0.0, right=0.0)


def entree_reseau(p_grille):
    """(N, NB_POINTS) -> (N, NB_POINTS, 4) : P/Pmax, log(P/Pmax), et leurs pentes."""
    p_grille = np.atleast_2d(p_grille).astype(np.float64)
    pn = p_grille / np.max(p_grille, axis=1, keepdims=True)
    lg = (np.log10(pn + 1e-3) + 3.0) / 3.0
    pente = lambda x: np.tanh(np.gradient(x, axis=1) * NB_POINTS / 20.0)
    return np.stack([pn, lg, pente(pn), pente(lg)], axis=-1).astype(np.float32)


def cibles(zones, grille):
    """Étiquette de motif de chaque point + carte des frontières (pics gaussiens)."""
    lab = np.zeros(NB_POINTS, dtype=np.int32)
    front = np.zeros(NB_POINTS, dtype=np.float32)
    idx = np.arange(NB_POINTS)
    pas = grille[1] - grille[0]
    for z in zones:
        lab[(grille > z["t_debut"]) & (grille <= z["t_fin"])] = MOTIFS.index(z["motif"])
        for tb in (z["t_debut"], z["t_fin"]):
            u = tb / pas
            front = np.maximum(front, np.exp(-0.5 * ((idx - u) / SIGMA_FRONTIERE) ** 2))
    return lab, front


# ==============================================================================
# 2. LE U-NET 1D (deux sorties)
# ==============================================================================
def construire_unet(nb_canaux, nb_motifs, poids_classes):
    import keras
    from keras import layers, ops

    def bloc(x, f):
        for _ in range(2):
            x = layers.Conv1D(f, 7, padding="same", use_bias=False)(x)
            x = layers.BatchNormalization()(x)
            x = layers.Activation("relu")(x)
        return x

    entree = keras.Input(shape=(NB_POINTS, nb_canaux))
    c1 = bloc(entree, 32)
    c2 = bloc(layers.MaxPooling1D(2)(c1), 48)
    c3 = bloc(layers.MaxPooling1D(2)(c2), 64)
    c4 = bloc(layers.MaxPooling1D(2)(c3), 96)
    x = bloc(layers.MaxPooling1D(2)(c4), 128)
    # Fond du U : convolutions dilatées -> le réseau voit toute la courbe (contexte global)
    for d in (2, 4, 8):
        x = layers.Add()([x, layers.Conv1D(128, 5, dilation_rate=d, padding="same", activation="relu")(x)])
    for skip, f in ((c4, 96), (c3, 64), (c2, 48), (c1, 32)):
        x = bloc(layers.Concatenate()([layers.UpSampling1D(2)(x), skip]), f)

    motif = layers.Conv1D(nb_motifs, 1, activation="softmax", name="motif")(x)
    frontiere = layers.Reshape((NB_POINTS,), name="frontiere")(layers.Conv1D(1, 1, activation="sigmoid")(x))
    modele = keras.Model(entree, {"motif": motif, "frontiere": frontiere}, name="UNet1D")

    w = ops.convert_to_tensor(np.asarray(poids_classes, dtype=np.float32))

    def perte_motif(y_vrai, y_pred):
        # les motifs rares (picket, ...) ont plus de poids, sinon le réseau les ignore
        ce = keras.losses.sparse_categorical_crossentropy(y_vrai, y_pred)
        return ops.mean(ce * ops.take(w, ops.cast(y_vrai, "int32")))

    def perte_frontiere(y_vrai, y_pred):
        # les points de frontière sont rares : poids 1 + 20 × cible
        bce = ops.binary_crossentropy(y_vrai, y_pred)
        return ops.mean(bce * (1.0 + 20.0 * y_vrai))

    modele.compile(optimizer=keras.optimizers.Adam(1e-3),
                   loss={"motif": perte_motif, "frontiere": perte_frontiere},
                   loss_weights={"motif": 1.0, "frontiere": 1.0})
    return modele


# ==============================================================================
# 3. DES SORTIES DU RÉSEAU AUX ZONES
# ==============================================================================
def decoder(proba, front, grille):
    """
    proba (NB_POINTS, nb_motifs), front (NB_POINTS,) -> zones [{"motif", "t_debut", "t_fin"}, ...]
    Coupures = pics de la carte des frontières + changements de motif (s'il n'y a pas de pic tout près).
    """
    lab = np.argmax(proba, axis=1)
    pics, _ = find_peaks(np.r_[0.0, front, 0.0], height=SEUIL_FRONTIERE, distance=LONGUEUR_MIN)
    pics = pics - 1
    # position fine du pic (parabole sur 3 points), en indice fractionnaire
    candidats = []                       # (position, force) : pics de frontière et changements de motif
    for k in pics:
        u = float(k)
        if 0 < k < NB_POINTS - 1:
            a, b, c = front[k - 1], front[k], front[k + 1]
            if a - 2 * b + c < 0:
                u = k + 0.5 * (a - c) / (a - 2 * b + c)
        candidats.append((u, float(front[k])))
    for c in np.nonzero(lab[1:] != lab[:-1])[0] + 1:
        candidats.append((c - 0.5, 0.0))
    # Coupures trop proches (le réseau hésite sur la position exacte) -> une seule, la plus nette
    candidats.sort()
    groupes = []
    for u, force in candidats:
        if groupes and u - groupes[-1][-1][0] <= DISTANCE_FUSION:
            groupes[-1].append((u, force))
        else:
            groupes.append([(u, force)])
    bornes = [(i, max(g, key=lambda x: x[1])[0]) for i, g in enumerate(groupes)]

    # segments [debut, fin[ en indices, motif = moyenne des probabilités sur le segment
    debuts = [0] + [int(np.ceil(u)) for _, u in bornes]
    fins = [int(np.ceil(u)) for _, u in bornes] + [NB_POINTS]
    pos = [-0.5] + [u for _, u in bornes] + [NB_POINTS - 0.5]
    segments = []
    for i, (a, b) in enumerate(zip(debuts, fins)):
        if b <= a:
            continue
        m = int(np.argmax(proba[a:b].mean(axis=0)))
        segments.append({"m": m, "a": a, "b": b, "u0": pos[i], "u1": pos[i + 1]})

    # segments trop courts -> absorbés par le voisin le plus long
    i = 0
    while i < len(segments) and len(segments) > 1:
        s = segments[i]
        if s["b"] - s["a"] < LONGUEUR_MIN:
            j = i - 1 if i > 0 and (i == len(segments) - 1 or
                                   segments[i - 1]["b"] - segments[i - 1]["a"] >= segments[i + 1]["b"] - segments[i + 1]["a"]) else i + 1
            v = segments[j]
            v["a"], v["b"] = min(v["a"], s["a"]), max(v["b"], s["b"])
            v["u0"], v["u1"] = min(v["u0"], s["u0"]), max(v["u1"], s["u1"])
            segments.pop(i)
            i = 0
            continue
        i += 1

    # deux segments voisins de même motif sans pic de frontière entre eux -> une seule zone
    # (deux PICKET collés -> toujours une seule zone : un shot n'a jamais deux pickets collés)
    fusion = [segments[0]]
    for s in segments[1:]:
        p = fusion[-1]
        if s["m"] == p["m"] and (MOTIFS[s["m"]] == "PICKET" or front[max(0, s["a"] - 2):s["a"] + 2].max() < SEUIL_FRONTIERE):
            p["b"], p["u1"] = s["b"], s["u1"]
        else:
            fusion.append(s)

    pas = grille[1] - grille[0]
    temps = lambda u: float(np.clip(u, 0.0, NB_POINTS - 1) * pas)
    return [{"motif": MOTIFS[s["m"]], "t_debut": round(temps(s["u0"]), 5), "t_fin": round(temps(s["u1"]), 5)}
            for s in fusion if MOTIFS[s["m"]] != MOTIF_VIDE]


def charger_modele(dossier=DOSSIER_SCRIPT / "modele"):
    import keras
    return keras.models.load_model(Path(dossier) / "unet.keras", compile=False)


def segmenter(modele, temps, puissance):
    """Shot (temps ns, puissance TW) -> zones, + sorties brutes du réseau pour les tracés."""
    grille, pg = fenetre(temps, puissance)
    sortie = modele.predict(entree_reseau(pg), verbose=0)
    proba, front = np.asarray(sortie["motif"][0]), np.asarray(sortie["frontiere"][0])
    return decoder(proba, front, grille), {"grille": grille, "proba": proba, "frontiere": front}


# ==============================================================================
# 4. ENTRAÎNEMENT
# ==============================================================================
def preparer_base(dossier_base):
    d = np.load(Path(dossier_base) / "base_geom.npz")
    recettes = json.loads((Path(dossier_base) / "recettes.json").read_text(encoding="utf-8"))
    courbes, t_max = d["courbes"], d["t_max"]
    n = len(recettes)
    PG = np.zeros((n, NB_POINTS), dtype=np.float32)
    L = np.zeros((n, NB_POINTS), dtype=np.int32)
    F = np.zeros((n, NB_POINTS), dtype=np.float32)
    zones = []
    for i in range(n):
        temps = np.linspace(0.0, t_max[i], courbes.shape[1])
        grille, PG[i] = fenetre(temps, courbes[i])
        zones.append(recette_vers_zones(recettes[i]))
        L[i], F[i] = cibles(zones[i], grille)
        zones[i] = (zones[i], grille)
    return PG, L, F, zones


def bruiter(PG, rng):
    """Augmentation : la moitié des courbes reçoit un bruit de 0 à 1,5 % du maximum."""
    PG = PG.copy()
    choisies = rng.random(len(PG)) < 0.5
    niveau = rng.uniform(0.0, 0.015, size=(len(PG), 1)) * PG.max(axis=1, keepdims=True)
    PG[choisies] += (niveau * rng.standard_normal(PG.shape))[choisies]
    return np.clip(PG, 0.0, None)


def evaluer(modele, X, L, zones_vraies, nb_tracer=0, fichier=None, PG=None):
    sortie = modele.predict(X, batch_size=64, verbose=0)
    proba, front = np.asarray(sortie["motif"]), np.asarray(sortie["frontiere"])
    L_pred = proba.argmax(-1)
    print(f"  points bien étiquetés : {100 * np.mean(L_pred == L):.2f} %")
    for m, nom in enumerate(MOTIFS):
        if (L == m).any():
            print(f"     {nom:<16} {100 * np.mean(L_pred[L == m] == m):6.2f} %")
    bonnes, erreurs, rep_ok, rep_tot = 0, [], 0, 0
    predites = []
    for i, (zv, grille) in enumerate(zones_vraies):
        zp = decoder(proba[i], front[i], grille)
        predites.append(zp)
        seq_ok = [z["motif"] for z in zp] == [z["motif"] for z in zv]
        bonnes += seq_ok
        if seq_ok:
            erreurs += [abs(a[k] - b[k]) for a, b in zip(zp, zv) for k in ("t_debut", "t_fin")]
        nb_rep = sum(a["motif"] == b["motif"] and abs(a["t_fin"] - b["t_debut"]) < 1e-6 for a, b in zip(zv, zv[1:]))
        if nb_rep:
            rep_tot += 1
            rep_ok += seq_ok
    print(f"  séquence de zones exacte : {100 * bonnes / len(zones_vraies):.1f} % des courbes")
    if rep_tot:
        print(f"     dont courbes avec 2 zones identiques qui se suivent : {100 * rep_ok / rep_tot:.1f} % ({rep_tot} courbes)")
    if erreurs:
        print(f"  erreur sur les limites (séquences exactes) : médiane {np.median(erreurs) * 1e3:.0f} ps, "
              f"90 % < {np.percentile(erreurs, 90) * 1e3:.0f} ps")
    if nb_tracer and fichier is not None:
        tracer_exemples(PG[:nb_tracer], [z for z in zones_vraies[:nb_tracer]], predites[:nb_tracer],
                        front[:nb_tracer], fichier)


def tracer_exemples(PG, zones_vraies, zones_predites, front, fichier):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from motifs import COULEURS
    fig, axes = plt.subplots(len(PG), 1, figsize=(12, 2.2 * len(PG)))
    for ax, pg, (zv, grille), zp, fr in zip(axes, PG, zones_vraies, zones_predites, front):
        for z in zp:
            ax.axvspan(z["t_debut"], z["t_fin"], color=COULEURS[z["motif"]], alpha=0.45, lw=0)
        for z in zv:
            for tb in (z["t_debut"], z["t_fin"]):
                ax.axvline(tb, color="black", ls="--", lw=0.8)
        ax.plot(grille, pg / pg.max(), color="black", lw=1.4)
        ax.plot(grille, fr, color="crimson", lw=0.9, alpha=0.8)
        ax.set_yticks([])
        ok = [z["motif"] for z in zp] == [z["motif"] for z in zv]
        ax.set_title(("OK  " if ok else "FAUX  ") + " → ".join(z["motif"] for z in zp), fontsize=8, loc="left")
    axes[-1].set_xlabel("Temps (ns)   [couleurs = zones prédites, tirets = vraies limites, rouge = carte des frontières]")
    fig.tight_layout()
    fig.savefig(fichier, dpi=110)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--base", type=Path, default=DOSSIER_SCRIPT / "base")
    parser.add_argument("--sortie", type=Path, default=DOSSIER_SCRIPT / "modele")
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--evaluer-seulement", action="store_true",
                        help="ne pas entraîner : réévaluer modele/unet.keras sur les courbes de validation")
    args = parser.parse_args()
    args.sortie.mkdir(parents=True, exist_ok=True)

    import keras
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    keras.utils.set_random_seed(GRAINE)
    rng = np.random.default_rng(GRAINE)

    PG, L, F, zones = preparer_base(args.base)
    idx = rng.permutation(len(PG))
    n_va = int(0.15 * len(idx))
    i_va, i_tr = idx[:n_va], idx[n_va:]
    print(f"{len(i_tr)} courbes d'entraînement | {len(i_va)} de validation")

    X_tr = entree_reseau(bruiter(PG[i_tr], rng))
    X_va = entree_reseau(PG[i_va])
    if args.evaluer_seulement:
        print("\nValidation :")
        evaluer(charger_modele(args.sortie), X_va, L[i_va], [zones[i] for i in i_va], nb_tracer=8,
                fichier=args.sortie / "exemples_validation.png", PG=PG[i_va])
        return
    freq = np.bincount(L[i_tr].ravel(), minlength=len(MOTIFS)) / L[i_tr].size
    poids = 1.0 / np.sqrt(freq + 1e-4)
    poids /= np.sum(poids * freq)

    modele = construire_unet(X_tr.shape[-1], len(MOTIFS), poids)
    print(f"U-Net : {modele.count_params():,} paramètres")
    hist = modele.fit(
        X_tr, {"motif": L[i_tr], "frontiere": F[i_tr]},
        validation_data=(X_va, {"motif": L[i_va], "frontiere": F[i_va]}),
        epochs=args.epochs, batch_size=args.batch, verbose=2,
        callbacks=[keras.callbacks.EarlyStopping(monitor="val_loss", patience=12, restore_best_weights=True),
                   keras.callbacks.ReduceLROnPlateau(monitor="val_loss", patience=5, factor=0.5, min_lr=1e-5),
                   keras.callbacks.CSVLogger(args.sortie / "historique.csv")])    # suivi pendant l'entraînement
    modele.save(args.sortie / "unet.keras")

    fig, ax = plt.subplots(figsize=(7, 4))
    for cle, style in (("loss", "-"), ("val_loss", "--"), ("motif_loss", "-"), ("frontiere_loss", "-")):
        if cle in hist.history:
            ax.plot(hist.history[cle], ls=style, label=cle)
    ax.set_yscale("log"); ax.set_xlabel("Époque"); ax.grid(alpha=0.3); ax.legend()
    fig.tight_layout(); fig.savefig(args.sortie / "loss.png", dpi=130); plt.close(fig)

    print("\nValidation :")
    evaluer(modele, X_va, L[i_va], [zones[i] for i in i_va], nb_tracer=8,
            fichier=args.sortie / "exemples_validation.png", PG=PG[i_va])
    print(f"Modèle sauvegardé : {(args.sortie / 'unet.keras').resolve()}")


if __name__ == "__main__":
    main()
