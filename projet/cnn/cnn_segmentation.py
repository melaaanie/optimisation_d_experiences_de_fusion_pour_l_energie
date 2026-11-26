"""
U-Net 1D de SEGMENTATION : pour chaque point d'une courbe, le réseau prédit à quel MOTIF il appartient.

    courbe (NB_POINTS points) -> U-Net 1D -> NB_POINTS étiquettes

Rien n'est propre à un cas particulier : les motifs sont lus dans les données.

Données attendues, un dossier par courbe :
    dossier_res/rep_XXXX/shot.dat     deux colonnes : temps, puissance
    dossier_res/rep_XXXX/zones.json   les zones de la courbe, par exemple :
        [{"motif": "PICKET", "t_debut": 0.0, "t_fin": 0.4},
         {"motif": "CHOC",   "t_debut": 13.4, "t_fin": 14.7}]
    Temps en ns. Un point qui n'est dans aucune zone reçoit le motif "RIEN".

Lancement :  python cnn_segmentation.py      (lit ./RES ; options : --dossier-res  --epochs 200  --sans-canal-temps)
Pour le CAS 1, les zones.json s'ajoutent au RES existant avec :  python nucknuck_Choc_CAS1.py --zones-seulement
"""
import argparse
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")            # on enregistre les figures sans ouvrir de fenêtre
import matplotlib.pyplot as plt
import keras
from keras import layers

DOSSIER_SCRIPT = Path(__file__).resolve().parent
NB_POINTS = 1024       # doit être divisible par 16 (4 réductions par 2 dans le U-Net)
MOTIF_VIDE = "RIEN"
GRAINE = 42
keras.utils.set_random_seed(GRAINE)


# ==============================================================================
# 1. ENTRÉE DU U-NET
# ==============================================================================
def lire_shot(fichier):
    """Lit un shot.dat et renvoie (temps en ns, puissance en TW)."""
    d = np.loadtxt(fichier)
    t, p = d[:, 0], d[:, 1]
    t_ns = t * 1e9 if np.max(t) < 1e-3 else t
    p_tw = p / 1e12 if np.max(p) > 1e6 else p
    return t_ns, p_tw


def charger_dossier_res(dossier_res):
    """
    Lit tous les rep_*/shot.dat et rep_*/zones.json.
    Les courbes sont ramenées sur une grille de temps commune de NB_POINTS points.
    Renvoie : courbes (N, NB_POINTS), zones (liste de N listes), axe_temps (NB_POINTS,), noms (N,)
    """
    dossiers = sorted(d for d in Path(dossier_res).glob("rep_*") if d.is_dir())
    if not dossiers:
        raise FileNotFoundError(f"Aucun dossier rep_* dans {Path(dossier_res).resolve()}")

    brutes, zones, noms = [], [], []
    for rep in dossiers:
        f_dat, f_zones = rep / "shot.dat", rep / "zones.json"
        if not f_dat.is_file() or not f_zones.is_file():
            print(f"  [Ignoré] shot.dat ou zones.json manquant dans {rep.name}")
            continue
        brutes.append(lire_shot(f_dat))
        zones.append(json.loads(f_zones.read_text(encoding="utf-8")))
        noms.append(rep.name)

    t_max = max(float(t.max()) for t, _ in brutes)
    axe_temps = np.linspace(0.0, t_max, NB_POINTS, dtype=np.float32)
    courbes = np.stack([np.interp(axe_temps, t, p, left=0.0, right=0.0) for t, p in brutes]).astype(np.float32)
    print(f"{len(courbes)} courbes chargées (grille de 0 à {t_max:.2f} ns, {NB_POINTS} points)")
    return courbes, zones, axe_temps, np.array(noms)


def preparer_entree(courbes, axe_temps, p_max, avec_temps=True):
    """
    Canaux d'entrée du U-Net, chacun ramené vers [0, 1] :
        P / p_max                        -> les grandes puissances (choc)
        log(1 + P) / log(1 + p_max)      -> les petites puissances (picket, pied)
        t / t_max         (optionnel)    -> la position dans le temps
    p_max doit venir du jeu d'entraînement seul.
    """
    canaux = [courbes / p_max, np.log1p(courbes) / np.log1p(p_max)]
    if avec_temps:
        canaux.append(np.broadcast_to(axe_temps / axe_temps[-1], courbes.shape))
    return np.stack(canaux, axis=-1).astype(np.float32)        # (N, NB_POINTS, nb_canaux)


def liste_motifs(zones):
    """Tous les motifs présents dans les données, RIEN en premier (classe 0)."""
    vus = sorted({z["motif"] for zs in zones for z in zs} - {MOTIF_VIDE})
    return [MOTIF_VIDE] + vus


def etiquettes(zones_une_courbe, axe_temps, motifs):
    """Étiquette de chaque point : numéro du motif de la zone qui le contient (0 = RIEN)."""
    lab = np.zeros(len(axe_temps), dtype=np.int32)
    for z in zones_une_courbe:
        lab[(axe_temps > z["t_debut"]) & (axe_temps <= z["t_fin"])] = motifs.index(z["motif"])
    return lab


# ==============================================================================
# 2. LE U-NET 1D
# ==============================================================================
def bloc(x, filtres):
    x = layers.Conv1D(filtres, 5, padding="same", activation="relu")(x)
    x = layers.Conv1D(filtres, 5, padding="same", activation="relu")(x)
    return x


def construire_unet(nb_canaux, nb_motifs):
    """
    Partie descendante : on réduit la résolution pour "voir" de grands morceaux de courbe.
    Partie montante    : on remonte à NB_POINTS points en recollant (skip connections) les détails
                         fins de la partie descendante -> limites précises au point près.
    """
    entree = keras.Input(shape=(NB_POINTS, nb_canaux))
    c1 = bloc(entree, 32)                                  # NB_POINTS
    c2 = bloc(layers.MaxPooling1D(2)(c1), 64)              # / 2
    c3 = bloc(layers.MaxPooling1D(2)(c2), 96)              # / 4
    c4 = bloc(layers.MaxPooling1D(2)(c3), 128)             # / 8
    fond = bloc(layers.MaxPooling1D(2)(c4), 128)           # / 16

    u4 = bloc(layers.Concatenate()([layers.UpSampling1D(2)(fond), c4]), 128)
    u3 = bloc(layers.Concatenate()([layers.UpSampling1D(2)(u4), c3]), 96)
    u2 = bloc(layers.Concatenate()([layers.UpSampling1D(2)(u3), c2]), 64)
    u1 = bloc(layers.Concatenate()([layers.UpSampling1D(2)(u2), c1]), 32)
    sortie = layers.Conv1D(nb_motifs, 1, activation="softmax", name="motif_par_point")(u1)

    modele = keras.Model(entree, sortie, name="UNet1D_segmentation")
    # NB : pas de metrics=["accuracy"] (bloque TF 2.18 / Keras 3.12), on la calcule à la main.
    modele.compile(optimizer=keras.optimizers.Adam(1e-3), loss="sparse_categorical_crossentropy")
    return modele


def tracer_loss(historique, fichier):
    """Courbe de loss (entraînement et validation) au fil des époques."""
    epoques = np.arange(1, len(historique["loss"]) + 1)
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(epoques, historique["loss"], lw=2, label="Entraînement")
    ax.plot(epoques, historique["val_loss"], lw=2, ls="--", label="Validation")
    meilleure = int(np.argmin(historique["val_loss"])) + 1
    ax.axvline(meilleure, color="grey", lw=1, ls=":", label=f"Meilleure époque ({meilleure})")
    ax.set_yscale("log")
    ax.set_xlabel("Époque")
    ax.set_ylabel("Loss (entropie croisée pondérée)")
    ax.set_title("Apprentissage du U-Net")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(fichier, dpi=150)
    plt.close(fig)
    print(f"Courbe de loss : {fichier}")


# ==============================================================================
# 3. PROGRAMME PRINCIPAL : entraînement, puis sortie du U-Net sur le jeu de test
# ==============================================================================
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dossier-res", type=Path, default=DOSSIER_SCRIPT / "RES")
    parser.add_argument("--dossier-sortie", type=Path, default=DOSSIER_SCRIPT / "resultats_unet")
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--sans-canal-temps", action="store_true",
                        help="le réseau ne reconnaît alors les motifs que par leur FORME, pas par leur position")
    args = parser.parse_args()
    args.dossier_sortie.mkdir(parents=True, exist_ok=True)

    # --- Entrée ---
    courbes, zones, axe_temps, noms = charger_dossier_res(args.dossier_res)
    motifs = liste_motifs(zones)
    L = np.stack([etiquettes(z, axe_temps, motifs) for z in zones])          # (N, NB_POINTS)
    print(f"{len(motifs)} motifs : {', '.join(motifs)}")

    idx = np.random.default_rng(GRAINE).permutation(len(courbes))
    n_tr, n_va = int(0.70 * len(idx)), int(0.15 * len(idx))
    i_tr, i_va, i_te = idx[:n_tr], idx[n_tr:n_tr + n_va], idx[n_tr + n_va:]
    print(f"{len(i_tr)} Train | {len(i_va)} Validation | {len(i_te)} Test")

    X = preparer_entree(courbes, axe_temps, float(courbes[i_tr].max()), avec_temps=not args.sans_canal_temps)
    print(f"Entrée du U-Net : {X.shape}")

    # Les motifs courts ont peu de points : on leur donne plus de poids, sinon le réseau les ignore.
    freq = np.bincount(L[i_tr].ravel(), minlength=len(motifs)) / L[i_tr].size
    poids = 1.0 / np.sqrt(freq + 1e-6)
    poids /= poids.mean()
    SW = poids[L].astype(np.float32)

    # --- U-Net ---
    modele = construire_unet(X.shape[-1], len(motifs))
    print(f"U-Net 1D : {modele.count_params():,} paramètres")
    hist = modele.fit(
        X[i_tr], L[i_tr], sample_weight=SW[i_tr],
        validation_data=(X[i_va], L[i_va], SW[i_va]),
        epochs=args.epochs, batch_size=16, verbose=2,
        callbacks=[
            keras.callbacks.EarlyStopping(monitor="val_loss", patience=25, restore_best_weights=True, verbose=1),
            keras.callbacks.ReduceLROnPlateau(monitor="val_loss", patience=8, factor=0.5, min_lr=1e-5, verbose=1),
        ],
    )
    tracer_loss(hist.history, args.dossier_sortie / "loss.png")

    # --- Sortie : un motif par point ---
    probas = modele.predict(X[i_te], verbose=0)            # (N_test, NB_POINTS, nb_motifs)
    L_pred = np.argmax(probas, axis=-1)                    # (N_test, NB_POINTS)
    L_vrai = L[i_te]
    print(f"\nTest ({len(i_te)} courbes) : {100 * np.mean(L_pred == L_vrai):.2f} % des points bien étiquetés")
    for m, nom in enumerate(motifs):
        masque = L_vrai == m
        if masque.any():
            print(f"   {nom:<16} : {100 * np.mean(L_pred[masque] == m):6.2f} % de ses points reconnus")

    modele.save(args.dossier_sortie / "unet_segmentation.keras")
    np.savez(args.dossier_sortie / "sortie_test.npz", noms=noms[i_te], axe_temps=axe_temps,
             courbes=courbes[i_te], L_vrai=L_vrai, L_pred=L_pred, motifs=np.array(motifs))
    print(f"Modèle et sortie du test sauvegardés dans {args.dossier_sortie.resolve()}")


if __name__ == "__main__":
    main()
