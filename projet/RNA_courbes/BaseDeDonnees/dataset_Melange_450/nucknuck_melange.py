# BaseDeDonnees/dataset_Melange_450/nucknuck_melange.py
#
# Nucknuck de pulses « mélangés » : chaque pulse enchaîne plusieurs pickets et plusieurs marches,
# dans un ordre quelconque, avec des tailles très variées. Même axe de temps que CAS1 (0 à
# 16,46 ns, 512 points après createur_dataset.py) : un pulse CAS1 entier peut être donné
# directement au réseau.
#
# Exemples de pulses produits :
#     marche puis picket posé sur le palier      ____┌──∧──────────
#     petit picket, gros picket, marche          ·∧··Λ·······┌─────
#     marche, deuxième marche plus haute         ____┌───┌─────────
#     marche puis redescente (extinction)        ____┌─────┐_______
#     trois pickets seuls                        ·∧····∧······Λ····
#
# Motifs :
#   picket  super-gaussienne (hauteur p_pic, largeur à mi-hauteur fwhm, ordre m : 2 = gaussienne,
#           grand = sommet plat). Hauteur tirée en échelle log : petits et gros pickets aussi
#           fréquents. Un picket placé après une marche se pose sur son palier.
#   marche  saut brusque de puissance « delta » en t (lissé comme le choc de CAS1). Une marche
#           monte en général ; avec la probabilité PROBA_DESCENTE, elle redescend (une partie ou
#           tout le palier atteint : ça donne aussi des extinctions).
#
# Trois catégories, NB_FAMILLES_PAR_TYPE familles chacune (rangées dans la clé « type », pour
# rester compatibles avec les scripts du dossier 08) :
#   picket         1 à NB_PICKETS_MAX pickets, aucune marche
#   marche         1 à NB_MARCHES_MAX marches, aucun picket
#   picket_marche  au moins un picket et au moins une marche, dans n'importe quel ordre
# La suite exacte des motifs est dans la clé « composition » (ex. "marche+picket+picket"),
# et chaque motif avec ses paramètres dans « motifs ».
#
# Génération à deux niveaux, comme les autres nucknuck :
#   - grossier : un parent par famille, tiré au hasard comme décrit ci-dessus ;
#   - raffiné : NB_PROFILS_RAFFINES variantes avec la MÊME suite de motifs, chaque motif étant
#     légèrement modifié (temps de ± DECALAGES_RAFFINES ns, le reste de ± AMPLITUDES_RAFFINEES %).
#
# Sortie : RES/rep_XXXX/{shot.dat, parametres.json, raffines/rep_YYYY/...} puis
# dataset_Melange.npy, construit par ../createur_dataset.py.
#
# Lancement : python BaseDeDonnees/dataset_Melange_450/nucknuck_melange.py

import json
import shutil
import sys
from pathlib import Path

import numpy as np

DOSSIER_SCRIPT = Path(__file__).resolve().parent
DOSSIER_RES = DOSSIER_SCRIPT / "RES"
CAS = "Melange"

NB_FAMILLES_PAR_TYPE = 150   # 3 catégories × 150 = 450 familles
NB_PROFILS_RAFFINES = 20
NB_POINTS_GENERATION = 1000
SMOOTHING = 40               # même lissage qu'en CAS1
GRAINE = 42

DUREE = 16.462058824501696   # ns : fin de l'axe de temps de CAS1

# ---------- Composition des pulses ----------
NB_PICKETS_MAX = 3
NB_MARCHES_MAX = 3
T_MIN, T_MAX = 0.2, 15.5     # ns : zone où les motifs sont placés
ESPACEMENT_MIN = 0.8         # ns : écart minimal entre deux motifs voisins (parents)
ESPACEMENT_MIN_RAFFINE = 0.4 # ns : écart minimal après modification (variantes)

# ---------- Plages des parents ----------
P_PIC = (2.0, 300.0)         # TW, tirée en échelle log : petits et gros pickets
FWHM = (0.1, 0.6)            # ns
ORDRE_M = (2.0, 6.0)
DELTA_MONTEE = (20.0, 300.0) # TW, tirée en échelle log
PROBA_DESCENTE = 0.25        # proba qu'une marche (après un palier non nul) redescende
FRACTION_DESCENTE = (0.3, 1.0)   # part du palier perdue en redescendant (1 = retour à 0)

# ---------- Variations dans une famille ----------
DECALAGES_RAFFINES = dict(picket=0.05, marche=0.2)            # ns (±)
AMPLITUDES_RAFFINEES = dict(p_pic=10.0, fwhm=10.0, m=10.0, delta=10.0)   # % (±)

TYPES = ["picket", "marche", "picket_marche"]


# --------- Fonctions spéciales ---------

def picket(t, t_pic, p_pic, fwhm, m):
    """Super-gaussienne d'ordre m et de largeur à mi-hauteur fwhm (np.abs : m non entier)."""
    alpha = fwhm / (2 * (np.log(2) ** (1 / m)))
    return p_pic * np.exp(-np.abs((t - t_pic) / alpha) ** m)


def lisser(puissances):
    """Même noyau gaussien que le nucknuck CAS1. Les bords sont prolongés par leur valeur."""
    taille = SMOOTHING + 1 if SMOOTHING % 2 == 0 else SMOOTHING
    x = np.linspace(-3, 3, taille)
    noyau = np.exp(-0.5 * (x / (taille / 60)) ** 2)
    prolonge = np.pad(puissances, taille // 2, mode="edge")
    return np.clip(np.convolve(prolonge, noyau / noyau.sum(), mode="valid"), 0, None)


# --------- Pulse ---------

def pulse(params):
    """Renvoie (temps en ns, puissance en TW) sur [0, DUREE] : somme des motifs."""
    temps = np.linspace(0, DUREE, NB_POINTS_GENERATION)
    puissance = np.zeros_like(temps)
    for motif in params["motifs"]:
        if motif["fonction"] == "picket":
            puissance += picket(temps, motif["t"], motif["p_pic"], motif["fwhm"], motif["m"])
        else:
            puissance[temps > motif["t"]] += motif["delta"]
    puissance = np.clip(puissance, 0.0, None)     # une redescente complète peut laisser -1e-13
    puissance[0] = 0.0                            # le tir commence à 0 TW, comme CAS1
    return temps, lisser(puissance)


def paliers(motifs):
    """Niveau atteint après chaque marche (dans l'ordre du temps)."""
    niveau, niveaux = 0.0, []
    for motif in sorted(motifs, key=lambda m: m["t"]):
        if motif["fonction"] == "marche":
            niveau += motif["delta"]
            niveaux.append(niveau)
    return niveaux


def valide(motifs, espacement):
    temps = np.array([m["t"] for m in motifs])
    if temps.min() < T_MIN - 0.15 or temps.max() > T_MAX + 0.3:
        return False
    if len(motifs) > 1 and np.diff(np.sort(temps)).min() < espacement:
        return False
    for m in motifs:
        if m["fonction"] == "picket":
            if not (m["p_pic"] > 0 and m["fwhm"] > 0 and 2.0 <= m["m"] <= 8.0 and m["t"] > 0.5 * m["fwhm"]):
                return False
    return all(niveau >= -1e-9 for niveau in paliers(motifs))


# --------- Tirage des parents ---------

def tirer_parent(categorie, rng):
    """Un pulse parent de la catégorie donnée : nombre, ordre et tailles des motifs au hasard."""
    nb_pickets = rng.integers(1, NB_PICKETS_MAX + 1) if "picket" in categorie else 0
    nb_marches = rng.integers(1, NB_MARCHES_MAX + 1) if "marche" in categorie else 0
    fonctions = ["picket"] * nb_pickets + ["marche"] * nb_marches
    for _ in range(1000):
        temps = np.sort(rng.uniform(T_MIN, T_MAX, len(fonctions)))
        if len(temps) > 1 and np.diff(temps).min() < ESPACEMENT_MIN:
            continue
        ordre = rng.permutation(fonctions)          # n'importe quel ordre : marche puis picket, etc.
        motifs, niveau = [], 0.0
        for t, fonction in zip(temps, ordre):
            if fonction == "picket":
                motifs.append(dict(
                    fonction="picket", t=float(t),
                    p_pic=float(np.exp(rng.uniform(*np.log(P_PIC)))),
                    fwhm=float(rng.uniform(*FWHM)),
                    m=float(rng.uniform(*ORDRE_M)),
                ))
            else:
                if niveau > 0 and rng.random() < PROBA_DESCENTE:
                    delta = -niveau * rng.uniform(*FRACTION_DESCENTE)
                else:
                    delta = float(np.exp(rng.uniform(*np.log(DELTA_MONTEE))))
                niveau += delta
                motifs.append(dict(fonction="marche", t=float(t), delta=float(delta)))
        if valide(motifs, ESPACEMENT_MIN):
            return dict(type=categorie, composition="+".join(m["fonction"] for m in motifs), motifs=motifs)
    raise ValueError(f"Impossible de placer les motifs ({categorie}) : réduire ESPACEMENT_MIN.")


# --------- Variantes d'une famille ---------

def tirer_variante(parent, rng):
    """Même suite de motifs que le parent, chaque motif légèrement modifié."""
    for _ in range(1000):
        motifs = []
        for m in parent["motifs"]:
            v = dict(m)
            v["t"] = m["t"] + rng.uniform(-1, 1) * DECALAGES_RAFFINES[m["fonction"]]
            for nom in ("p_pic", "fwhm", "m", "delta"):
                if nom in m:
                    v[nom] = m[nom] * (1 + rng.uniform(-1, 1) * AMPLITUDES_RAFFINEES[nom] / 100)
            if m["fonction"] == "marche" and m["delta"] < 0:
                # une redescente ne peut pas descendre sous 0 : on la borne au palier atteint
                v["delta"] = max(v["delta"], -sum(x["delta"] for x in motifs if x["fonction"] == "marche"))
            motifs.append(v)
        meme_ordre = np.array_equal(np.argsort([m["t"] for m in motifs]),
                                    np.argsort([m["t"] for m in parent["motifs"]]))
        if meme_ordre and valide(motifs, ESPACEMENT_MIN_RAFFINE):
            return dict(parent, motifs=motifs)
    raise ValueError("Impossible de tirer une variante valide : réduire les amplitudes raffinées.")


def sauvegarder(dossier, params):
    temps, puissance = pulse(params)
    if not np.isfinite(puissance).all():
        raise ValueError(f"Profil non fini : {dossier}")
    dossier.mkdir(parents=True, exist_ok=True)
    np.savetxt(dossier / "shot.dat", np.column_stack((temps * 1e-9, puissance)))
    (dossier / "parametres.json").write_text(json.dumps(params, indent=2), encoding="utf-8")


def main():
    rng = np.random.default_rng(GRAINE)
    familles = []
    for categorie in TYPES:
        for _ in range(NB_FAMILLES_PAR_TYPE):
            parent = tirer_parent(categorie, rng)
            familles.append((parent, [tirer_variante(parent, rng) for _ in range(NB_PROFILS_RAFFINES)]))

    if DOSSIER_RES.is_symlink():
        raise ValueError("RES ne doit pas être un lien symbolique.")
    if DOSSIER_RES.exists():
        shutil.rmtree(DOSSIER_RES)
    DOSSIER_RES.mkdir()
    print(f"[1/3] Génération : {len(TYPES)} catégories × {NB_FAMILLES_PAR_TYPE} familles × "
          f"{NB_PROFILS_RAFFINES} variantes", flush=True)
    for i, (parent, variantes) in enumerate(familles, 1):
        dossier = DOSSIER_RES / f"rep_{i:04d}"
        sauvegarder(dossier, parent)
        for j, variante in enumerate(variantes, 1):
            sauvegarder(dossier / "raffines" / f"rep_{j:04d}", variante)
        if i % NB_FAMILLES_PAR_TYPE == 0:
            print(f"  {i}/{len(familles)} familles ({parent['type']} terminé)", flush=True)

    compositions = {}
    for parent, _ in familles:
        compositions[parent["composition"]] = compositions.get(parent["composition"], 0) + 1
    (DOSSIER_RES / "generation.json").write_text(json.dumps(dict(
        types=TYPES, nb_familles_par_type=NB_FAMILLES_PAR_TYPE, nb_raffines=NB_PROFILS_RAFFINES,
        graine=GRAINE, duree=DUREE, nb_pickets_max=NB_PICKETS_MAX, nb_marches_max=NB_MARCHES_MAX,
        zone_motifs_ns=[T_MIN, T_MAX], espacement_min_ns=ESPACEMENT_MIN, p_pic_tw=P_PIC, fwhm_ns=FWHM,
        ordre_m=ORDRE_M, delta_montee_tw=DELTA_MONTEE, proba_descente=PROBA_DESCENTE,
        fraction_descente=FRACTION_DESCENTE, decalages_raffines_ns=DECALAGES_RAFFINES,
        amplitudes_raffinees_pourcent=AMPLITUDES_RAFFINEES, compositions=compositions,
    ), indent=2), encoding="utf-8")
    print(f"  {len(compositions)} suites de motifs différentes", flush=True)

    print("[2/3] Création du dataset sur un axe temporel commun", flush=True)
    sys.path.insert(0, str(DOSSIER_SCRIPT.parent))
    from createur_dataset import creer_dataset_hierarchique
    fichier = creer_dataset_hierarchique(DOSSIER_SCRIPT, CAS)
    print(f"[3/3] Terminé : {fichier}", flush=True)


if __name__ == "__main__":
    main()
