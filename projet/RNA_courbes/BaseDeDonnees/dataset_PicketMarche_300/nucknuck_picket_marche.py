# BaseDeDonnees/dataset_PicketMarche_300/nucknuck_picket_marche.py
#
# Nucknuck de pulses « picket / marche / picket + marche », sur le MÊME axe de temps que CAS1
# (0 à 16,46 ns, 512 points après createur_dataset.py). Un pulse CAS1 entier peut donc être donné
# directement au réseau entraîné sur ce dataset.
#
# Trois types de pulses :
#   picket         0 TW | pic (super-gaussienne) | 0 TW
#   marche         0 TW | saut brusque de 0 à p_max en t1 | p_max jusqu'à la fin
#   picket_marche  les deux : un picket au début, puis une marche plus loin
#
#     picket_marche :  ·∧·························┌───────────────
#                      0  t_pic                    t1            DUREE
#
# Le picket est celui du nucknuck CAS1, en plus souple : super-gaussienne d'ordre m (m = 2 :
# gaussienne, m grand : sommet plat). Il peut être placé tout au début du tir, comme dans CAS1.
# La marche est celle du choc de CAS1 (saut brusque, puis lissage).
# Option AVEC_EXTINCTION : la puissance retombe à 0 à t1 + duree_palier (comme la fin d'un pulse
# CAS1). Désactivée par défaut : la marche reste alors à p_max jusqu'à la fin de la fenêtre.
#
# Génération à deux niveaux, comme les autres nucknuck :
#   - grossier : pour chaque type, NB_FAMILLES_PAR_TYPE parents tirés par hypercube latin ;
#   - raffiné : pour chaque parent, NB_PROFILS_RAFFINES variantes du MÊME type, autour du parent.
# Les temps (t_pic, t1) varient d'un nombre fixe de ns (DECALAGES_*), et non d'un pourcentage :
# un picket à 0,3 ns et une marche à 13 ns bougent alors de la même façon en temps.
# Les autres paramètres varient d'un pourcentage (AMPLITUDES_*).
#
# Sortie : RES/rep_XXXX/{shot.dat, parametres.json, raffines/rep_YYYY/...} puis
# dataset_PicketMarche.npy, construit par ../createur_dataset.py (même format que les autres
# datasets). Le type de chaque famille est dans dataset["provenance_groupes"][i]["parametres_grossiers"]["type"].
#
# Lancement : python BaseDeDonnees/dataset_PicketMarche_300/nucknuck_picket_marche.py

import json
import shutil
import sys
from pathlib import Path

import numpy as np
from scipy.stats import qmc

DOSSIER_SCRIPT = Path(__file__).resolve().parent
DOSSIER_RES = DOSSIER_SCRIPT / "RES"
CAS = "PicketMarche"

NB_FAMILLES_PAR_TYPE = 100   # 3 types × 100 = 300 familles
NB_PROFILS_RAFFINES = 20
NB_POINTS_GENERATION = 1000
SMOOTHING = 40               # même lissage qu'en CAS1
GRAINE = 42

DUREE = 16.462058824501696   # ns : fin de l'axe de temps de CAS1 (mêmes 512 points après createur_dataset)
AVEC_EXTINCTION = False      # True : la marche retombe à 0 après duree_palier

# Paramètres au centre de la génération grossière (temps en ns, puissances en TW)
PICKET = dict(t_pic=1.0, p_pic=50.0, fwhm=0.25, m=4.0)
MARCHE = dict(t1=9.0, p_max=250.0)
if AVEC_EXTINCTION:
    MARCHE["duree_palier"] = 1.5
CENTRES_TYPES = {
    "picket": dict(PICKET),
    "marche": dict(MARCHE),
    "picket_marche": dict(PICKET, **MARCHE),
}
TYPES = list(CENTRES_TYPES)

# Décalages des temps, en ns (± valeur)
DECALAGES_GROSSIERS = dict(t_pic=0.8, t1=4.5)      # t_pic de 0,2 à 1,8 ns ; t1 de 4,5 à 13,5 ns
DECALAGES_RAFFINES = dict(t_pic=0.05, t1=0.2)
# Autres paramètres, en pourcentage (50.0 = ±50 %)
AMPLITUDES_GROSSIERES = dict(p_pic=90.0, fwhm=40.0, m=50.0, p_max=50.0, duree_palier=50.0)
AMPLITUDES_RAFFINEES = dict(p_pic=10.0, fwhm=10.0, m=10.0, p_max=10.0, duree_palier=10.0)


# --------- Fonctions spéciales ---------

def picket(t, t_pic, p_pic, fwhm, m):
    """Super-gaussienne d'ordre m et de largeur à mi-hauteur fwhm (m = 2 : gaussienne).
    np.abs : m n'est pas forcément entier."""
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
    """Renvoie (temps en ns, puissance en TW) sur [0, DUREE]."""
    p = params
    temps = np.linspace(0, DUREE, NB_POINTS_GENERATION)
    puissance = np.zeros_like(temps)
    if "picket" in p["type"]:
        puissance += picket(temps, p["t_pic"], p["p_pic"], p["fwhm"], p["m"])
    if "marche" in p["type"]:
        palier = temps > p["t1"]
        if AVEC_EXTINCTION:
            palier &= temps <= p["t1"] + p["duree_palier"]
        puissance[palier] += p["p_max"]
    puissance[0] = 0.0                                 # le tir commence à 0 TW, comme CAS1
    return temps, lisser(puissance)


def valide(p):
    """Rejette les combinaisons incohérentes."""
    ok = True
    if "picket" in p["type"]:
        ok = ok and p["p_pic"] > 0 and p["fwhm"] > 0 and 2.0 <= p["m"] <= 8.0
        ok = ok and p["fwhm"] < p["t_pic"] < DUREE - 3 * p["fwhm"]   # le pic peut toucher le début du tir
    if "marche" in p["type"]:
        ok = ok and p["p_max"] > 0 and 0.5 < p["t1"] < DUREE - 1.0
        if AVEC_EXTINCTION:
            ok = ok and p["duree_palier"] > 0.2 and p["t1"] + p["duree_palier"] < DUREE - 0.5
    if p["type"] == "picket_marche":
        ok = ok and p["t_pic"] + 2 * p["fwhm"] < p["t1"] - 0.5    # picket bien avant la marche
    return ok


def echantillonner(centre, nombre, decalages, amplitudes, graine):
    """Hypercube latin : temps décalés de ± decalages (ns), le reste de ± amplitudes (%)."""
    noms = [n for n in centre if n != "type" and (decalages.get(n, 0) > 0 or amplitudes.get(n, 0) > 0)]
    moteur = qmc.LatinHypercube(d=len(noms), seed=graine)
    resultat = []
    for _ in range(100):
        for ligne in moteur.random(n=nombre - len(resultat)):
            p = dict(centre)
            for nom, u in zip(noms, ligne):
                if nom in decalages:
                    p[nom] += (2 * float(u) - 1) * decalages[nom]
                else:
                    p[nom] += (2 * float(u) - 1) * abs(centre[nom]) * amplitudes[nom] / 100.0
            if valide(p):
                resultat.append(p)
        if len(resultat) == nombre:
            return resultat
    raise ValueError(f"Plages incompatibles pour le type {centre['type']} : réduire les amplitudes.")


def sauvegarder(dossier, params):
    temps, puissance = pulse(params)
    if not np.isfinite(puissance).all():
        raise ValueError(f"Profil non fini : {dossier}")
    dossier.mkdir(parents=True, exist_ok=True)
    np.savetxt(dossier / "shot.dat", np.column_stack((temps * 1e-9, puissance)))
    (dossier / "parametres.json").write_text(json.dumps(params, indent=2), encoding="utf-8")


def main():
    familles = []
    for k, nom_type in enumerate(TYPES):
        centre = dict(type=nom_type, **CENTRES_TYPES[nom_type])
        parents = echantillonner(centre, NB_FAMILLES_PAR_TYPE, DECALAGES_GROSSIERS,
                                 AMPLITUDES_GROSSIERES, GRAINE + 1000 * k)
        for i, parent in enumerate(parents):
            raffines = echantillonner(parent, NB_PROFILS_RAFFINES, DECALAGES_RAFFINES,
                                      AMPLITUDES_RAFFINEES, GRAINE + 1000 * k + i + 1)
            familles.append((parent, raffines))

    if DOSSIER_RES.is_symlink():
        raise ValueError("RES ne doit pas être un lien symbolique.")
    if DOSSIER_RES.exists():
        shutil.rmtree(DOSSIER_RES)
    DOSSIER_RES.mkdir()
    print(f"[1/3] Génération : {len(TYPES)} types × {NB_FAMILLES_PAR_TYPE} familles × "
          f"{NB_PROFILS_RAFFINES} variantes", flush=True)
    for i, (parent, raffines) in enumerate(familles, 1):
        dossier = DOSSIER_RES / f"rep_{i:04d}"
        sauvegarder(dossier, parent)
        for j, variante in enumerate(raffines, 1):
            sauvegarder(dossier / "raffines" / f"rep_{j:04d}", variante)
        if i % NB_FAMILLES_PAR_TYPE == 0:
            print(f"  {i}/{len(familles)} familles ({parent['type']} terminé)", flush=True)
    (DOSSIER_RES / "generation.json").write_text(json.dumps(dict(
        types=TYPES, nb_familles_par_type=NB_FAMILLES_PAR_TYPE, nb_raffines=NB_PROFILS_RAFFINES,
        graine=GRAINE, duree=DUREE, avec_extinction=AVEC_EXTINCTION, centres_types=CENTRES_TYPES,
        decalages_grossiers_ns=DECALAGES_GROSSIERS, decalages_raffines_ns=DECALAGES_RAFFINES,
        amplitudes_grossieres_pourcent=AMPLITUDES_GROSSIERES,
        amplitudes_raffinees_pourcent=AMPLITUDES_RAFFINEES,
    ), indent=2), encoding="utf-8")

    print("[2/3] Création du dataset sur un axe temporel commun", flush=True)
    sys.path.insert(0, str(DOSSIER_SCRIPT.parent))
    from createur_dataset import creer_dataset_hierarchique
    fichier = creer_dataset_hierarchique(DOSSIER_SCRIPT, CAS)
    print(f"[3/3] Terminé : {fichier}", flush=True)


if __name__ == "__main__":
    main()
