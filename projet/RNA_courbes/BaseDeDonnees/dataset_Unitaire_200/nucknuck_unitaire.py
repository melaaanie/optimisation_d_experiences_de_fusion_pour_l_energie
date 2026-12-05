# BaseDeDonnees/dataset_Unitaire_200/nucknuck_unitaire.py
#
# Nucknuck des pulses « unitaires » : chaque pulse ne contient qu'UNE fonction spéciale, sur une fenêtre fixe
# de DUREE ns. Avant la fonction, la puissance est nulle ; après, elle reste à la valeur atteinte à la fin de la
# fonction :
#
#     montées :  0 TW  |  montée de 0 à p_max  |  constante p_max jusqu'à DUREE
#                0 ……… t1 ……………………………… t2 …………………………………………… DUREE
#     picket :   0 TW  |  pic gaussien  |  0 TW
#
# Les fonctions sont celles du nucknuck CAS1 (dataset_Choc_CAS1_500/nucknuck_Choc_CAS1.py) :
#   marche           saut brusque de 0 à p_max en t1 (comme le choc)
#   droite           montée linéaire de 0 à p_max entre t1 et t2
#   kidder           montée en arctangente qui passe par (t1, 0), (t_k, p_k) et (t2, p_max)
#   demi_gaussienne  montée 1 − exp(−((t − t1)/σ)^m) de 0 à p_max entre t1 et t2
#   picket           pic gaussien seul (largeur à mi-hauteur fwhm, hauteur p_pic, centré en t_pic)
# Pas de retour à 0 à la fin de la fenêtre : ce serait une deuxième fonction (une marche descendante) dans
# tous les profils. Le palier final à p_max n'est pas physique mais sert à isoler une seule fonction.
#
# Génération à deux niveaux, comme les nucknuck CAS1 et CAS2 :
#   - grossier : pour chaque type, NB_FAMILLES_PAR_TYPE parents tirés par hypercube latin autour du centre du
#     type (± AMPLITUDES_GROSSIERES %) ;
#   - raffiné : pour chaque parent, NB_PROFILS_RAFFINES variantes du MÊME type (± AMPLITUDES_RAFFINEES % autour
#     du parent). Une famille ne mélange donc jamais deux types.
# Les profils sont lissés comme en CAS1 (smoothing = 40), sur tout le pulse.
#
# Sortie : RES/rep_XXXX/{shot.dat, parametres.json, raffines/rep_YYYY/...} puis dataset_Unitaire.npy, construit
# par ../createur_dataset.py (même format que les datasets CAS1 et CAS2). Le type de chaque profil est dans
# parametres.json (clé « type »), donc dans dataset["provenance_groupes"][i]["parametres_sorties"][j]["type"].
#
# Lancement : python BaseDeDonnees/dataset_Unitaire_200/nucknuck_unitaire.py

import json
import shutil
import sys
from pathlib import Path

import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.optimize import curve_fit
from scipy.stats import qmc

DOSSIER_SCRIPT = Path(__file__).resolve().parent
DOSSIER_RES = DOSSIER_SCRIPT / "RES"
CAS = "UnitaireMarchePicket"

NB_FAMILLES_PAR_TYPE = 100   # 2 types × 100 = 200 
NB_PROFILS_RAFFINES = 20
NB_POINTS_GENERATION = 1000
SMOOTHING = 40               # même lissage qu'en CAS1
GRAINE = 42

DUREE = 10.0                 # fenêtre commune à tous les profils (ns)

# Paramètres de chaque type au centre de la génération grossière (temps en ns, puissances en TW)
CENTRES_TYPES = {
    "marche": dict(t1=5.0, p_max=200.0),
    # "droite": dict(t1=4.0, t2=6.5, p_max=200.0),
    # "kidder": dict(t1=3.5, t_k=5.5, p_k=60.0, t2=6.5, p_max=200.0),
    # "demi_gaussienne": dict(t1=4.0, t2=6.5, m=2.0, p_max=200.0),
    "picket": dict(t_pic=5.0, p_pic=200.0, fwhm=0.3, m=4.0),
}
TYPES = list(CENTRES_TYPES)

# Amplitudes en pourcentage (50.0 = ±50 %)
AMPLITUDES_GROSSIERES = dict(t1=25.0, t2=15.0, p_max=40.0, t_k=15.0, p_k=40.0, m=50.0,
                             t_pic=30.0, p_pic=40.0, fwhm=40.0)
AMPLITUDES_RAFFINEES = dict(t1=5.0, t2=3.0, p_max=10.0, t_k=3.0, p_k=10.0, m=10.0,
                            t_pic=5.0, p_pic=10.0, fwhm=10.0)


# --------- Fonctions spéciales (reprises du nucknuck CAS1) ---------

def droite(t, t1, p1, t2, p2):
    return p1 + (p2 - p1) * (t - t1) / (t2 - t1)


def kidder(t, t1, p1, t2, p2, t3, p3):
    """Arctangente de centre fixé en t3 passant par les trois points. Si l'ajustement échoue, interpolation
    monotone des trois points (comme dans le nucknuck CAS1)."""
    t_data, p_data = np.array([t1, t2, t3]), np.array([p1, p2, p3])
    a0, b0 = (p3 - p1) / np.pi, 1.0 / (t2 - t1)

    def modele(t, a, b, d):
        return a * np.arctan(b * (t - t3)) + d

    try:
        popt, _ = curve_fit(modele, t_data, p_data, p0=[a0, b0, p3],
                            bounds=([0.0, 1e-8, 0.0], [np.inf, np.inf, np.inf]),
                            method="trf", x_scale="jac", max_nfev=20000)
    except RuntimeError:
        return PchipInterpolator(t_data, p_data, extrapolate=False)(np.clip(np.asarray(t), t1, t3))
    return modele(np.asarray(t), *popt)


def demi_gaussienne_croissante(t, t1, p1, t2, p2, m):
    sigma = (t2 - t1) / (5 ** (1 / m))
    return p1 + (p2 - p1) * (1 - np.exp(-((t - t1) / sigma) ** m))


def gaussienne_fwhm_ordre_m(t, t1, p1, fwhm, m):
    alpha = fwhm / (2 * (np.log(2) ** (1 / m)))
    return p1 * np.exp(-np.abs(((t - t1) / alpha)) ** m)


def lisser(puissances):
    """Même noyau gaussien que le nucknuck CAS1. Les bords sont prolongés par leur valeur (et non par des
    zéros), sinon le palier final à p_max retomberait vers 0 sur les derniers points."""
    taille = SMOOTHING + 1 if SMOOTHING % 2 == 0 else SMOOTHING
    x = np.linspace(-3, 3, taille)
    noyau = np.exp(-0.5 * (x / (taille / 60)) ** 2)
    prolonge = np.pad(puissances, taille // 2, mode="edge")
    return np.clip(np.convolve(prolonge, noyau / noyau.sum(), mode="valid"), 0, None)


# --------- Pulse unitaire ---------

def pulse_unitaire(params):
    """Renvoie (temps en ns, puissance en TW) sur [0, DUREE] : 0 avant la fonction, p_max après une montée."""
    p = params
    temps = np.linspace(0, DUREE, NB_POINTS_GENERATION)
    puissance = np.zeros_like(temps)
    if p["type"] == "picket":
        puissance = gaussienne_fwhm_ordre_m(temps, p["t_pic"], p["p_pic"], p["fwhm"], p.get("m", 2))
    elif p["type"] == "marche":
        puissance[temps > p["t1"]] = p["p_max"]
    else:
        zone = (temps > p["t1"]) & (temps <= p["t2"])
        puissance[temps > p["t2"]] = p["p_max"]      # palier à la valeur de fin de montée
        t = temps[zone]
        if p["type"] == "droite":
            puissance[zone] = droite(t, p["t1"], 0.0, p["t2"], p["p_max"])
        elif p["type"] == "kidder":
            puissance[zone] = kidder(t, p["t1"], 0.0, p["t_k"], p["p_k"], p["t2"], p["p_max"])
        elif p["type"] == "demi_gaussienne":
            puissance[zone] = demi_gaussienne_croissante(t, p["t1"], 0.0, p["t2"], p["p_max"], p["m"])
    return temps, lisser(puissance)


def valide(p):
    """Rejette les combinaisons incohérentes (ordre des temps et des puissances, fonction dans la fenêtre)."""
    if p["type"] == "picket":
        return 2 * p["fwhm"] < p["t_pic"] < DUREE - 2 * p["fwhm"] and p["p_pic"] > 0 and p["fwhm"] > 0 and 2.0 <= p.get("m", 2) <= 8.0
    if p["type"] == "marche":
        return 0.5 < p["t1"] < DUREE - 0.5 and p["p_max"] > 0
    ok = 0.5 < p["t1"] < p["t2"] < DUREE - 0.5 and p["p_max"] > 0
    if p["type"] == "kidder":
        ok = ok and p["t1"] < p["t_k"] < p["t2"] and 0 < p["p_k"] < p["p_max"]
    if p["type"] == "demi_gaussienne":
        ok = ok and 1.0 <= p["m"] <= 4.0
    return ok


def echantillonner(centre, nombre, amplitudes, graine):
    """Hypercube latin sur les paramètres du type (comme les nucknuck CAS1 et CAS2)."""
    noms = [n for n in centre if n != "type" and amplitudes.get(n, 0) > 0]
    moteur = qmc.LatinHypercube(d=len(noms), seed=graine)
    resultat = []
    for _ in range(100):
        for ligne in moteur.random(n=nombre - len(resultat)):
            p = dict(centre)
            for nom, u in zip(noms, ligne):
                p[nom] += (2 * float(u) - 1) * abs(centre[nom]) * amplitudes[nom] / 100.0
            if valide(p):
                resultat.append(p)
        if len(resultat) == nombre:
            return resultat
    raise ValueError(f"Plages incompatibles pour le type {centre['type']} : réduire les amplitudes.")


def sauvegarder(dossier, params):
    temps, puissance = pulse_unitaire(params)
    if not np.isfinite(puissance).all():
        raise ValueError(f"Profil non fini : {dossier}")
    dossier.mkdir(parents=True, exist_ok=True)
    np.savetxt(dossier / "shot.dat", np.column_stack((temps * 1e-9, puissance)))
    (dossier / "parametres.json").write_text(json.dumps(params, indent=2), encoding="utf-8")


def main():
    familles = []
    for k, nom_type in enumerate(TYPES):
        centre = dict(type=nom_type, **CENTRES_TYPES[nom_type])
        parents = echantillonner(centre, NB_FAMILLES_PAR_TYPE, AMPLITUDES_GROSSIERES, GRAINE + 1000 * k)
        for i, parent in enumerate(parents):
            raffines = echantillonner(parent, NB_PROFILS_RAFFINES, AMPLITUDES_RAFFINEES,
                                      GRAINE + 1000 * k + i + 1)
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
        graine=GRAINE, duree=DUREE, centres_types=CENTRES_TYPES, unite_amplitudes="pourcent",
        amplitudes_grossieres=AMPLITUDES_GROSSIERES, amplitudes_raffinees=AMPLITUDES_RAFFINEES,
    ), indent=2), encoding="utf-8")

    print("[2/3] Création du dataset sur un axe temporel commun", flush=True)
    sys.path.insert(0, str(DOSSIER_SCRIPT.parent))
    from createur_dataset import creer_dataset_hierarchique
    fichier = creer_dataset_hierarchique(DOSSIER_SCRIPT, CAS)
    print(f"[3/3] Terminé : {fichier}", flush=True)


if __name__ == "__main__":
    main()
