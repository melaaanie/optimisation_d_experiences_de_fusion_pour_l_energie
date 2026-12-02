"""
Motifs géométriques et NUCKNUCK GÉNÉRALISÉ : recette -> courbe.

Une RECETTE est une liste de blocs, chacun avec son motif, ses limites (en ns) et ses paramètres :

    PICKET           t_centre, p_max, fwhm, m      gaussienne d'ordre m (pas lissée)
    PLATEAU          p                             constante
    DROITE           p_debut, p_fin                droite
    KIDDER           p_debut, t_inter, p_inter, p_fin
                                                   arctangente centrée sur t_fin passant par 3 points
    DEMI_GAUSSIENNE  p_debut, p_fin, m             montée en demi-gaussienne d'ordre m

    exemple : [{"motif": "PICKET",  "t_debut": 0.0,  "t_fin": 0.4,  "t_centre": 0.2, "p_max": 5, "fwhm": 0.2, "m": 2},
               {"motif": "PLATEAU", "t_debut": 2.5,  "t_fin": 6.5,  "p": 1.0},
               {"motif": "PLATEAU", "t_debut": 6.5,  "t_fin": 10.0, "p": 80.0}]

Entre deux blocs non contigus la puissance est nulle (zone "RIEN").
Toute la partie hors picket est lissée par une gaussienne d'écart-type `lissage_ns` (en ns).

C'est cette fonction assembler_courbe() que le futur nucknuck généralisé fera varier :
le vecteur de paramètres d'une courbe = sa recette.
"""
import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.ndimage import gaussian_filter1d
from scipy.optimize import brentq

MOTIF_VIDE = "RIEN"
MOTIFS = [MOTIF_VIDE, "PICKET", "PLATEAU", "DROITE", "KIDDER", "DEMI_GAUSSIENNE"]   # indice = classe du U-Net

# Paramètres propres à chaque motif (en plus de t_debut et t_fin)
PARAMETRES = {
    "PICKET": ["t_centre", "p_max", "fwhm", "m"],
    "PLATEAU": ["p"],
    "DROITE": ["p_debut", "p_fin"],
    "KIDDER": ["p_debut", "t_inter", "p_inter", "p_fin"],
    "DEMI_GAUSSIENNE": ["p_debut", "p_fin", "m"],
}

LISSAGE_NS = 0.07      # écart-type du lissage gaussien (≈ celui du nucknuck CAS 1 : fenêtre de 41 points sur 1000)

COULEURS = {
    "RIEN": "#e5e2dc", "PICKET": "#eda100", "PLATEAU": "#ee8bb9",
    "DROITE": "#eb6834", "KIDDER": "#1baf7a", "DEMI_GAUSSIENNE": "#2a78d6",
}


# ==============================================================================
# 1. FONCTIONS MATHÉMATIQUES (mêmes définitions que nucknuck_Choc_CAS1.py)
# ==============================================================================
def gaussienne_fwhm_ordre_m(t, t_centre, p_max, fwhm, m):
    alpha = fwhm / (2.0 * np.log(2.0) ** (1.0 / m))
    return p_max * np.exp(-np.abs((t - t_centre) / alpha) ** m)


def droite(t, t1, p1, t2, p2):
    if t2 == t1:
        return np.full_like(np.asarray(t, dtype=float), p1)
    return p1 + (p2 - p1) * (t - t1) / (t2 - t1)


def demi_gaussienne_croissante(t, t1, p1, t2, p2, m):
    sigma = (t2 - t1) / 5.0 ** (1.0 / m)
    return p1 + (p2 - p1) * (1.0 - np.exp(-np.abs((t - t1) / sigma) ** m))


def kidder(t, t1, p1, t2, p2, t3, p3):
    """
    p(t) = A·arctan(B·(t - t3)) + D passant par (t1,p1), (t2,p2), (t3,p3).
    Résolution exacte (même courbe que le curve_fit du nucknuck CAS 1, en beaucoup plus rapide) :
    D = p3, puis B est la racine de  arctan(B(t3-t2)) / arctan(B(t3-t1)) = (p3-p2)/(p3-p1).
    Si aucune arctangente ne passe par les 3 points : interpolation monotone (comme le CAS 1).
    """
    t = np.asarray(t, dtype=float)
    if p3 - p1 > 1e-9 and t1 < t2 < t3:
        r = (p3 - p2) / (p3 - p1)
        f = lambda logB: np.arctan(np.exp(logB) * (t3 - t2)) / np.arctan(np.exp(logB) * (t3 - t1)) - r
        lo, hi = np.log(1e-4 / (t3 - t1)), np.log(1e5 / (t3 - t2))
        if f(lo) < 0 < f(hi):
            B = np.exp(brentq(f, lo, hi, xtol=1e-10))
            A = (p3 - p1) / np.arctan(B * (t3 - t1))
            return A * np.arctan(B * (t - t3)) + p3
    tp = np.array([t1, t2, t3], dtype=float)
    pp = np.array([p1, p2, p3], dtype=float)
    if not np.all(np.diff(tp) > 0):
        return droite(t, t1, p1, t3, p3)
    return PchipInterpolator(tp, pp)(np.clip(t, t1, t3))


def evaluer_bloc(bloc, t):
    """Valeur d'un bloc sur t (t déjà ramené dans [t_debut, t_fin])."""
    m, t1, t2 = bloc["motif"], float(bloc["t_debut"]), float(bloc["t_fin"])
    if m == "PICKET":
        return gaussienne_fwhm_ordre_m(t, bloc["t_centre"], bloc["p_max"], bloc["fwhm"], bloc["m"])
    if m == "PLATEAU":
        return np.full_like(t, float(bloc["p"]))
    if m == "DROITE":
        return droite(t, t1, bloc["p_debut"], t2, bloc["p_fin"])
    if m == "KIDDER":
        return kidder(t, t1, bloc["p_debut"], bloc["t_inter"], bloc["p_inter"], t2, bloc["p_fin"])
    if m == "DEMI_GAUSSIENNE":
        return demi_gaussienne_croissante(t, t1, bloc["p_debut"], t2, bloc["p_fin"], bloc["m"])
    raise ValueError(f"Motif inconnu : {m}")


# ==============================================================================
# 2. NUCKNUCK GÉNÉRALISÉ
# ==============================================================================
def assembler_courbe(recette, temps, lissage_ns=LISSAGE_NS):
    """
    Courbe (puissance en TW) d'une recette sur la grille `temps` (ns, régulière).
    Les limites de blocs sont légèrement adoucies (sigmoïde d'un demi-pas de temps) pour que la
    courbe varie continûment avec t_debut / t_fin : indispensable pour ajuster les limites.
    """
    temps = np.asarray(temps, dtype=float)
    dt = float(np.median(np.diff(temps)))
    tau = 0.5 * dt
    sig = lambda x: 0.5 * (1.0 + np.tanh(0.5 * np.clip(x, -60, 60)))
    p_picket = np.zeros_like(temps)
    p_principal = np.zeros_like(temps)
    for bloc in recette:
        if bloc["motif"] == MOTIF_VIDE:
            continue
        t1, t2 = float(bloc["t_debut"]), float(bloc["t_fin"])
        poids = sig((temps - t1) / tau) - sig((temps - t2) / tau)
        utile = poids > 1e-9
        if not utile.any():
            continue
        valeur = np.zeros_like(temps)
        valeur[utile] = evaluer_bloc(bloc, np.clip(temps[utile], t1, t2))
        if bloc["motif"] == "PICKET":
            p_picket += poids * valeur
        else:
            p_principal += poids * valeur
    if lissage_ns > 0:
        p_principal = gaussian_filter1d(p_principal, lissage_ns / dt, mode="constant")
    return np.clip(p_picket + p_principal, 0.0, None)


def recette_vers_zones(recette):
    """Zones (motif, t_debut, t_fin) d'une recette, sans les blocs RIEN."""
    return [{"motif": b["motif"], "t_debut": float(b["t_debut"]), "t_fin": float(b["t_fin"])}
            for b in recette if b["motif"] != MOTIF_VIDE]


def lire_shot(fichier):
    """Lit un shot.dat (2 colonnes) et renvoie (temps en ns, puissance en TW)."""
    d = np.loadtxt(fichier)
    t, p = d[:, 0], d[:, 1]
    t_ns = t * 1e9 if np.max(t) < 1e-3 else t
    p_tw = p / 1e12 if np.max(p) > 1e6 else p
    return t_ns.astype(float), p_tw.astype(float)


def ecrire_shot(fichier, temps_ns, puissance_tw):
    """Même format que les shot.dat existants : temps en s, puissance en TW."""
    np.savetxt(fichier, np.column_stack((np.asarray(temps_ns) * 1e-9, puissance_tw)))
