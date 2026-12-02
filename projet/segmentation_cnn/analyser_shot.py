"""
Shot -> zones (U-Net) -> paramètres de chaque zone (ajustement) -> courbe reconstruite.

    1. le U-Net découpe le shot en zones (motif + limites approximatives)          [unet_segmentation]
    2. chaque zone reçoit des paramètres de départ (niveau, pente, ...)            [estimer_zone]
    3. TOUS les paramètres (limites comprises) sont ajustés ensemble pour que le
       nucknuck généralisé reproduise le shot (moindres carrés)                   [ajuster_recette]
    4. on retrace la courbe et on compare au shot                                   [tracer]

La recette obtenue (recette_reconstruite.json) est le vecteur de paramètres du shot : c'est elle
que le nucknuck généralisé fera varier pour créer des familles de courbes.

Lancement :
    python analyser_shot.py                       tous les cas de ./cas_tests
    python analyser_shot.py chemin/shot.dat       un seul shot (ou le dossier qui le contient)
    python analyser_shot.py --zones-vraies        sans U-Net : zones lues dans recette.json / zones.json
                                                  (pour tester l'ajustement seul)
Sorties à côté du shot : zones_predites.json, recette_reconstruite.json, reconstruction.png
"""
import argparse
import json
from pathlib import Path
import numpy as np
from scipy.optimize import least_squares, curve_fit

from motifs import (assembler_courbe, gaussienne_fwhm_ordre_m, demi_gaussienne_croissante, lire_shot,
                    recette_vers_zones, COULEURS, LISSAGE_NS, MOTIFS)

DOSSIER_SCRIPT = Path(__file__).resolve().parent
FRACTION_T_INTER = 0.65      # KIDDER : le point intermédiaire est pris à 65 % de la zone (un seul point suffit)


# ==============================================================================
# 1. PARAMÈTRES DE DÉPART D'UNE ZONE
# ==============================================================================
def estimer_zone(motif, t1, t2, t, p):
    """Estimation simple des paramètres d'une zone [t1, t2] à partir du signal (t, p)."""
    dedans = (t >= t1) & (t <= t2)
    if dedans.sum() < 3:
        dedans = np.abs(t - 0.5 * (t1 + t2)) <= max(t[1] - t[0], 0.5 * (t2 - t1))
    ts, ps = t[dedans], p[dedans]
    marge = 0.15 * (t2 - t1)                 # on évite les bords, abîmés par le lissage
    interieur = (ts >= t1 + marge) & (ts <= t2 - marge)
    ti, pi = (ts[interieur], ps[interieur]) if interieur.sum() >= 3 else (ts, ps)
    b = {"motif": motif, "t_debut": t1, "t_fin": t2}

    if motif == "PICKET":
        k = int(np.argmax(ps))
        largeur = ts[ps >= 0.5 * ps[k]]
        fwhm = max(float(largeur[-1] - largeur[0]), 2 * (t[1] - t[0]))
        x0 = [float(ts[k]), float(ps[k]), fwhm, 2.0]
        try:
            x0 = list(curve_fit(gaussienne_fwhm_ordre_m, ts, ps, p0=x0, maxfev=5000,
                                bounds=([t1, 0, 1e-3, 1.0], [t2, np.inf, 2 * (t2 - t1) + 1e-3, 20.0]))[0])
        except Exception:
            pass
        b.update(t_centre=x0[0], p_max=x0[1], fwhm=x0[2], m=x0[3])
    elif motif == "PLATEAU":
        b["p"] = float(np.median(pi))
    elif motif == "DROITE":
        a, c = np.polyfit(ti, pi, 1)
        b.update(p_debut=max(0.0, a * t1 + c), p_fin=max(0.0, a * t2 + c))
    elif motif == "KIDDER":
        t_inter = t1 + FRACTION_T_INTER * (t2 - t1)
        p_deb = float(np.interp(t1 + 0.05 * (t2 - t1), t, p))
        p_fin = float(np.interp(t2 - 0.02 * (t2 - t1), t, p))
        b.update(p_debut=p_deb, t_inter=t_inter, p_inter=float(np.interp(t_inter, t, p)), p_fin=p_fin)
    elif motif == "DEMI_GAUSSIENNE":
        x0 = [float(np.interp(t1, t, p)), float(np.interp(t2, t, p)), 2.5]
        try:
            x0 = list(curve_fit(lambda x, a, c, m: demi_gaussienne_croissante(x, t1, a, t2, c, m), ts, ps, p0=x0,
                                bounds=([0, 0, 1.2], [np.inf, np.inf, 10.0]), maxfev=5000)[0])
        except Exception:
            pass
        b.update(p_debut=x0[0], p_fin=x0[1], m=x0[2])
    else:
        raise ValueError(f"Motif inconnu : {motif}")
    return {k: float(v) if not isinstance(v, str) else v for k, v in b.items()}


# ==============================================================================
# 2. AJUSTEMENT GLOBAL : toutes les limites et tous les paramètres ensemble
# ==============================================================================
def ajuster_recette(zones, t, p, avec_lissage=True):
    """
    zones : [{"motif", "t_debut", "t_fin"}] -> (recette ajustée, lissage_ns).
    Les limites communes à deux zones collées ne font qu'un paramètre (les zones restent collées).
    """
    t_max = float(t[-1])
    grille = np.linspace(0.0, t_max, max(2000, len(t)))       # grille régulière pour le nucknuck
    p_grille = np.interp(grille, t, p)
    p_max = float(p.max())
    # zones ramenées dans [0, t_max] ; une zone de moins de 3 pas de temps est ignorée
    dt = float(np.median(np.diff(t)))
    zones = [dict(z, t_debut=float(np.clip(z["t_debut"], 0, t_max)), t_fin=float(np.clip(z["t_fin"], 0, t_max)))
             for z in zones]
    zones = [z for z in zones if z["t_fin"] - z["t_debut"] > 3 * dt]
    if not zones:
        raise ValueError("Aucune zone exploitable à ajuster.")
    recette0 = [estimer_zone(z["motif"], z["t_debut"], z["t_fin"], t, p) for z in zones]

    # --- limites (noeuds) : une limite partagée par deux zones collées = un seul noeud ---
    noeuds, idx_noeuds = [], []
    for i, b in enumerate(recette0):
        if i > 0 and abs(b["t_debut"] - recette0[i - 1]["t_fin"]) < 1e-6:
            i_deb = idx_noeuds[-1][1]
        else:
            noeuds.append(b["t_debut"]); i_deb = len(noeuds) - 1
        noeuds.append(b["t_fin"])
        idx_noeuds.append((i_deb, len(noeuds) - 1))
    duree_min_autour = []
    for k, tn in enumerate(noeuds):
        voisines = [b["t_fin"] - b["t_debut"] for b, (a, c) in zip(recette0, idx_noeuds) if k in (a, c)]
        duree_min_autour.append(min(voisines))

    # --- vecteur x = [noeuds, paramètres de chaque zone, lissage] avec leurs bornes ---
    x0, bas, haut, lecture = [], [], [], []
    for tn, d in zip(noeuds, duree_min_autour):
        delta = min(0.4 * d, 0.6)
        x0.append(tn); bas.append(max(0.0, tn - delta)); haut.append(min(t_max, tn + delta))
    for i, b in enumerate(recette0):
        d = b["t_fin"] - b["t_debut"]
        noms = {"PICKET": ["t_centre", "p_max", "fwhm", "m"], "PLATEAU": ["p"], "DROITE": ["p_debut", "p_fin"],
                "KIDDER": ["p_debut", "p_inter", "p_fin"], "DEMI_GAUSSIENNE": ["p_debut", "p_fin", "m"]}[b["motif"]]
        for nom in noms:
            v = b[nom]
            if nom == "t_centre":
                lo, hi = b["t_debut"] - 0.3 * d, b["t_fin"] + 0.3 * d
            elif nom == "fwhm":
                lo, hi = 1e-3, 2.0 * d
            elif nom == "m":
                lo, hi = (1.0, 20.0) if b["motif"] == "PICKET" else (1.2, 10.0)
            else:
                lo, hi = 0.0, 2.0 * p_max
            v = float(np.clip(v, lo + 1e-9, hi - 1e-9))
            x0.append(v); bas.append(lo); haut.append(hi); lecture.append((i, nom))
    if avec_lissage:
        x0.append(LISSAGE_NS); bas.append(0.0); haut.append(0.5)
    bas, haut = np.array(bas), np.array(haut)
    haut = np.maximum(haut, bas + 1e-9)                 # bornes toujours cohérentes
    x0 = np.clip(np.array(x0), bas, haut)

    def recette_de(x):
        rec = [dict(b) for b in recette0]
        for i, (a, c) in enumerate(idx_noeuds):
            rec[i]["t_debut"], rec[i]["t_fin"] = float(x[a]), float(x[c])
        for v, (i, nom) in zip(x[len(noeuds):], lecture):
            rec[i][nom] = float(v)
        for b in rec:
            if b["motif"] == "KIDDER":
                b["t_inter"] = b["t_debut"] + FRACTION_T_INTER * (b["t_fin"] - b["t_debut"])
        return rec, (float(x[-1]) if avec_lissage else 0.0)

    eps = 1e-3 * p_max

    def residus(x):
        rec, liss = recette_de(x)
        if any(b["t_fin"] <= b["t_debut"] for b in rec):
            return np.full(2 * len(grille), 10.0)
        pm = assembler_courbe(rec, grille, liss)
        # erreur absolue (gros niveaux) + erreur relative (petits niveaux : picket, pied)
        return np.concatenate([(pm - p_grille) / p_max, 0.05 * (np.log(pm + eps) - np.log(p_grille + eps))])

    sol = least_squares(residus, x0, bounds=(bas, haut),
                        x_scale="jac", diff_step=1e-4, max_nfev=400)
    rec, liss = recette_de(sol.x)
    return rec, liss


# ==============================================================================
# 3. ANALYSE D'UN SHOT
# ==============================================================================
def zones_de_reference(dossier):
    """Vraies zones si elles sont connues (recette.json ou zones.json), sinon None."""
    if (dossier / "recette.json").is_file():
        r = json.loads((dossier / "recette.json").read_text(encoding="utf-8"))
        return recette_vers_zones(r["recette"] if isinstance(r, dict) else r)
    if (dossier / "zones.json").is_file():
        return json.loads((dossier / "zones.json").read_text(encoding="utf-8"))
    return None


def analyser(fichier_shot, modele=None):
    fichier_shot = Path(fichier_shot)
    dossier = fichier_shot.parent
    t, p = lire_shot(fichier_shot)
    zones_vraies = zones_de_reference(dossier)
    sorties_reseau = None
    if modele is None:
        if zones_vraies is None:
            raise FileNotFoundError(f"--zones-vraies : ni recette.json ni zones.json dans {dossier}")
        zones = zones_vraies
    else:
        from unet_segmentation import segmenter
        zones, sorties_reseau = segmenter(modele, t, p)
        (dossier / "zones_predites.json").write_text(json.dumps(zones, indent=2), encoding="utf-8")

    recette, lissage = ajuster_recette(zones, t, p)
    t_fin = max(float(t[-1]), max(b["t_fin"] for b in recette))
    grille = np.linspace(0.0, t_fin, max(2000, len(t)))
    p_rec = np.interp(t, grille, assembler_courbe(recette, grille, lissage))
    rmse = float(np.sqrt(np.mean((p_rec - p) ** 2)))
    r2 = 1.0 - float(np.sum((p_rec - p) ** 2) / np.sum((p - p.mean()) ** 2))

    (dossier / "recette_reconstruite.json").write_text(json.dumps({
        "shot": str(fichier_shot.name), "rmse_TW": round(rmse, 4), "r2": round(r2, 6),
        "lissage_ns": round(lissage, 5),
        "recette": [{k: (round(v, 5) if isinstance(v, float) else v) for k, v in b.items()} for b in recette],
    }, indent=2), encoding="utf-8")

    seq_ok = None
    if zones_vraies is not None and modele is not None:
        seq_ok = [z["motif"] for z in zones] == [z["motif"] for z in zones_vraies]
    tracer(dossier / "reconstruction.png", dossier.name, t, p, p_rec, recette, zones_vraies, sorties_reseau,
           rmse, r2, seq_ok)
    etat = "" if seq_ok is None else ("  zones : OK" if seq_ok else "  zones : DIFFÉRENTES des vraies")
    print(f"[{dossier.name}] {len(recette)} zones : {' → '.join(b['motif'] for b in recette)}")
    print(f"    RMSE = {rmse:.3f} TW ({100 * rmse / p.max():.2f} % du max) | R² = {r2:.5f}{etat}")
    return recette, rmse, r2


def tracer(fichier, titre, t, p, p_rec, recette, zones_vraies, sorties_reseau, rmse, r2, seq_ok):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch
    from matplotlib.lines import Line2D

    nb = 3 if sorties_reseau is not None else 2
    fig, axes = plt.subplots(nb, 1, figsize=(12, 3.2 * nb), sharex=True,
                             gridspec_kw={"height_ratios": [3, 2, 1.2][:nb]})
    for ax, log in zip(axes[:2], (False, True)):
        for b in recette:
            ax.axvspan(b["t_debut"], b["t_fin"], color=COULEURS[b["motif"]], alpha=0.4, lw=0)
        if zones_vraies:
            for tb in sorted({round(v, 4) for z in zones_vraies for v in (z["t_debut"], z["t_fin"])}):
                ax.axvline(tb, color="black", ls="--", lw=0.9, alpha=0.8)
        ax.plot(t, p, color="black", lw=2.0)
        ax.plot(t, p_rec, color="crimson", ls="--", lw=1.6)
        ax.grid(alpha=0.3)
        if log:
            ax.set_yscale("log"); ax.set_ylim(max(1e-3 * p.max(), 1e-3), 2 * p.max())
            ax.set_ylabel("Puissance (TW, log)")
        else:
            ax.set_ylabel("Puissance (TW)")
    poignees = [Line2D([0], [0], color="black", lw=2, label="Shot"),
                Line2D([0], [0], color="crimson", ls="--", lw=1.6, label=f"Reconstruction (RMSE {rmse:.2f} TW, R² {r2:.4f})")]
    if zones_vraies:
        poignees.append(Line2D([0], [0], color="black", ls="--", lw=0.9, label="Vraies limites"))
    poignees += [Patch(color=COULEURS[m], alpha=0.5, label=m) for m in MOTIFS[1:]]
    axes[0].legend(handles=poignees, loc="upper left", fontsize=8, ncol=2)
    sous_titre = "" if seq_ok is None else ("  —  zones identiques aux vraies" if seq_ok else "  —  zones DIFFÉRENTES des vraies")
    axes[0].set_title(f"{titre} : {' → '.join(b['motif'] for b in recette)}{sous_titre}", fontsize=10)

    if sorties_reseau is not None:
        ax = axes[2]
        g, proba = sorties_reseau["grille"], sorties_reseau["proba"]
        lab = proba.argmax(1)
        for k in range(len(g) - 1):
            if lab[k] != 0:
                ax.axvspan(g[k], g[k + 1], ymin=0.75, ymax=1.0, color=COULEURS[MOTIFS[lab[k]]], lw=0)
        ax.plot(g, sorties_reseau["frontiere"] * 0.7, color="crimson", lw=1.2)
        ax.set_ylim(0, 1); ax.set_yticks([])
        ax.set_ylabel("U-Net", fontsize=9)
        ax.text(0.005, 0.5, "bande : motif par point   |   rouge : carte des frontières", transform=ax.transAxes,
                fontsize=8, va="center")
    axes[-1].set_xlabel("Temps (ns)")
    fig.tight_layout()
    fig.savefig(fichier, dpi=130)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("cible", nargs="?", type=Path, default=DOSSIER_SCRIPT / "cas_tests",
                        help="un shot.dat, le dossier d'un shot, ou un dossier de cas")
    parser.add_argument("--modele", type=Path, default=DOSSIER_SCRIPT / "modele")
    parser.add_argument("--zones-vraies", action="store_true", help="ne pas utiliser le U-Net")
    args = parser.parse_args()

    if args.cible.is_file():
        shots = [args.cible]
    elif (args.cible / "shot.dat").is_file():
        shots = [args.cible / "shot.dat"]
    else:
        shots = sorted(args.cible.glob("*/shot.dat"))
    if not shots:
        raise FileNotFoundError(f"Aucun shot.dat dans {args.cible.resolve()}")

    modele = None
    if not args.zones_vraies:
        from unet_segmentation import charger_modele
        modele = charger_modele(args.modele)
    for f in shots:
        analyser(f, modele)


if __name__ == "__main__":
    main()
