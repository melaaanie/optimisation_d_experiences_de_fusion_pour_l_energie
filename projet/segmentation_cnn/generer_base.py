"""
Génère la base d'entraînement du U-Net : des courbes construites avec le nucknuck généralisé
(motifs.assembler_courbe) à partir de recettes ALÉATOIRES, dont on connaît donc les zones exactes.

Points importants pour le U-Net :
  * deux zones du même motif s'enchaînent souvent (PLATEAU -> PLATEAU, DROITE -> DROITE, ...)
    avec une vraie différence entre elles (niveau, pente) : le réseau apprend à y voir une frontière ;
  * une partie des courbes suit la structure du CAS 1 (picket, pied, montée, plateau, choc) ;
  * les durées (3 à 25 ns) et les puissances (1 à 600 TW) varient beaucoup : le réseau voit la
    courbe normalisée et doit reconnaître les motifs par leur FORME.

Sorties (dossier --sortie, par défaut ./base) :
    base_geom.npz       courbes (N, NB_POINTS) sur une grille régulière [0, t_max], t_max (N,)
    recettes.json       la recette de chaque courbe (= ses vraies zones et ses vrais paramètres)
    apercu_base.png     12 exemples
et un dossier ./cas_tests avec quelques shots de contrôle (dont le shot CAS 1 de référence).

Lancement :  python generer_base.py  [--nb-courbes 8000] [--graine 42]
"""
import argparse
import json
import shutil
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from motifs import assembler_courbe, recette_vers_zones, ecrire_shot, COULEURS, LISSAGE_NS

DOSSIER_SCRIPT = Path(__file__).resolve().parent
NB_POINTS_GEN = 1500        # points de la grille de génération (le U-Net rééchantillonne ensuite)
GRAINE = 42

MOTIFS_PRINCIPAUX = ["PLATEAU", "DROITE", "KIDDER", "DEMI_GAUSSIENNE"]
PROBA_REPETITION = 0.35     # proba de reprendre le motif précédent (le cas difficile)


def log_uniforme(rng, a, b):
    return float(np.exp(rng.uniform(np.log(a), np.log(b))))


def niveau_different(rng, p_ref, p_min, p_max, ecart_rel=0.3):
    """Un niveau dans [p_min, p_max] qui diffère d'au moins ecart_rel de p_ref (visible à l'œil)."""
    for _ in range(50):
        p = log_uniforme(rng, p_min, p_max)
        if abs(p - p_ref) >= ecart_rel * max(p, p_ref, 1e-9):
            return p
    return p_ref * (1 + ecart_rel) if p_ref * (1 + ecart_rel) <= p_max else p_ref / (1 + ecart_rel)


# ==============================================================================
# 1. BLOCS
# ==============================================================================
def bloc_picket(rng, t0):
    duree = float(rng.uniform(0.3, 0.8))
    return {"motif": "PICKET", "t_debut": t0, "t_fin": t0 + duree, "t_centre": t0 + duree / 2,
            "p_max": log_uniforme(rng, 1.5, 50.0), "fwhm": float(rng.uniform(0.3, 0.55)) * duree,
            "m": float(rng.uniform(1.8, 3.0)) if rng.random() < 0.6 else float(rng.uniform(3.0, 8.0))}


def bloc_principal(rng, motif, t1, t2, p_deb, echelle, precedent=None):
    """Un bloc qui démarre au niveau p_deb (continuité), sauf le PLATEAU qui saute à son niveau."""
    b = {"motif": motif, "t_debut": t1, "t_fin": t2}
    if motif == "PLATEAU":
        p_ref = p_deb if p_deb > 0 else -1.0
        b["p"] = niveau_different(rng, p_ref, 0.5, echelle) if p_ref > 0 else log_uniforme(rng, 0.5, 0.5 * echelle)
    elif motif == "DROITE":
        pente_prec = None
        if precedent is not None and precedent["motif"] == "DROITE":
            pente_prec = (precedent["p_fin"] - precedent["p_debut"]) / (precedent["t_fin"] - precedent["t_debut"])
        for _ in range(50):
            if p_deb > 5 and rng.random() < 0.25:
                p_fin = float(rng.uniform(0.0, 0.6 * p_deb))                      # descente
            else:
                p_fin = niveau_different(rng, p_deb, 1.0, echelle, 0.35)
            pente = (p_fin - p_deb) / (t2 - t1)
            # deux droites qui se suivent doivent avoir des pentes nettement différentes
            if pente_prec is None or abs(pente - pente_prec) > 0.5 * max(abs(pente), abs(pente_prec)):
                break
        b.update(p_debut=p_deb, p_fin=p_fin)
    elif motif in ("KIDDER", "DEMI_GAUSSIENNE"):
        p_min = max(2.0 * p_deb, p_deb + 5.0, 8.0)
        p_fin = log_uniforme(rng, p_min, max(1.5 * p_min, echelle))
        if motif == "KIDDER":
            b.update(p_debut=p_deb, t_inter=t1 + float(rng.uniform(0.55, 0.75)) * (t2 - t1),
                     p_inter=p_deb + float(rng.uniform(0.06, 0.25)) * (p_fin - p_deb), p_fin=p_fin)
        else:
            b.update(p_debut=p_deb, p_fin=p_fin, m=float(rng.uniform(2.0, 4.5)))
    return b


def niveau_fin(b):
    return b["p"] if b["motif"] == "PLATEAU" else b["p_fin"]


# ==============================================================================
# 2. RECETTES ALÉATOIRES
# ==============================================================================
def recette_libre(rng):
    """Picket (ou non), puis 1 à 6 blocs quelconques, avec répétitions fréquentes du même motif."""
    recette, t = [], 0.0
    if rng.random() < 0.85:
        recette.append(bloc_picket(rng, float(rng.uniform(0.0, 1.0))))
        t = recette[-1]["t_fin"] + (float(rng.uniform(0.3, 2.5)) if rng.random() < 0.8 else 0.0)
    else:
        t = float(rng.uniform(0.1, 2.0))
    echelle = log_uniforme(rng, 15.0, 600.0)
    nb_blocs = int(rng.choice([1, 2, 3, 4, 5, 6], p=[0.08, 0.20, 0.27, 0.23, 0.14, 0.08]))
    p, prec = 0.0, None
    for _ in range(nb_blocs):
        if prec is not None and rng.random() < PROBA_REPETITION:
            motif = prec["motif"]
        else:
            motif = str(rng.choice(MOTIFS_PRINCIPAUX, p=[0.32, 0.28, 0.22, 0.18]))
        if motif in ("KIDDER", "DEMI_GAUSSIENNE") and p > 0.6 * echelle:
            echelle = 3.0 * p                                     # on garde de la place pour monter
        duree = float(rng.uniform(0.4, 4.0))
        prec = bloc_principal(rng, motif, t, t + duree, p, echelle, prec)
        recette.append(prec)
        p, t = niveau_fin(prec), t + duree
    return recette


def recette_type_cas1(rng):
    """Structure du CAS 1 : picket, creux, pied, montée, 1 ou 2 plateaux, choc (+ parfois une descente)."""
    recette = [bloc_picket(rng, 0.0)]
    t = recette[-1]["t_fin"] + float(rng.uniform(0.8, 3.0))
    p_pied = log_uniforme(rng, 0.5, 6.0)
    duree = float(rng.uniform(2.0, 5.0))
    if rng.random() < 0.7:
        pied = {"motif": "PLATEAU", "t_debut": t, "t_fin": t + duree, "p": p_pied}
    else:
        pied = {"motif": "DROITE", "t_debut": t, "t_fin": t + duree, "p_debut": 0.0, "p_fin": p_pied}
    recette.append(pied)
    t += duree
    echelle = log_uniforme(rng, 30.0, 200.0)
    duree = float(rng.uniform(2.0, 5.0))
    montee = bloc_principal(rng, str(rng.choice(["KIDDER", "DEMI_GAUSSIENNE", "DROITE"], p=[0.6, 0.25, 0.15])),
                            t, t + duree, p_pied, echelle)
    if montee["motif"] == "DROITE":
        montee["p_fin"] = log_uniforme(rng, 20.0, echelle)
    recette.append(montee)
    t += duree
    p = niveau_fin(montee)
    for _ in range(int(rng.choice([1, 2], p=[0.7, 0.3]))):     # plateau(x) avant choc
        duree = float(rng.uniform(0.6, 3.0))
        p = p if rng.random() < 0.5 and recette[-1]["motif"] != "PLATEAU" else niveau_different(rng, p, 0.6 * p, 1.6 * p, 0.2)
        recette.append({"motif": "PLATEAU", "t_debut": t, "t_fin": t + duree, "p": p})
        t += duree
    duree = float(rng.uniform(0.5, 2.0))
    p_choc = float(rng.uniform(1.8, 6.0)) * p
    recette.append({"motif": "PLATEAU", "t_debut": t, "t_fin": t + duree, "p": p_choc})
    t += duree
    if rng.random() < 0.2:
        recette.append(bloc_principal(rng, "DROITE", t, t + float(rng.uniform(0.3, 1.5)), p_choc, p_choc))
        recette[-1]["p_fin"] = float(rng.uniform(0.0, 0.5)) * p_choc
    return recette


def tirer_recette(rng):
    return recette_type_cas1(rng) if rng.random() < 0.25 else recette_libre(rng)


def arrondir(recette):
    return [{k: (round(v, 6) if isinstance(v, float) else v) for k, v in b.items()} for b in recette]


def courbe_de(recette, rng=None, nb_points=NB_POINTS_GEN):
    """Courbe d'une recette sur [0, t_fin + marge], avec un lissage un peu variable si rng est donné."""
    t_fin = max(b["t_fin"] for b in recette)
    marge = float(rng.uniform(0.2, 1.5)) if rng is not None else 0.5
    lissage = LISSAGE_NS * (float(rng.uniform(0.3, 2.0)) if rng is not None else 1.0)
    temps = np.linspace(0.0, t_fin + marge, nb_points)
    return temps, assembler_courbe(recette, temps, lissage)


# ==============================================================================
# 3. CAS TESTS (shots de contrôle, jamais vus à l'entraînement)
# ==============================================================================
CAS_TESTS = {
    "droite_seule": [
        {"motif": "PICKET", "t_debut": 0.0, "t_fin": 0.4, "t_centre": 0.2, "p_max": 5.0, "fwhm": 0.2, "m": 2.0},
        {"motif": "DROITE", "t_debut": 2.0, "t_fin": 10.0, "p_debut": 0.0, "p_fin": 150.0}],
    "plateau_puis_droite": [
        {"motif": "PICKET", "t_debut": 0.1, "t_fin": 0.7, "t_centre": 0.4, "p_max": 12.0, "fwhm": 0.25, "m": 2.0},
        {"motif": "PLATEAU", "t_debut": 2.5, "t_fin": 6.5, "p": 5.0},
        {"motif": "DROITE", "t_debut": 6.5, "t_fin": 12.0, "p_debut": 5.0, "p_fin": 280.0}],
    "plateau_kidder_choc": [
        {"motif": "PICKET", "t_debut": 0.0, "t_fin": 0.5, "t_centre": 0.25, "p_max": 8.0, "fwhm": 0.2, "m": 2.0},
        {"motif": "PLATEAU", "t_debut": 2.0, "t_fin": 5.5, "p": 2.0},
        {"motif": "KIDDER", "t_debut": 5.5, "t_fin": 9.5, "p_debut": 2.0, "t_inter": 8.0, "p_inter": 20.0, "p_fin": 120.0},
        {"motif": "PLATEAU", "t_debut": 9.5, "t_fin": 12.0, "p": 120.0},
        {"motif": "PLATEAU", "t_debut": 12.0, "t_fin": 13.5, "p": 350.0}],
    "trois_plateaux": [
        {"motif": "PLATEAU", "t_debut": 1.0, "t_fin": 4.0, "p": 10.0},
        {"motif": "PLATEAU", "t_debut": 4.0, "t_fin": 7.0, "p": 40.0},
        {"motif": "PLATEAU", "t_debut": 7.0, "t_fin": 8.5, "p": 25.0}],
    "deux_droites_demi_gaussienne": [
        {"motif": "PICKET", "t_debut": 0.0, "t_fin": 0.5, "t_centre": 0.25, "p_max": 15.0, "fwhm": 0.22, "m": 2.5},
        {"motif": "DROITE", "t_debut": 1.5, "t_fin": 5.0, "p_debut": 0.0, "p_fin": 10.0},
        {"motif": "DROITE", "t_debut": 5.0, "t_fin": 7.0, "p_debut": 10.0, "p_fin": 60.0},
        {"motif": "DEMI_GAUSSIENNE", "t_debut": 7.0, "t_fin": 10.0, "p_debut": 60.0, "p_fin": 250.0, "m": 3.0}],
}


def ecrire_cas_tests(dossier):
    if dossier.exists():
        shutil.rmtree(dossier)
    for nom, recette in CAS_TESTS.items():
        rep = dossier / nom
        rep.mkdir(parents=True)
        temps, p = courbe_de(recette, nb_points=1000)
        ecrire_shot(rep / "shot.dat", temps, p)
        (rep / "recette.json").write_text(json.dumps(recette, indent=2), encoding="utf-8")
    # Le shot de référence CAS 1 (courbe "réelle", zones connues à la main)
    rep = dossier / "shot_Choc_CAS1"
    rep.mkdir(parents=True)
    shutil.copy2(DOSSIER_SCRIPT / "shot_Choc_CAS1.dat", rep / "shot.dat")
    zones = [("PICKET", 0.0, 0.4), ("PLATEAU", 2.5, 6.5), ("KIDDER", 6.5, 10.5),
             ("PLATEAU", 10.5, 13.1), ("PLATEAU", 13.1, 14.24)]
    (rep / "zones.json").write_text(json.dumps(
        [{"motif": m, "t_debut": a, "t_fin": b} for m, a, b in zones], indent=2), encoding="utf-8")


# ==============================================================================
# 4. PROGRAMME PRINCIPAL
# ==============================================================================
def tracer_apercu(courbes, t_max, recettes, fichier):
    fig, axes = plt.subplots(3, 4, figsize=(18, 10))
    for k, ax in enumerate(axes.ravel()):
        temps = np.linspace(0, t_max[k], courbes.shape[1])
        for z in recette_vers_zones(recettes[k]):
            ax.axvspan(z["t_debut"], z["t_fin"], color=COULEURS[z["motif"]], alpha=0.4, lw=0)
            ax.axvline(z["t_debut"], color="grey", lw=0.6)
        ax.plot(temps, courbes[k], color="black", lw=1.3)
        ax.set_title(" → ".join(z["motif"][:7] for z in recette_vers_zones(recettes[k])), fontsize=7)
        ax.grid(alpha=0.25)
    from matplotlib.patches import Patch
    fig.legend(handles=[Patch(color=c, alpha=0.5, label=m) for m, c in COULEURS.items() if m != "RIEN"],
               loc="upper center", ncol=5)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(fichier, dpi=110)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--sortie", type=Path, default=DOSSIER_SCRIPT / "base")
    parser.add_argument("--nb-courbes", type=int, default=8000)
    parser.add_argument("--graine", type=int, default=GRAINE)
    args = parser.parse_args()
    args.sortie.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.graine)

    courbes = np.zeros((args.nb_courbes, NB_POINTS_GEN), dtype=np.float32)
    t_max = np.zeros(args.nb_courbes, dtype=np.float32)
    recettes = []
    for i in range(args.nb_courbes):
        recette = arrondir(tirer_recette(rng))
        temps, p = courbe_de(recette, rng)
        courbes[i], t_max[i] = p, temps[-1]
        recettes.append(recette)
        if (i + 1) % 1000 == 0:
            print(f"  {i + 1}/{args.nb_courbes} courbes", flush=True)

    np.savez_compressed(args.sortie / "base_geom.npz", courbes=courbes, t_max=t_max)
    (args.sortie / "recettes.json").write_text(json.dumps(recettes), encoding="utf-8")
    tracer_apercu(courbes, t_max, recettes, args.sortie / "apercu_base.png")

    compte = {}
    nb_repetitions = 0
    for r in recettes:
        zs = recette_vers_zones(r)
        for a, b in zip(zs, zs[1:]):
            nb_repetitions += a["motif"] == b["motif"] and abs(a["t_fin"] - b["t_debut"]) < 1e-9
        for z in zs:
            compte[z["motif"]] = compte.get(z["motif"], 0) + 1
    print(f"{args.nb_courbes} courbes dans {args.sortie.resolve()}")
    print(f"  zones par motif : {compte}")
    print(f"  enchaînements de deux zones identiques : {nb_repetitions}")

    ecrire_cas_tests(DOSSIER_SCRIPT / "cas_tests")
    print(f"Cas tests écrits dans {(DOSSIER_SCRIPT / 'cas_tests').resolve()}")


if __name__ == "__main__":
    main()
