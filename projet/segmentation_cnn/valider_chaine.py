"""
Validation de TOUTE la chaîne sur des courbes jamais vues (autre graine que la base d'entraînement) :

    recette vraie ──► courbe ──► U-Net ──► zones ──► ajustement ──► recette trouvée ──► courbe reconstruite
         │                                   │                            │                     │
         └──────────── comparé ──────────────┴────────────────────────────┴─────────────────────┘

On mesure, pour chaque courbe :
    1. les ZONES     : la suite de motifs trouvée est-elle exactement la vraie ? sinon, quel type d'erreur ?
    2. les PARAMÈTRES: écart entre les paramètres trouvés et les vrais (si la suite de zones est exacte)
    3. la COURBE     : R² et RMSE entre la courbe et sa reconstruction

Lancement :  python valider_chaine.py  [--nb 200] [--bruit 0.01] [--graine 2026]
Sorties   :  validation_chaine/rapport.json, pires_cas.png (zones fausses en premier), histogrammes.png
"""
import argparse
import json
from pathlib import Path
import numpy as np

from motifs import assembler_courbe, recette_vers_zones, PARAMETRES, COULEURS
from generer_base import tirer_recette, courbe_de, arrondir
from unet_segmentation import charger_modele, segmenter
from analyser_shot import ajuster_recette

DOSSIER_SCRIPT = Path(__file__).resolve().parent
NON_COMPARES = {"t_inter", "p_inter"}     # KIDDER : point intermédiaire choisi par convention (cf. analyser_shot)


def type_erreur(motifs_vrais, motifs_trouves):
    if motifs_trouves == motifs_vrais:
        return "exacte"
    if len(motifs_trouves) < len(motifs_vrais):
        return "zone manquée (2 zones fusionnées)"
    if len(motifs_trouves) > len(motifs_vrais):
        return "zone en trop (1 zone coupée en 2)"
    return "bon nombre de zones, mauvais motif"


def ecarts_parametres(vraie, trouvee, p_max):
    """Écarts zone par zone : limites en ps, puissances en % (du vrai niveau, plancher 1 % de Pmax), reste en %."""
    ecarts = {}
    for bv, bt in zip(vraie, trouvee):
        m = bv["motif"]
        for cle in ("t_debut", "t_fin"):
            ecarts.setdefault(f"{m}.{cle} (ps)", []).append(1e3 * abs(bt[cle] - bv[cle]))
        for nom in PARAMETRES[m]:
            if nom in NON_COMPARES:
                continue
            if nom == "t_centre":
                ecarts.setdefault(f"{m}.{nom} (ps)", []).append(1e3 * abs(bt[nom] - bv[nom]))
            else:
                plancher = 0.01 * p_max if nom.startswith("p") else 1e-9
                ecarts.setdefault(f"{m}.{nom} (%)", []).append(
                    100 * abs(bt[nom] - bv[nom]) / max(abs(bv[nom]), plancher))
    return ecarts


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--nb", type=int, default=200, help="nombre de courbes testées")
    parser.add_argument("--bruit", type=float, default=0.0, help="bruit ajouté, en fraction du max (ex. 0.01)")
    parser.add_argument("--graine", type=int, default=2026, help="différente de celle de la base (42)")
    parser.add_argument("--modele", type=Path, default=DOSSIER_SCRIPT / "modele")
    parser.add_argument("--sortie", type=Path, default=DOSSIER_SCRIPT / "validation_chaine")
    args = parser.parse_args()
    args.sortie.mkdir(parents=True, exist_ok=True)

    modele = charger_modele(args.modele)
    rng = np.random.default_rng(args.graine)
    resultats, ecarts = [], {}
    for i in range(args.nb):
        vraie = arrondir(tirer_recette(rng))
        temps, p_propre = courbe_de(vraie, rng, nb_points=1000)
        p = np.clip(p_propre + args.bruit * p_propre.max() * rng.standard_normal(len(p_propre)), 0, None)

        zones, _ = segmenter(modele, temps, p)
        trouvee, lissage = ajuster_recette(zones, temps, p)
        p_rec = assembler_courbe(trouvee, temps, lissage)
        # la reconstruction est comparée à la courbe SANS bruit : c'est elle qu'on veut retrouver
        rmse = float(np.sqrt(np.mean((p_rec - p_propre) ** 2)))
        r2 = 1 - float(np.sum((p_rec - p_propre) ** 2) / np.sum((p_propre - p_propre.mean()) ** 2))

        mv = [z["motif"] for z in recette_vers_zones(vraie)]
        mt = [b["motif"] for b in trouvee]
        erreur = type_erreur(mv, mt)
        repetition = any(a == b for a, b in zip(mv, mv[1:]))
        if erreur == "exacte":
            for k, v in ecarts_parametres(recette_vers_zones_complete(vraie), trouvee, p_propre.max()).items():
                ecarts.setdefault(k, []).extend(v)
        resultats.append({"i": i, "erreur": erreur, "repetition": repetition, "r2": r2,
                          "rmse_pct": 100 * rmse / p_propre.max(), "vrais": mv, "trouves": mt,
                          "temps": temps, "p": p, "p_rec": p_rec, "vraie": vraie, "trouvee": trouvee})
        if (i + 1) % 25 == 0:
            print(f"  {i + 1}/{args.nb}", flush=True)

    rapport = resumer(resultats, ecarts, args)
    (args.sortie / "rapport.json").write_text(json.dumps(rapport, indent=2, ensure_ascii=False), encoding="utf-8")
    tracer(resultats, args.sortie)
    print(f"\nFigures et rapport dans {args.sortie.resolve()}")


def recette_vers_zones_complete(recette):
    """Blocs de la recette sans les RIEN, paramètres compris."""
    return [b for b in recette if b["motif"] != "RIEN"]


def resumer(resultats, ecarts, args):
    n = len(resultats)
    print(f"\n===== {n} courbes jamais vues, bruit {100 * args.bruit:.1f} % =====")
    print("\n1. ZONES")
    types = {}
    for r in resultats:
        types[r["erreur"]] = types.get(r["erreur"], 0) + 1
    for t, k in sorted(types.items(), key=lambda x: -x[1]):
        print(f"   {t:<38} {k:4d}  ({100 * k / n:.1f} %)")
    rep = [r for r in resultats if r["repetition"]]
    if rep:
        ok = sum(r["erreur"] == "exacte" for r in rep)
        print(f"   courbes avec 2 zones identiques qui se suivent : {100 * ok / len(rep):.1f} % exactes ({len(rep)} courbes)")

    print("\n2. PARAMÈTRES (courbes dont les zones sont exactes) — médiane | 90 % des cas en dessous de")
    tableau = {}
    for k in sorted(ecarts):
        v = np.array(ecarts[k])
        tableau[k] = {"mediane": round(float(np.median(v)), 3), "p90": round(float(np.percentile(v, 90)), 3), "n": len(v)}
        print(f"   {k:<32} {tableau[k]['mediane']:9.2f} | {tableau[k]['p90']:9.2f}   (n={len(v)})")

    r2 = np.array([r["r2"] for r in resultats])
    rm = np.array([r["rmse_pct"] for r in resultats])
    print("\n3. COURBE RECONSTRUITE")
    print(f"   R²          : médiane {np.median(r2):.5f} | 10 % des courbes en dessous de {np.percentile(r2, 10):.4f} | pire {r2.min():.4f}")
    print(f"   RMSE / Pmax : médiane {np.median(rm):.2f} % | 90 % en dessous de {np.percentile(rm, 90):.2f} % | pire {rm.max():.2f} %")
    print(f"   R² > 0,999 : {100 * np.mean(r2 > 0.999):.1f} % des courbes   |   R² > 0,99 : {100 * np.mean(r2 > 0.99):.1f} %")
    return {"nb_courbes": n, "bruit": args.bruit, "graine": args.graine, "zones": types,
            "parametres": tableau,
            "r2": {"mediane": float(np.median(r2)), "p10": float(np.percentile(r2, 10)), "min": float(r2.min())},
            "rmse_pct": {"mediane": float(np.median(rm)), "p90": float(np.percentile(rm, 90)), "max": float(rm.max())},
            "pires_cas": [{"i": r["i"], "erreur": r["erreur"], "r2": r["r2"], "vrais": r["vrais"], "trouves": r["trouves"]}
                          for r in sorted(resultats, key=lambda r: r["r2"])[:10]]}


def tracer(resultats, dossier):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    # Histogrammes : R² et erreur relative
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    r2 = np.array([r["r2"] for r in resultats])
    axes[0].hist(np.log10(np.clip(1 - r2, 1e-7, 1)), bins=30, color="#2a78d6")
    axes[0].set_xlabel("log10(1 - R²)   (à gauche = meilleur ; -3 ⇔ R² = 0,999)")
    axes[0].set_ylabel("nombre de courbes")
    axes[1].hist([r["rmse_pct"] for r in resultats], bins=30, color="#1baf7a")
    axes[1].set_xlabel("RMSE / Pmax (%)")
    for ax in axes:
        ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(dossier / "histogrammes.png", dpi=120)
    plt.close(fig)

    # Les 8 pires cas : d'abord les zones fausses, puis les R² les plus faibles
    fausses = [r for r in resultats if r["erreur"] != "exacte"]
    pires = (fausses + sorted([r for r in resultats if r["erreur"] == "exacte"], key=lambda r: r["r2"]))[:8]
    fig, axes = plt.subplots(len(pires), 1, figsize=(12, 2.4 * len(pires)))
    for ax, r in zip(np.atleast_1d(axes), pires):
        for b in r["trouvee"]:
            ax.axvspan(b["t_debut"], b["t_fin"], color=COULEURS[b["motif"]], alpha=0.4, lw=0)
        for z in recette_vers_zones(r["vraie"]):
            for tb in (z["t_debut"], z["t_fin"]):
                ax.axvline(tb, color="black", ls="--", lw=0.8)
        ax.plot(r["temps"], r["p"], color="black", lw=1.6)
        ax.plot(r["temps"], r["p_rec"], color="crimson", ls="--", lw=1.3)
        ax.set_title(f"#{r['i']}  R²={r['r2']:.4f}  [{r['erreur']}]\n vrai : {' → '.join(r['vrais'])}\n"
                     f" trouvé : {' → '.join(r['trouves'])}", fontsize=7.5, loc="left")
        ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(dossier / "pires_cas.png", dpi=110)
    plt.close(fig)


if __name__ == "__main__":
    main()
