# CNN : d'un shot à sa recette (zones + paramètres)

Objectif : prendre un shot (ex. `shot_Choc_CAS1.dat`), retrouver ses zones (PICKET, PLATEAU, DROITE,
KIDDER, DEMI_GAUSSIENNE) et les paramètres de chaque zone, puis le retracer. La recette obtenue est
l'entrée du futur nucknuck généralisé.

```
shot.dat ──► U-Net 1D ──► zones ──► ajustement des paramètres ──► recette ──► nucknuck généralisé ──► courbe
             (motif par point          (moindres carrés sur        (JSON)       motifs.assembler_courbe
              + carte des frontières)   toute la courbe)
```

## Fichiers

| Fichier | Rôle |
|---|---|
| `motifs.py` | Fonctions des motifs et **nucknuck généralisé** `assembler_courbe(recette, temps)` |
| `generer_base.py` | Base d'entraînement : recettes aléatoires → courbes (`base/`) + shots de contrôle (`cas_tests/`) |
| `unet_segmentation.py` | U-Net 1D (entraînement) et passage sorties du réseau → zones |
| `analyser_shot.py` | Shot → zones → paramètres → reconstruction + figure |
| `modele/` | Réseau entraîné (`unet.keras`), courbe de loss, exemples de validation |
| `cas_tests/` | Shots de contrôle, dont `shot_Choc_CAS1` |

## Utilisation

```bash
python generer_base.py                 # 8000 courbes dans base/ + cas_tests/   (~30 s)
python unet_segmentation.py            # entraîne le U-Net -> modele/unet.keras (suivi : modele/historique.csv)
python unet_segmentation.py --evaluer-seulement   # réévalue le modèle sauvegardé, sans réentraîner
python analyser_shot.py                # analyse tous les cas_tests/ -> reconstruction.png
python analyser_shot.py mon_shot.dat   # un shot quelconque
python analyser_shot.py --zones-vraies # teste l'ajustement seul (zones lues dans recette.json/zones.json)
python valider_chaine.py               # valide TOUTE la chaîne sur 200 courbes jamais vues
python valider_chaine.py --bruit 0.01 --sortie validation_chaine_bruit1pct   # idem avec 1 % de bruit
```

## Comment vérifier que ça marche

1. **Le réseau seul** (`unet_segmentation.py`, fin d'entraînement) : % de suites de zones exactes,
   `modele/loss.png` (la validation doit suivre l'entraînement), `modele/exemples_validation.png`.
2. **Toute la chaîne** (`valider_chaine.py`) sur des courbes dont on connaît les vrais paramètres :
   zones exactes ? écart sur chaque paramètre ? R² de la reconstruction ? → `validation_chaine/`.
   Attention : le R² reste excellent même quand les zones sont fausses (l'ajustement compense),
   il faut donc juger d'abord sur les zones et les paramètres.
3. **Les cas tests et le vrai shot** (`analyser_shot.py`) : regarder `reconstruction.png` de chaque cas.
4. **Isoler une erreur** : `--zones-vraies` dit si le problème vient du U-Net ou de l'ajustement.

Pour chaque shot analysé : `zones_predites.json`, `recette_reconstruite.json` (paramètres de chaque zone,
lissage, RMSE, R²) et `reconstruction.png` (échelle linéaire, échelle log, sorties du U-Net).

## Deux zones identiques qui se suivent

Le U-Net a deux sorties : le motif de chaque point **et** une carte des frontières (un pic à chaque limite
de zone). Deux PLATEAU qui se suivent ont le même motif partout, mais un pic de frontière entre eux :
les zones sont découpées aux pics **et** aux changements de motif. La base d'entraînement contient
beaucoup d'enchaînements de motifs identiques (PLATEAU→PLATEAU, DROITE→DROITE, …) avec un vrai saut
de niveau ou de pente.

## Résultats actuels (8000 courbes, 40 époques, ~20 min sur CPU)

Sur les 1200 courbes de validation :
- 99,1 % des points ont le bon motif ;
- 93,2 % des courbes ont exactement la bonne suite de zones (94,5 % pour celles qui ont deux zones
  identiques qui se suivent) ;
- erreur médiane sur les limites : 3 ps.

Chaîne complète (`valider_chaine.py`, 200 courbes jamais vues) : 95,5 % de zones exactes, R² > 0,999 sur
100 % des courbes. Avec 1 % de bruit : seulement 51 % de zones exactes (coupures parasites) → il faudra
réentraîner avec du bruit réaliste si les shots à analyser sont bruités.

Les 6 cas de `cas_tests/` ont la bonne suite de zones, dont `shot_Choc_CAS1` (R² = 0,9994 après ajustement).
Les erreurs restantes viennent surtout de limites placées dans une partie plate (fin d'une
DEMI_GAUSSIENNE saturée suivie d'un KIDDER qui démarre à plat), où la position est ambiguë.

## Pourquoi les paramètres viennent d'un ajustement et pas du réseau

Le réseau donne la structure (nombre, type et limites approximatives des zones). Les paramètres sont
ensuite ajustés tous ensemble (limites comprises) pour que `assembler_courbe` reproduise le shot. C'est
plus précis qu'une régression par le réseau et ça marche pour un nombre quelconque de zones.
Un KIDDER est décrit par `p_debut, t_inter, p_inter, p_fin` avec `t_inter` fixé à 65 % de la zone
(l'arctangente passe par n'importe quel point de la courbe : un seul point intermédiaire suffit).
