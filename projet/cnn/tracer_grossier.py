import sys
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

# Chemins par défaut (dans le même répertoire que le script)
DOSSIER_SCRIPT = Path(__file__).resolve().parent
fichier_reference = Path(sys.argv[1]) if len(sys.argv) > 1 else DOSSIER_SCRIPT / "shot_Choc_CAS1.dat"
dossier_res = Path(sys.argv[2]) if len(sys.argv) > 2 else DOSSIER_SCRIPT / "RES"


def charger_courbe(chemin):
    donnees = np.loadtxt(chemin)
    temps, puissance = donnees[:, 0], donnees[:, 1]
    if np.max(temps) < 1e-3:
        temps = temps * 1e9  # Conversion automatique s -> ns
    return temps, puissance


# 1. Chargement de la courbe de référence
t_ref, p_ref = charger_courbe(fichier_reference)

# 2. Recherche de tous les profils grossiers dans RES/rep_XXXX (hors rep_0000 qui est la référence)
fichiers_grossiers = sorted(
    f for f in dossier_res.glob("rep_*/shot.dat")
    if f.parent.name != "rep_0000"
)

# 3. Tracé
plt.figure(figsize=(10, 5))

for i, f_gros in enumerate(fichiers_grossiers):
    t_gros, p_gros = charger_courbe(f_gros)
    label = f"Profils grossiers ({len(fichiers_grossiers)})" if i == 0 else None
    plt.plot(t_gros, p_gros, color="royalblue", alpha=0.2, linewidth=1.0, label=label)

# Courbe de référence tracée en noir par-dessus l'ensemble des profils grossiers
plt.plot(t_ref, p_ref, color="black", linewidth=2.2, zorder=10, label=f"Référence ({fichier_reference.name})")

plt.title(f"Ensemble des {len(fichiers_grossiers)} profils grossiers autour de {fichier_reference.name}")
plt.xlabel("Temps (ns)")
plt.ylabel("Puissance (TW)")
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()