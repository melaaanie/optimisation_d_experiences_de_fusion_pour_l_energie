import sys
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

# Chemin par défaut vers un .dat grossier (modifiable ici ou via le terminal)
entree = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("RES/rep_0237/shot.dat")

# Accepte aussi bien le chemin direct vers shot.dat que vers le dossier rep_XXXX
if entree.is_dir():
    dossier_parent = entree
    fichier_grossier = dossier_parent / "shot.dat"
else:
    fichier_grossier = entree
    dossier_parent = fichier_grossier.parent

def charger_courbe(chemin):
    donnees = np.loadtxt(chemin)
    temps, puissance = donnees[:, 0], donnees[:, 1]
    if np.max(temps) < 1e-3:
        temps = temps * 1e9  # Conversion automatique s -> ns
    return temps, puissance

# 1. Chargement du profil grossier (parent)
t_grossier, p_grossier = charger_courbe(fichier_grossier)

# 2. Recherche de tous les shot.dat dans le sous-dossier raffines/
dossier_raffines = dossier_parent / "raffines"
fichiers_raffines = sorted(dossier_raffines.glob("rep_*/shot.dat")) if dossier_raffines.is_dir() else []

# 3. Tracé
plt.figure(figsize=(10, 5))

for i, f_raf in enumerate(fichiers_raffines):
    t_raf, p_raf = charger_courbe(f_raf)
    label = f"Variantes raffinées ({len(fichiers_raffines)})" if i == 0 else None
    plt.plot(t_raf, p_raf, color="royalblue", alpha=0.45, linewidth=1.1, label=label)

# Profil grossier tracé en noir par-dessus l'ensemble des variantes
plt.plot(t_grossier, p_grossier, color="black", linewidth=2.2, zorder=10, label="Profil grossier")

plt.title(f"Famille {dossier_parent.name} : profil grossier et {len(fichiers_raffines)} raffinés")
plt.xlabel("Temps (ns)")
plt.ylabel("Puissance (TW)")
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()