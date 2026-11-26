import sys
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

# Chemin par défaut (modifiable directement ici ou via le terminal)
chemin_fichier = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("shot_Choc_CAS1.dat")

# 1. Chargement des deux colonnes avec NumPy (temps en s, puissance en TW)
donnees = np.loadtxt(chemin_fichier)
temps = donnees[:, 0]
puissance = donnees[:, 1]

# 2. Conversion automatique des secondes en nanosecondes (ns)
if np.max(temps) < 1e-3:
    temps = temps * 1e9

# 3. Tracé simple de la courbe
plt.figure(figsize=(9, 4.5))
plt.plot(temps, puissance, color="royalblue", linewidth=2)
plt.title(f"Impulsion laser : {chemin_fichier}")
plt.xlabel("Temps (ns)")
plt.ylabel("Puissance (TW)")
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()