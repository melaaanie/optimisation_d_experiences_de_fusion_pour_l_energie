# 06_conv1d_calibration_beta/calibration_beta_conv1d.py
#
# Version Conv1D (04_conv1d_beta_constant/generateur_conv1d_constant.py, β constant), entraînée une fois pour chaque
# valeur de VALEURS_BETA. Pour chaque valeur : courbe de loss et figure de
# comparaison dans resultats/beta_<valeur>/. À la fin : une figure qui met
# tous les beta côte à côte (resultats/comparaison_beta.png) et un tableau
# (resultats/resultats_beta.csv). Pour chaque beta, le script compte aussi
# les dimensions actives du latent (KL moyen > 0,01 sur les familles de test).

import os
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
import matplotlib.pyplot as plt


# ============================================================
# CONFIGURATION
# ============================================================

_DOSSIER = os.path.dirname(os.path.abspath(__file__))
_RACINE = os.path.dirname(_DOSSIER)          # dossier du projet (contient BaseDeDonnees)
FICHIER_DATASET = os.path.join(_RACINE, "BaseDeDonnees", "dataset_Choc_CAS1_500", "dataset_Choc_CAS1.npy")
DOSSIER_SORTIE = os.path.join(_DOSSIER, "resultats")

FICHIER_MODELE = os.path.join(DOSSIER_SORTIE, "cvae_laser.keras")
FICHIER_GENERES = os.path.join(DOSSIER_SORTIE, "profils_generes.npy")

NB_POINTS = 512
TAILLE_GROUPE = 21
LATENT_DIM = 16

BATCH_SIZE = 128
EPOCHS = 300
LEARNING_RATE = 1e-3
BETA_KL = 1e-3           # plus utilisé directement : voir VALEURS_BETA
VALEURS_BETA = [1e-4, 3e-5, 1e-5, 3e-6]   # les valeurs de beta à tester
AFFICHER = False         # True pour ouvrir les figures (bloque à chaque figure)

ECHELLE = 720.0         # puissance max du dataset (TW)

NB_GENERATIONS = 50
INDICE_GROUPE = 0

GRAINE = 42

np.random.seed(GRAINE)
tf.random.set_seed(GRAINE)


# ============================================================
# CHARGEMENT DU DATASET
# ============================================================

def charger_dataset(chemin):
    if not os.path.isfile(chemin):
        raise FileNotFoundError(
            f"Dataset introuvable : {chemin}"
        )

    dataset = np.load(
        chemin,
        allow_pickle=True
    ).item()

    if "original" not in dataset or "update" not in dataset:
        raise KeyError(
            "Le fichier doit contenir les clés "
            "'original' et 'update'."
        )

    originals = np.asarray(
        dataset["original"],
        dtype=np.float32
    )

    updates = np.asarray(
        dataset["update"],
        dtype=np.float32
    )

    if originals.ndim != 2 or originals.shape[1] != NB_POINTS:
        raise ValueError(
            f"'original' doit avoir la forme (N, {NB_POINTS}), "
            f"forme reçue : {originals.shape}"
        )

    if (
        updates.ndim != 3
        or updates.shape[0] != originals.shape[0]
        or updates.shape[1] != TAILLE_GROUPE
        or updates.shape[2] != NB_POINTS
    ):
        raise ValueError(
            f"'update' doit avoir la forme "
            f"(N, {TAILLE_GROUPE}, {NB_POINTS}), "
            f"forme reçue : {updates.shape}"
        )

    if len(originals) == 0:
        raise ValueError("Le dataset ne contient aucun groupe.")

    if (
        not np.isfinite(originals).all()
        or not np.isfinite(updates).all()
    ):
        raise ValueError(
            "Le dataset contient des valeurs NaN ou infinies."
        )

    # Répéter chaque profil original pour ses 50 modifications
    x_original = np.repeat(
        originals[:, np.newaxis, :],
        TAILLE_GROUPE,
        axis=1
    )

    # Aplatir les groupes :
    # une ligne = une paire original / modifié
    x_original = x_original.reshape(-1, NB_POINTS)
    x_modified = updates.reshape(-1, NB_POINTS)

    print("\nDataset chargé")
    print("------------------------------")
    print(f"Nombre de groupes : {len(originals)}")
    print(f"Nombre de paires : {len(x_original)}")
    print(f"Forme des originaux : {x_original.shape}")
    print(f"Forme des modifications : {x_modified.shape}")

    return originals, updates, x_original, x_modified


# ============================================================
# CONSTRUCTION DU CVAE
# ============================================================

def construire_cvae():
    # --------------------------------------------------------
    # Encodeur : q(z | original, modified)
    # --------------------------------------------------------

    original_input = keras.Input(
        shape=(NB_POINTS,),
        name="original_encodeur"
    )

    modified_input = keras.Input(
        shape=(NB_POINTS,),
        name="modified_encodeur"
    )

    # ← Conv1D : les deux courbes deviennent 2 canaux superposés, forme (512, 2),
    # au lieu d'être mises bout à bout en un vecteur de 1024 valeurs.
    x = layers.Concatenate(axis=-1)([
        layers.Reshape((NB_POINTS, 1))(original_input),
        layers.Reshape((NB_POINTS, 1))(modified_input),
    ])
    x = layers.Rescaling(1.0 / ECHELLE)(x)

    # ← Conv1D : 4 convolutions de pas 2. Chacune divise la longueur par 2 :
    # (512, 2) -> (256, 16) -> (128, 32) -> (64, 64) -> (32, 64)
    for filtres, noyau in ((16, 7), (32, 5), (64, 5), (64, 3)):
        x = layers.Conv1D(filtres, noyau, strides=2, padding="same", activation="relu")(x)

    # ← Conv1D : on aplatit (32 × 64 = 2048 valeurs), puis une petite couche Dense
    x = layers.Flatten()(x)
    x = layers.Dense(128, activation="relu")(x)

    z_mean = layers.Dense(
        LATENT_DIM,
        name="z_mean"
    )(x)

    z_log_var = keras.layers.Dense(
        LATENT_DIM,
        name="z_log_var_brut"
    )(x)

    z_log_var = keras.layers.Lambda(
        lambda t: tf.clip_by_value(t, -10.0, 10.0),
        name="z_log_var"
    )(z_log_var)

    def echantillonner(args):
        mean, log_var = args
        epsilon = tf.random.normal(
            shape=tf.shape(mean)
        )
        return mean + tf.exp(0.5 * log_var) * epsilon

    z = layers.Lambda(
        echantillonner,
        name="echantillonnage"
    )([z_mean, z_log_var])

    encodeur = keras.Model(
        [original_input, modified_input],
        [z_mean, z_log_var, z],
        name="encodeur"
    )

    # --------------------------------------------------------
    # Décodeur : p(modified | original, z)
    # --------------------------------------------------------

    condition_input = keras.Input(
        shape=(NB_POINTS,),
        name="condition_original"
    )

    latent_input = keras.Input(
        shape=(LATENT_DIM,),
        name="latent"
    )

    condition_norm = layers.Rescaling(1.0 / ECHELLE)(condition_input)

    # ← Conv1D : le profil grossier passe par les mêmes 4 convolutions que dans
    # l'encodeur : (512, 1) -> (32, 64) caractéristiques
    c = layers.Reshape((NB_POINTS, 1))(condition_norm)
    for filtres, noyau in ((16, 7), (32, 5), (64, 5), (64, 3)):
        c = layers.Conv1D(filtres, noyau, strides=2, padding="same", activation="relu")(c)

    # ← Conv1D : z est transformé en 32 × 16 valeurs pour être collé à ces caractéristiques
    zz = layers.Dense(32 * 16, activation="relu")(latent_input)
    zz = layers.Reshape((32, 16))(zz)
    x = layers.Concatenate(axis=-1)([c, zz])          # (32, 80)

    # ← Conv1D : 4 convolutions transposées de pas 2, qui multiplient la longueur par 2 :
    # (32, 80) -> (64, 64) -> (128, 32) -> (256, 16) -> (512, 16)
    for filtres, noyau in ((64, 3), (32, 5), (16, 5), (16, 7)):
        x = layers.Conv1DTranspose(filtres, noyau, strides=2, padding="same", activation="relu")(x)

    # ← Conv1D : une dernière convolution donne 1 valeur par point (sans activation)
    x = layers.Conv1D(1, 7, padding="same")(x)       # (512, 1)
    ecart = layers.Flatten(name="ecart_normalise")(x)  # (512,)
    ecart_tw = layers.Rescaling(ECHELLE)(ecart)
    output = layers.Add(name="profil_genere")([condition_input, ecart_tw])

    decodeur = keras.Model(
        [condition_input, latent_input],
        output,
        name="decodeur"
    )

    # --------------------------------------------------------
    # CVAE avec fonction de perte compatible Keras 3
    # --------------------------------------------------------

    class CVAE(keras.Model):
        def __init__(self, encodeur, decodeur):
            super().__init__(name="cvae_laser")
            self.encodeur = encodeur
            self.decodeur = decodeur
            self.beta_kl = tf.Variable(BETA_KL, trainable=False)   # ← β constant (valeur fixée dans entrainer)

            self.loss_tracker = keras.metrics.Mean(
                name="loss"
            )
            self.reconstruction_tracker = keras.metrics.Mean(
                name="reconstruction_loss"
            )
            self.kl_tracker = keras.metrics.Mean(
                name="kl_loss"
            )

        @property
        def metrics(self):
            return [
                self.loss_tracker,
                self.reconstruction_tracker,
                self.kl_tracker,
            ]
        
        def train_step(self, data):
            inputs, targets, sample_weight = (
                keras.utils.unpack_x_y_sample_weight(data)
            )
            original, modified = inputs

            with tf.GradientTape() as tape:
                reconstruction, z_mean, z_log_var = self(
                    [original, modified], training=True
                )

                reconstruction_loss = tf.reduce_mean(
                    tf.reduce_mean(
                        tf.square((modified - reconstruction) / ECHELLE),
                        axis=-1
                    )
                )

                kl_loss = -0.5 * tf.reduce_mean(
                    tf.reduce_sum(
                        1.0 + z_log_var
                        - tf.square(z_mean)
                        - tf.exp(z_log_var),
                        axis=-1
                    )
                )

                loss = reconstruction_loss + self.beta_kl * kl_loss

            gradients = tape.gradient(
                loss, self.trainable_variables
            )
            self.optimizer.apply_gradients(
                zip(gradients, self.trainable_variables)
            )

            self.loss_tracker.update_state(loss)
            self.reconstruction_tracker.update_state(reconstruction_loss)
            self.kl_tracker.update_state(kl_loss)

            return {
                "loss": self.loss_tracker.result(),
                "reconstruction_loss": self.reconstruction_tracker.result(),
                "kl_loss": self.kl_tracker.result(),
            }

        def test_step(self, data):
            inputs, targets, sample_weight = (
                keras.utils.unpack_x_y_sample_weight(data)
            )
            original, modified = inputs

            reconstruction, z_mean, z_log_var = self(
                [original, modified], training=False
            )

            reconstruction_loss = tf.reduce_mean(
                tf.reduce_mean(
                    tf.square((modified - reconstruction) / ECHELLE),
                    axis=-1
                )
            )

            kl_loss = -0.5 * tf.reduce_mean(
                tf.reduce_sum(
                    1.0 + z_log_var
                    - tf.square(z_mean)
                    - tf.exp(z_log_var),
                    axis=-1
                )
            )

            loss = reconstruction_loss + self.beta_kl * kl_loss

            self.loss_tracker.update_state(loss)
            self.reconstruction_tracker.update_state(reconstruction_loss)
            self.kl_tracker.update_state(kl_loss)

            return {
                "loss": self.loss_tracker.result(),
                "reconstruction_loss": self.reconstruction_tracker.result(),
                "kl_loss": self.kl_tracker.result(),
            }
            
        def call(self, inputs, training=False):
            original, modified = inputs

            # Encoder la paire original / modifié
            z_mean, z_log_var, z = self.encodeur(
                [original, modified],
                training=training
            )

            # Reconstruire un profil modifié à partir de l'original et du latent
            reconstruction = self.decodeur(
                [original, z],
                training=training
            )

            return reconstruction, z_mean, z_log_var
    
    cvae = CVAE(encodeur, decodeur)

    cvae.compile(
        optimizer=keras.optimizers.Adam(
            learning_rate=LEARNING_RATE
        )
    )

    return cvae, encodeur, decodeur


# ============================================================
# ENTRAINEMENT
# ============================================================

def entrainer(cvae, x_original, x_modified, beta_kl):
    cvae.beta_kl.assign(beta_kl)   # ← β constant : la même valeur à toutes les époques (pas de montée)
    nb = len(x_original)

    rng = np.random.default_rng(GRAINE)
    indices = rng.permutation(nb)

    x_original = x_original[indices]
    x_modified = x_modified[indices]

    if nb >= 10:
        nb_val = max(1, int(0.1 * nb))

        x_orig_train = x_original[:-nb_val]
        x_mod_train = x_modified[:-nb_val]

        x_orig_val = x_original[-nb_val:]
        x_mod_val = x_modified[-nb_val:]

        validation_data = (
            [x_orig_val, x_mod_val],
            x_mod_val
        )
    else:
        x_orig_train = x_original
        x_mod_train = x_modified
        validation_data = None

    historique = cvae.fit(
        [x_orig_train, x_mod_train],
        x_mod_train,
        validation_data=validation_data,
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        shuffle=True,
        callbacks=[
            keras.callbacks.EarlyStopping(
                monitor="val_loss",
                patience=100,
                restore_best_weights=True,
                verbose=1
            ),
        ],
        verbose=1
    )

    return historique


# ============================================================
# GENERATION DE PROFILS
# ============================================================

def generer_profils(decodeur, profil_original, nb_generations=50):
    profil_original = np.asarray(
        profil_original,
        dtype=np.float32
    )

    if profil_original.shape != (NB_POINTS,):
        raise ValueError(
            f"Le profil de référence doit contenir "
            f"{NB_POINTS} valeurs."
        )

    condition = np.repeat(
        profil_original[np.newaxis, :],
        nb_generations,
        axis=0
    )

    # Tirages latents indépendants
    z = np.random.normal(
        size=(nb_generations, LATENT_DIM)
    ).astype(np.float32)

    profils = decodeur.predict(
        [condition, z],
        verbose=0
    )

    return profils


def tracer_evolution_loss(historique, dossier_sortie, titre=""):
    """
    Trace l'évolution logarithmique des pertes pendant l'entraînement.
    """
    hist = historique.history
    epochs = np.arange(1, len(hist["loss"]) + 1)

    fig, ax = plt.subplots(figsize=(10, 6))

    ax.plot(
        epochs,
        hist["loss"],
        label="Loss entraînement",
        linewidth=2
    )

    if "val_loss" in hist:
        ax.plot(
            epochs,
            hist["val_loss"],
            label="Loss validation",
            linewidth=2
        )

    ax.set_yscale("log")
    ax.set_xlabel("Époque")
    ax.set_ylabel("Loss (échelle logarithmique)")
    ax.set_title(f"Évolution de la loss du CVAE {titre}")
    ax.grid(True, which="both", linestyle="--", alpha=0.4)
    ax.legend()
    fig.tight_layout()

    chemin = os.path.join(dossier_sortie, "loss_log.png")
    fig.savefig(chemin, dpi=200)
    if AFFICHER:
        plt.show()
    plt.close(fig)

    print(f"Courbe de loss sauvegardée : {chemin}")

def comparer_profils_test(
    decodeur,
    profil_original,
    updates_reels,
    indice_groupe, dossier_sortie, titre=""):
    """
    Compare les modifications réelles d'un groupe de test
    aux profils générés par le CVAE pour le même original.
    """

    updates_reels = np.asarray(updates_reels, dtype=np.float32)

    # Générer autant de profils que de modifications réelles
    updates_predits = generer_profils(
        decodeur,
        profil_original,
        nb_generations=len(updates_reels)
    )

    x = np.arange(NB_POINTS)

    # Statistiques des profils
    moyenne_reelle = np.mean(updates_reels, axis=0)
    moyenne_predite = np.mean(updates_predits, axis=0)

    ecart_type_reel = np.std(updates_reels, axis=0)
    ecart_type_predit = np.std(updates_predits, axis=0)

    # Indicateurs de comparaison des distributions
    rmse_moyenne = np.sqrt(
        np.mean((moyenne_reelle - moyenne_predite) ** 2)
    )

    rmse_ecart_type = np.sqrt(
        np.mean((ecart_type_reel - ecart_type_predit) ** 2)
    )

    print(f"\nComparaison du groupe de test {indice_groupe}")
    print("--------------------------------------------")
    print(f"RMSE des profils moyens : {rmse_moyenne:.6f}")
    print(f"RMSE des écarts-types : {rmse_ecart_type:.6f}")

    # Figure de comparaison
    fig, axes = plt.subplots(2, 2, figsize=(16, 10))

    # 1. Modifications réelles
    ax = axes[0, 0]
    ax.plot(
        x, profil_original,
        color="black", linewidth=2,
        label="Profil original"
    )

    for i, profil in enumerate(updates_reels):
        ax.plot(
            x, profil,
            alpha=0.20, linewidth=0.8,
            label="Updates réels" if i == 0 else None
        )

    ax.set_title("Jeu de test : modifications réelles")
    ax.set_xlabel("Indice du point")
    ax.set_ylabel("Puissance")
    ax.legend()
    ax.grid(alpha=0.25)

    # 2. Modifications générées
    ax = axes[0, 1]
    ax.plot(
        x, profil_original,
        color="black", linewidth=2,
        label="Profil original"
    )

    for i, profil in enumerate(updates_predits):
        ax.plot(
            x, profil,
            alpha=0.20, linewidth=0.8,
            label="Updates générés" if i == 0 else None
        )

    ax.set_title("CVAE : modifications générées")
    ax.set_xlabel("Indice du point")
    ax.set_ylabel("Puissance")
    ax.legend()
    ax.grid(alpha=0.25)

    # 3. Comparaison des profils moyens
    ax = axes[1, 0]
    ax.plot(
        x, moyenne_reelle,
        label="Moyenne réelle", linewidth=2
    )
    ax.plot(
        x, moyenne_predite,
        label="Moyenne générée", linewidth=2,
        linestyle="--"
    )
    ax.plot(
        x, profil_original,
        label="Original", color="black", alpha=0.7
    )
    ax.set_title(f"Profils moyens — RMSE = {rmse_moyenne:.4g}")
    ax.set_xlabel("Indice du point")
    ax.set_ylabel("Puissance")
    ax.legend()
    ax.grid(alpha=0.25)

    # 4. Comparaison de la dispersion
    ax = axes[1, 1]
    ax.plot(
        x, ecart_type_reel,
        label="Écart-type réel", linewidth=2
    )
    ax.plot(
        x, ecart_type_predit,
        label="Écart-type généré", linewidth=2,
        linestyle="--"
    )
    ax.set_title(f"Dispersion — RMSE = {rmse_ecart_type:.4g}")
    ax.set_xlabel("Indice du point")
    ax.set_ylabel("Écart-type de la puissance")
    ax.legend()
    ax.grid(alpha=0.25)

    fig.suptitle(
        f"Comparaison sur le groupe de test {indice_groupe} {titre}",
        fontsize=14
    )
    fig.tight_layout()

    chemin = os.path.join(
        dossier_sortie,
        f"comparaison_test_groupe_{indice_groupe}.png"
    )

    fig.savefig(chemin, dpi=200)
    if AFFICHER:
        plt.show()
    plt.close(fig)

    # Sauvegarder aussi les données comparées
    np.savez(
        os.path.join(
            dossier_sortie,
            f"comparaison_test_groupe_{indice_groupe}.npz"
        ),
        original=profil_original,
        updates_reels=updates_reels,
        updates_predits=updates_predits,
        moyenne_reelle=moyenne_reelle,
        moyenne_predite=moyenne_predite,
        ecart_type_reel=ecart_type_reel,
        ecart_type_predit=ecart_type_predit
    )

    print(f"Comparaison sauvegardée : {chemin}")

    return {
        "updates_predits": updates_predits,
        "moyenne_reelle": moyenne_reelle,
        "moyenne_predite": moyenne_predite,
        "ecart_type_reel": ecart_type_reel,
        "ecart_type_predit": ecart_type_predit,
        "rmse_moyenne": float(rmse_moyenne),
        "rmse_ecart_type": float(rmse_ecart_type),
    }


def evaluer_toutes_familles(decodeur, originals, updates, indices_test):
    """
    Les mêmes deux RMSE que comparer_profils_test, mais moyennées sur toutes
    les familles de test : une seule famille peut tomber bien ou mal par hasard.
    """
    rmse_moy, rmse_std = [], []
    for g in indices_test:
        reels = updates[g]
        generes = generer_profils(decodeur, originals[g], nb_generations=len(reels))
        rmse_moy.append(np.sqrt(np.mean((reels.mean(0) - generes.mean(0)) ** 2)))
        rmse_std.append(np.sqrt(np.mean((reels.std(0) - generes.std(0)) ** 2)))
    return float(np.mean(rmse_moy)), float(np.mean(rmse_std))


def dimensions_actives(encodeur, originals, updates, indices_test, seuil=0.01):
    """KL moyen de chaque dimension de z sur les paires de test.
    Une dimension dont le KL est quasi nul est abandonnée par le réseau."""
    xo = np.repeat(originals[indices_test], TAILLE_GROUPE, axis=0)
    xm = updates[indices_test].reshape(-1, NB_POINTS)
    mu, log_var, _ = encodeur.predict([xo, xm], verbose=0, batch_size=512)
    kl = 0.5 * (np.exp(log_var) + mu ** 2 - 1.0 - log_var).mean(axis=0)
    return int((kl > seuil).sum()), np.sort(kl)[::-1]


def nom_beta(beta):
    return f"{beta:.0e}"


def tracer_comparaison_beta(resultats, profil_original, updates_reels, indice_groupe, dossier_sortie):
    """
    Une colonne par valeur de beta, trois lignes comme la figure de comparaison :
      1. les profils générés sur la famille de test ;
      2. le profil moyen réel et généré ;
      3. l'écart-type réel et généré.
    Dans les titres : la RMSE sur la famille affichée et la moyenne sur les familles de test.
    """
    n = len(resultats)
    x = np.arange(NB_POINTS)
    fig, axes = plt.subplots(3, n, figsize=(4.8 * n, 13), squeeze=False)

    ymin = min(r["updates_predits"].min() for r in resultats)
    ymax = max(r["updates_predits"].max() for r in resultats)
    mmax = max(max(r["moyenne_predite"].max(), r["moyenne_reelle"].max()) for r in resultats)
    smax = max(max(r["ecart_type_predit"].max(), r["ecart_type_reel"].max()) for r in resultats)

    for j, r in enumerate(resultats):
        beta = nom_beta(r["beta"])

        # 1. Profils générés
        ax = axes[0, j]
        for profil in r["updates_predits"]:
            ax.plot(x, profil, alpha=0.3, linewidth=0.8)
        ax.plot(x, profil_original, color="black", linewidth=1.5, label="Profil original")
        ax.set_ylim(ymin - 20, ymax + 20)
        ax.set_title(f"β = {beta} : profils générés")

        # 2. Profils moyens
        ax = axes[1, j]
        ax.plot(x, r["moyenne_reelle"], linewidth=2, label="Moyenne réelle")
        ax.plot(x, r["moyenne_predite"], "--", linewidth=2, label="Moyenne générée")
        ax.plot(x, profil_original, color="black", alpha=0.7, label="Original")
        ax.set_ylim(-20, mmax * 1.05)
        ax.set_title(f"Profils moyens · RMSE {r['rmse_moyenne']:.1f}\n"
                     f"(moyenne des familles de test : {r['rmse_moyenne_toutes']:.1f})")

        # 3. Écarts-types
        ax = axes[2, j]
        ax.plot(x, r["ecart_type_reel"], linewidth=2, label="Écart-type réel")
        ax.plot(x, r["ecart_type_predit"], "--", linewidth=2, label="Écart-type généré")
        ax.set_ylim(0, smax * 1.05)
        ax.set_title(f"Dispersion · RMSE {r['rmse_ecart_type']:.1f}\n"
                     f"(moyenne des familles de test : {r['rmse_ecart_type_toutes']:.1f})")

    for i, nom_y in enumerate(["Puissance (TW)", "Puissance (TW)", "Écart-type (TW)"]):
        axes[i, 0].set_ylabel(nom_y)
        axes[i, 0].legend(loc="upper left")
    for ax in axes.flat:
        ax.set_xlabel("Indice du point")
        ax.grid(alpha=0.25)

    fig.suptitle(f"Effet de BETA_KL · famille de test {indice_groupe} · "
                 f"latent {LATENT_DIM}, β constant", fontsize=14)
    fig.tight_layout()
    chemin = os.path.join(dossier_sortie, "comparaison_beta.png")
    fig.savefig(chemin, dpi=150)
    if AFFICHER:
        plt.show()
    plt.close(fig)
    print(f"Figure de comparaison des beta : {chemin}")

# ============================================================
# PROGRAMME PRINCIPAL
# ============================================================

def main():
    os.makedirs(DOSSIER_SORTIE, exist_ok=True)

    # Charger les données
    originals, updates, x_original, x_modified = (
        charger_dataset(FICHIER_DATASET)
    )

    print("\nDiagnostic des données")
    print("-----------------------")

    for nom, tableau in [
        ("x_original", x_original),
        ("x_modified", x_modified),
    ]:
        print(f"\n{nom}")
        print("Min :", np.min(tableau))
        print("Max :", np.max(tableau))
        print("Moyenne :", np.mean(tableau))
        print("Écart-type :", np.std(tableau))
        print("Valeurs non finies :", np.count_nonzero(~np.isfinite(tableau)))

        # --------------------------------------------------------
    # Séparation par groupes : aucun groupe de test à l'entraînement
    # --------------------------------------------------------

    rng = np.random.default_rng(GRAINE)
    indices_groupes = rng.permutation(len(originals))

    nb_test = max(1, int(0.2 * len(originals)))

    indices_test = indices_groupes[:nb_test]
    indices_train = indices_groupes[nb_test:]

    originals_train = originals[indices_train]
    updates_train = updates[indices_train]

    print("\nSéparation entraînement / test")
    print("--------------------------------")
    print(f"Groupes d'entraînement : {len(indices_train)}")
    print(f"Groupes de test : {len(indices_test)}")

    # Aplatir uniquement les groupes d'entraînement
    x_orig_train = np.repeat(
        originals_train[:, np.newaxis, :],
        TAILLE_GROUPE,
        axis=1
    ).reshape(-1, NB_POINTS)

    x_mod_train = updates_train.reshape(-1, NB_POINTS)

    indice_test = int(indices_test[0])
    resultats = []

    for beta in VALEURS_BETA:
        print(f"\n==================== BETA_KL = {nom_beta(beta)} ====================")
        dossier = os.path.join(DOSSIER_SORTIE, f"beta_{nom_beta(beta)}")
        os.makedirs(dossier, exist_ok=True)

        # Même point de départ pour chaque beta : seule la valeur de beta change
        keras.backend.clear_session()
        np.random.seed(GRAINE)
        tf.random.set_seed(GRAINE)

        cvae, encodeur, decodeur = construire_cvae()
        historique = entrainer(cvae, x_orig_train, x_mod_train, beta)
        tracer_evolution_loss(historique, dossier, titre=f"(β = {nom_beta(beta)})")

        cvae.save_weights(os.path.join(dossier, "cvae_laser.weights.h5"))
        decodeur.save(os.path.join(dossier, "decodeur.keras"))

        # Mêmes tirages de z pour chaque beta
        np.random.seed(GRAINE)
        r = comparer_profils_test(
            decodeur=decodeur,
            profil_original=originals[indice_test],
            updates_reels=updates[indice_test],
            indice_groupe=indice_test,
            dossier_sortie=dossier,
            titre=f"(β = {nom_beta(beta)})"
        )
        np.save(os.path.join(dossier, "profils_generes.npy"), r["updates_predits"])

        np.random.seed(GRAINE)
        r["rmse_moyenne_toutes"], r["rmse_ecart_type_toutes"] = evaluer_toutes_familles(
            decodeur, originals, updates, indices_test)
        r["beta"] = beta
        r["dims_actives"], kl_dims = dimensions_actives(encodeur, originals, updates, indices_test)
        print(f"Dimensions actives : {r['dims_actives']} / {LATENT_DIM}  (KL : {np.round(kl_dims, 2)})")
        r["epochs_effectuees"] = len(historique.history["loss"])
        resultats.append(r)
        print(f"Moyenne sur les {len(indices_test)} familles de test : "
              f"RMSE moyennes {r['rmse_moyenne_toutes']:.2f}, "
              f"RMSE écarts-types {r['rmse_ecart_type_toutes']:.2f}")

    # Bilan
    tracer_comparaison_beta(resultats, originals[indice_test], updates[indice_test],
                            indice_test, DOSSIER_SORTIE)

    lignes = ["beta;rmse_moyenne_famille;rmse_ecart_type_famille;"
              "rmse_moyenne_toutes;rmse_ecart_type_toutes;epochs_effectuees;dims_actives"]
    print(f"\n{'beta':>8} | {'RMSE moy. famille':>17} | {'RMSE std famille':>16} | "
          f"{'RMSE moy. toutes':>16} | {'RMSE std toutes':>15} | époques | dims actives")
    for r in resultats:
        print(f"{nom_beta(r['beta']):>8} | {r['rmse_moyenne']:17.2f} | {r['rmse_ecart_type']:16.2f} | "
              f"{r['rmse_moyenne_toutes']:16.2f} | {r['rmse_ecart_type_toutes']:15.2f} | "
              f"{r['epochs_effectuees']:7d} | {r['dims_actives']}")
        lignes.append(f"{r['beta']:.0e};{r['rmse_moyenne']:.3f};{r['rmse_ecart_type']:.3f};"
                      f"{r['rmse_moyenne_toutes']:.3f};{r['rmse_ecart_type_toutes']:.3f};"
                      f"{r['epochs_effectuees']};{r['dims_actives']}")
    with open(os.path.join(DOSSIER_SORTIE, "resultats_beta.csv"), "w") as f:
        f.write("\n".join(lignes) + "\n")
    print(f"Tableau : {os.path.join(DOSSIER_SORTIE, 'resultats_beta.csv')}")


if __name__ == "__main__":
    main()