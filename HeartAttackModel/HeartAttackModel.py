# -*- coding: utf-8 -*-
import os
import pandas as pd
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt

# --- 1. CONFIGURATION ET CHARGEMENT ---
chemin_donnees = os.path.join('data', 'data.csv')
chemin_modele = 'modele/modele_heartattack_1.0.keras'

if not os.path.exists(chemin_donnees):
    print(f"ERREUR : Fichier {chemin_donnees} introuvable.")
    exit()

# Lecture avec détection automatique du séparateur (virgule ou point-virgule)
data = pd.read_csv(chemin_donnees, sep=None, engine='python')

# ÉTAPE QUALITÉ : Nettoyage des en-têtes et des données
data.columns = data.columns.str.strip()  # Supprime les espaces cachés
data = data.replace('?', np.nan)        # Remplace les '?' par du vide
data = data.apply(pd.to_numeric)        # Convertit tout en nombres
data = data.fillna(data.mean())         # Remplit les vides par la moyenne

# Séparation Entrées (X) et Sortie (Y)
# On utilise 'num' car ton fichier utilisait ce nom pour le résultat
X = data.drop('num', axis=1).values 
Y = data['num'].values

# --- 2. ARCHITECTURE DU MODÈLE ---
model = tf.keras.Sequential([
    tf.keras.layers.Input(shape=(13,)),          # 13 paramètres d'entrée
    tf.keras.layers.Dense(128, activation='relu'), # 128 neurones
    tf.keras.layers.Dense(64, activation='relu'),  # Couche intermédiaire pour plus de finesse
    tf.keras.layers.Dense(1, activation='sigmoid') # Sortie entre 0 et 1
])

model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])

# --- 3. APPRENTISSAGE ---
print("\n--- Debut de l'apprentissage (1000 epoques) ---")
# On garde l'historique pour les graphiques
history = model.fit(X, Y, epochs=1000, verbose=1)

# Sauvegarde du "cerveau"
if not os.path.exists('modele'): os.makedirs('modele')
model.save(chemin_modele)
print(f"\nModele sauvegarde sous : {chemin_modele}")

# --- 4. VISUALISATION (PREUVE QUALITÉ) ---
plt.figure(figsize=(12, 4))
plt.subplot(1, 2, 1)
plt.plot(history.history['accuracy'], label='Precision')
plt.title('Performance du modele')
plt.legend()

plt.subplot(1, 2, 2)
plt.plot(history.history['loss'], label='Erreur', color='red')
plt.title('Reduction de l\'erreur')
plt.legend()
plt.show()

# --- 5. DÉMONSTRATION / TEST FINAL ---
print("\n--- TEST SUR UN PATIENT DE DEMONSTRATION ---")
# Exemple : Homme, 63 ans, douleur type 3, tension 145, cholestérol 233...
test_patient = np.array([[63, 1, 3, 145, 233, 1, 0, 150, 0, 2.3, 0, 0, 1]])

prediction = model.predict(test_patient, verbose=0)[0][0]

if prediction > 0.5:
    resultat = "RISQUE ELEVE"
    confiance = prediction * 100
else:
    resultat = "RISQUE FAIBLE"
    confiance = (1 - prediction) * 100

print(f"Verdict detecte      : {resultat}")
print(f"Indice de confiance  : {confiance:.2f}%")

input("\nAppuyez sur Entree pour fermer le programme...")