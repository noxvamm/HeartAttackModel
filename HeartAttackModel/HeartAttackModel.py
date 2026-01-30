# -*- coding: utf-8 -*-
import os
import tensorflow as tf
import pandas as pd
import numpy as np

chemin_fichier = os.path.join('data', 'data.csv')

if os.path.exists(chemin_fichier):
    data = pd.read_csv(chemin_fichier, sep=None, engine='python')
    data.columns = data.columns.str.strip()
    data = data.replace('?', np.nan)
    data = data.apply(pd.to_numeric)
    data = data.fillna(data.mean())
    
    X = data.drop('num', axis=1).values 
    Y = data['num'].values
else:
    print("Erreur : Fichier introuvable !")
    exit()

# Création du modèle pour 13 entrées
model = tf.keras.Sequential([
    tf.keras.layers.Input(shape=(13,)),
    tf.keras.layers.Dense(128, activation='relu'),
    tf.keras.layers.Dense(1, activation='sigmoid') # Classification binaire
])

model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])

print("Debut de l'apprentissage sur les donnees cardiaques...")
history = model.fit(X, Y, epochs=1000, verbose=1)

# Test sur un patient (exemple avec 13 valeurs)
test_patient = np.array([[63, 1, 3, 145, 233, 1, 0, 150, 0, 2.3, 0, 0, 1]])
prediction = model.predict(test_patient, verbose=0)

print(f"Probabilite de risque : {prediction[0][0]*100:.2f}%")

# 5. Prédiction et calcul de la confiance
test_patient = np.array([[63, 1, 3, 145, 233, 1, 0, 150, 0, 2.3, 0, 0, 1]])
prediction_brute = model.predict(test_patient, verbose=0)[0][0]

# On détermine le résultat et on calcule la confiance
if prediction_brute > 0.5:
    resultat = "RISQUE ELEVE"
    confiance = prediction_brute * 100
else:
    resultat = "RISQUE FAIBLE"
    confiance = (1 - prediction_brute) * 100

print(f"Verdict : {resultat}")
print(f"Indice de confiance : {confiance:.2f}%")

model.save('modele/modele_heartattack_1.128n.keras')
print("Modele sauvegarde avec succes !")