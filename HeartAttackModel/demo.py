# -*- coding: utf-8 -*-
import tensorflow as tf
import numpy as np
import os

# 1. On charge le cerveau déjà entraîné
# Assure-toi que le nom du fichier correspond à ce que tu as sauvegardé
chemin_modele = 'modele/modele_heartattack_1.128n.keras'

if os.path.exists(chemin_modele):
    model = tf.keras.models.load_model(chemin_modele)
else:
    print(f"Erreur : Le fichier {chemin_modele} est introuvable !")
    exit()

# 2. Simulation d'un patient en direct (13 paramètres)
# Age, Sexe, CP, Trestbps, Chol, FBS, RestECG, Thalach, Exang, Oldpeak, Slope, CA, Thal
# Exemple : Patient de 63 ans, Homme, fortes douleurs thoraciques, cholestérol 233...
patient_test1 = np.array([[63, 1, 3, 145, 233, 1, 0, 150, 0, 2.3, 0, 0, 1]])
patient_test2 = np.array([[35, 0, 1, 110, 180, 0, 0, 180, 0, 0, 1, 0, 2]]) # risque faible 
patient_test3 = np.array([[67, 1, 4, 160, 290, 1, 2, 105, 1, 3.0, 3, 2, 3]]) # risque eleve
patient_test4 = np.array([[42, 1, 3, 140, 320, 0, 1, 150, 0, 1.2, 2, 0, 2]]) # modere/eleve
patient_test5 = np.array([[70, 1, 1, 130, 220, 0, 0, 120, 0, 1.5, 2, 2, 3]]) # risque eleve

# 3. Diagnostic instantané
# On récupère la valeur brute (entre 0 et 1)
prediction_brute = model.predict(patient_test5, verbose=0)[0][0]

# Logique de décision (Seuil à 0.5)
if prediction_brute > 0.5:
    resultat = "RISQUE ELEVE"
    confiance = prediction_brute * 100
else:
    resultat = "RISQUE FAIBLE"
    confiance = (1 - prediction_brute) * 100

print(f"\n--- DIAGNOSTIC MEDICAL IA (HEART ATTACK) ---")
print(f"Verdict detecte      : {resultat}")
print(f"Indice de confiance  : {confiance:.2f}%")

# Optionnel : Petit message de maintenance/qualité
if resultat == "RISQUE ELEVE" and confiance > 80:
    print("ALERTE : Une consultation cardiologique urgente est preconisee.")