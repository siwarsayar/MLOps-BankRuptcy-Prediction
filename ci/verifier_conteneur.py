"""Verifie que l'API repond DEPUIS le conteneur. Bibliotheque standard seulement.

Usage : docker exec -i <conteneur> python - < ci/verifier_conteneur.py
"""
import json
import time
import urllib.error
import urllib.request

BASE = "http://localhost:8000"
# Entreprise C_281, exercice 2016 : elle a reellement fait faillite ensuite
BILAN = {
    "actif_total": 329.328, "actif_courant": 257.186, "stocks": 146.603,
    "passif_total": 364.455, "passif_courant": 53.283, "dette_long_terme": 298.764,
    "benefices_non_repartis": -279.23, "ebit": -30.63, "resultat_net": -107.982,
    "chiffre_affaires": 533.15, "valeur_marche": 8.2066,
}


def appeler(chemin, corps=None):
    donnees = json.dumps(corps).encode() if corps is not None else None
    requete = urllib.request.Request(
        BASE + chemin, data=donnees, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(requete, timeout=5) as reponse:
        return json.load(reponse)


for _ in range(30):   # l'API met quelques secondes a demarrer
    try:
        print("/health  ->", appeler("/health"))
        break
    except (urllib.error.URLError, OSError):
        time.sleep(1)
else:
    raise SystemExit("L'API n'a pas demarre en 30 s")

prediction = appeler("/predict", BILAN)
print("/predict ->", prediction)
if prediction["alerte"] is not True:
    raise SystemExit("Cette entreprise en difficulte aurait du declencher une alerte")
print("Conteneur OK")
