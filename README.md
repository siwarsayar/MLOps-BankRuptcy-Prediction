# Prédire la faillite d'une entreprise à un an

Projet MLOps, École Polytechnique de Sousse, 2026-2027.
Réalisé par **Sayar Siwar** (projet individuel)

À partir des derniers comptes annuels d'une entreprise cotée, l'API renvoie sa
probabilité de faillite au cours de l'exercice suivant et une alerte si elle fait
partie des dossiers à examiner en priorité.

## La chaîne

```mermaid
flowchart LR
  A[Données<br>data/] --> B[Suivi MLflow<br>training/ registry/]
  B --> C[API + Docker<br>api/ docker/]
  C --> D[GitHub Actions<br>.github/workflows/]
  D --> E[Jenkins<br>Jenkinsfile]
```

Git et GitHub : une branche par partie, fusionnée dans `develop`.

## Résultats

Apprentissage sur 1999-2011, choix du modèle sur 2012-2014, test sur 2015-2018.

| Essai (validation) | PR-AUC | ROC-AUC | Rappel à 10 % d'alertes |
|---|---|---|---|
| **Forêt aléatoire (retenue)** | **0,194** | 0,899 | 72,4 % |
| Gradient boosting | 0,172 | 0,903 | 74,7 % |
| Régression logistique | 0,077 | 0,901 | 69,0 % |
| Régression logistique équilibrée | 0,061 | 0,903 | 66,7 % |
| Z-score d'Altman (référence) | 0,022 | 0,808 | 19,5 % |

Sur le **test**, le modèle retenu repère 94 faillites sur 119 (79 %) en mettant 11,4 %
des dossiers en alerte (ROC-AUC 0,924, PR-AUC 0,272). Le Z-score d'Altman en repère 21 %
avec 9,7 % d'alertes. Le choix des métriques est expliqué dans
[docs/REFLEXION.md](docs/REFLEXION.md).

## Lancer le projet

Python 3.12 ou plus récent, et Docker. Commandes à lancer depuis la racine.

```bash
python -m venv venv
source venv/bin/activate            # Windows : venv\Scripts\activate
pip install -r requirements-train.txt

# 1. Données (facultatif : data/entreprises.csv est déjà dans le dépôt)
python data/prepare_data.py

# 2. Entraînement suivi, comparaison, registre, export vers api/model
python -m training.train_mlflow
python -m training.lire_runs
python -m registry.enregistrer_modele
python -m registry.exporter_modele
mlflow ui --backend-store-uri sqlite:///mlflow.db    # http://localhost:5000

# 3. API et tests
uvicorn api.app:app --reload                         # http://localhost:8000/docs
python -m pytest -v

# 4. Docker
docker build -f docker/Dockerfile -t faillite-api .
docker run -d --name api -p 8000:8000 faillite-api
docker exec -i api python - < ci/verifier_conteneur.py    # Windows : dans cmd, pas PowerShell
```

Pour aller vite, `python -m ci.entrainer_ci` remplace toute l'étape 2 (sans MLflow) :
c'est ce que fait la CI. Le modèle exporté n'est pas versionné, il se reconstruit.

## Exemple

```bash
curl -X POST http://localhost:8000/predict -H "Content-Type: application/json" -d '{
  "actif_total": 329.328, "actif_courant": 257.186, "stocks": 146.603,
  "passif_total": 364.455, "passif_courant": 53.283, "dette_long_terme": 298.764,
  "benefices_non_repartis": -279.23, "ebit": -30.63, "resultat_net": -107.982,
  "chiffre_affaires": 533.15, "valeur_marche": 8.2066}'
```

Montants en millions de dollars. Une entrée incohérente (actif nul, champ manquant ou
inconnu, stocks supérieurs à l'actif courant) reçoit une erreur 422.

## Arborescence

| Dossier | Contenu |
|---|---|
| `data/` | `prepare_data.py` corrige la source et produit `entreprises.csv` |
| `notebooks/` | Exploration, comparaison des modèles, test final |
| `training/` | Entraînement suivi par MLflow, lecture des runs |
| `registry/` | Registre : enregistrer, déplacer l'alias champion, exporter |
| `api/` | API FastAPI, et `ratios.py` partagé avec l'entraînement |
| `tests/` | Tests de l'API, des données, des ratios et du modèle |
| `ci/` | Entraînement dans la CI, vérification du conteneur |
| `docker/` | Dockerfile de l'API, compose API + MLflow |
| `docs/` | Réflexion sur les essais |

## Jenkins

Créer un job *Pipeline*, « Pipeline script from SCM », avec l'URL du dépôt et la branche
`develop`. Lancer un premier build à la main : il active la surveillance du dépôt. Ensuite,
chaque push est détecté en deux minutes environ. L'agent doit disposer de `git`,
`python3` (3.12+, avec `venv`) et `docker`.

## Données

Lombardo, G. et al. (2022), *Machine Learning for Bankruptcy Prediction in the American
Stock Market: Dataset and Benchmarks*, Future Internet 14(8), 244.
[Dépôt des auteurs](https://github.com/sowide/bankruptcy_dataset), licence CC BY 4.0.
Modifications : virgules décimales rétablies, cible redéfinie, colonnes renommées, 75 lignes
incohérentes retirées.
