"""Briques partagees par l'entrainement, la CI et les tests."""
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import QuantileTransformer

from api.ratios import RATIOS, calculer_ratios

RACINE = Path(__file__).resolve().parent.parent
DONNEES = RACINE / "data" / "entreprises.csv"
DOSSIER_MODELE = RACINE / "api" / "model"
SUIVI_MLFLOW = "sqlite:///" + (RACINE / "mlflow.db").as_posix()
EXPERIENCE = "faillite-entreprises"
NOM_REGISTRE = "faillite-entreprises"

GRAINE = 42
MODELE_RETENU = "foret_aleatoire"   # meilleur essai MLflow, reentraine par la CI
PART_ALERTE = 0.10    # capacite d'analyse : 10 % des dossiers passent en revue
PART_VIGILANCE = 0.30


def charger_donnees() -> pd.DataFrame:
    return pd.read_csv(DONNEES)


def decouper(df: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Decoupage dans le temps : on apprend sur le passe, on teste sur le futur."""
    return {
        "train": df[df["annee"] <= 2011],
        "validation": df[df["annee"].between(2012, 2014)],
        "test": df[df["annee"] >= 2015],
    }


def candidats() -> dict[str, tuple[object, dict]]:
    """Essais compares : nom -> (modele, parametres suivis dans MLflow)."""
    essais = {
        "regression_logistique": (
            LogisticRegression, {"max_iter": 1000}),
        "regression_logistique_balanced": (
            LogisticRegression, {"max_iter": 1000, "class_weight": "balanced"}),
        "foret_aleatoire": (
            RandomForestClassifier,
            {"n_estimators": 300, "min_samples_leaf": 20, "random_state": GRAINE}),
        "gradient_boosting": (
            HistGradientBoostingClassifier,
            {"learning_rate": 0.05, "max_iter": 150, "max_leaf_nodes": 15,
             "min_samples_leaf": 50, "l2_regularization": 1.0, "early_stopping": False,
             "random_state": GRAINE}),
    }
    resultat = {}
    for nom, (classe, params) in essais.items():
        modele = classe(**params)
        if classe is LogisticRegression:
            # Ratios tres asymetriques : on les ramene a une loi normale
            modele = make_pipeline(
                QuantileTransformer(output_distribution="normal", random_state=GRAINE), modele)
        if classe is RandomForestClassifier:
            modele.set_params(n_jobs=-1)
        resultat[nom] = (modele, {"algorithme": classe.__name__, **params})
    return resultat


def evaluer(y, score, seuil: float) -> dict[str, float]:
    """Metriques adaptees a une classe rare (0,8 % de defauts)."""
    y, alerte = np.asarray(y), np.asarray(score) >= seuil
    trouves = int((alerte & (y == 1)).sum())
    return {
        "pr_auc": float(average_precision_score(y, score)),
        "roc_auc": float(roc_auc_score(y, score)),
        "rappel": trouves / int(y.sum()),
        "precision": trouves / max(int(alerte.sum()), 1),
        "part_alertes": float(alerte.mean()),
    }


def seuil_pour(score, part: float) -> float:
    """Seuil qui place `part` des dossiers en alerte."""
    return float(np.quantile(score, 1 - part))


def probabilites(modele, df: pd.DataFrame) -> np.ndarray:
    return modele.predict_proba(calculer_ratios(df))[:, 1]


def exporter(modele, infos: dict) -> None:
    """Ecrit ce que l'API charge : le modele et sa fiche d'identite."""
    DOSSIER_MODELE.mkdir(parents=True, exist_ok=True)
    if hasattr(modele, "n_jobs"):
        modele.n_jobs = 1   # une prediction a la fois : le parallelisme la ralentirait
    joblib.dump(modele, DOSSIER_MODELE / "model.joblib")
    (DOSSIER_MODELE / "metadata.json").write_text(
        json.dumps({**infos, "ratios": RATIOS}, indent=2, ensure_ascii=False), encoding="utf-8")
