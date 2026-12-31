"""Entrainement dans la CI : reentraine le modele retenu et bloque s'il est mauvais.

Pas de MLflow ici : la base mlflow.db est locale et n'est jamais dans Git.
Usage : python -m ci.entrainer_ci
"""
import os

from api.ratios import calculer_ratios
from training.commun import (
    MODELE_RETENU, PART_ALERTE, PART_VIGILANCE, candidats, charger_donnees,
    decouper, evaluer, exporter, probabilites, seuil_pour,
)

ROC_AUC_MINIMUM = 0.85   # en dessous, le pipeline s'arrete


def main() -> None:
    lots = decouper(charger_donnees())
    modele, _ = candidats()[MODELE_RETENU]
    modele.fit(calculer_ratios(lots["train"]), lots["train"]["defaut"])

    score = probabilites(modele, lots["validation"])
    seuil = seuil_pour(score, PART_ALERTE)
    validation = evaluer(lots["validation"]["defaut"], score, seuil)
    print("Validation :", {k: round(v, 3) for k, v in validation.items()})
    if validation["roc_auc"] < ROC_AUC_MINIMUM:
        raise SystemExit(f"Modele refuse : ROC-AUC < {ROC_AUC_MINIMUM}")

    test = evaluer(lots["test"]["defaut"], probabilites(modele, lots["test"]), seuil)
    exporter(modele, {
        "modele": MODELE_RETENU,
        "version": "ci-" + os.environ.get("VERSION_CI", "local")[:7],
        "seuil_alerte": seuil, "seuil_vigilance": seuil_pour(score, PART_VIGILANCE),
        "test": test})
    print("Modele exporte vers api/model")


if __name__ == "__main__":
    main()
