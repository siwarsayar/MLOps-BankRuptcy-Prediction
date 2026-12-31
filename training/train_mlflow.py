"""Entraine tous les essais et les enregistre dans MLflow.

Usage (depuis la racine) : python -m training.train_mlflow
"""
import warnings

import mlflow
import mlflow.sklearn

from api.ratios import calculer_ratios, z_altman
from training.commun import (
    EXPERIENCE, PART_ALERTE, PART_VIGILANCE, SUIVI_MLFLOW, candidats,
    charger_donnees, decouper, evaluer, probabilites, seuil_pour,
)

# MLflow enregistre au format skops, qui refuse les types qu'il ne connait pas.
# Ceux-ci viennent de scikit-learn et de nos propres modeles : on les autorise.
TYPES_SURS = [
    "sklearn.tree._tree.Tree",
    "sklearn._loss.link.Interval", "sklearn._loss.link.LogitLink",
    "sklearn._loss.loss.HalfBinomialLoss",
    "sklearn.ensemble._hist_gradient_boosting.binning._BinMapper",
    "sklearn.ensemble._hist_gradient_boosting.predictor.TreePredictor",
]

warnings.filterwarnings("ignore", message="Hint: Inferred schema")


def main() -> None:
    mlflow.set_tracking_uri(SUIVI_MLFLOW)
    mlflow.set_experiment(EXPERIENCE)
    lots = decouper(charger_donnees())
    train, valid = lots["train"], lots["validation"]
    communs = {"periode_train": "1999-2011", "periode_validation": "2012-2014",
               "part_alerte": PART_ALERTE}

    # Reference metier : Z-score d'Altman (plus il est bas, plus le risque est eleve)
    with mlflow.start_run(run_name="reference_altman"):
        score = -z_altman(calculer_ratios(valid))
        m = evaluer(valid["defaut"], score, seuil_pour(score, PART_ALERTE))
        mlflow.log_params({"algorithme": "Z-score Altman", **communs})
        mlflow.log_metrics({f"val_{k}": v for k, v in m.items()})
        mlflow.set_tag("role", "reference")
        print(f"{'reference_altman':32s} PR-AUC={m['pr_auc']:.3f} ROC-AUC={m['roc_auc']:.3f} "
              f"rappel={m['rappel']:.1%}")

    for nom, (modele, params) in candidats().items():
        with mlflow.start_run(run_name=nom):
            modele.fit(calculer_ratios(train), train["defaut"])
            score = probabilites(modele, valid)
            seuil = seuil_pour(score, PART_ALERTE)
            m = evaluer(valid["defaut"], score, seuil)
            mlflow.log_params({**params, **communs})
            mlflow.log_metrics({f"val_{k}": v for k, v in m.items()})
            mlflow.log_metrics({"seuil_alerte": seuil,
                                "seuil_vigilance": seuil_pour(score, PART_VIGILANCE)})
            mlflow.set_tag("role", "candidat")
            mlflow.sklearn.log_model(
                modele, name="model", input_example=calculer_ratios(valid.head(3)),
                skops_trusted_types=TYPES_SURS)
            print(f"{nom:32s} PR-AUC={m['pr_auc']:.3f} ROC-AUC={m['roc_auc']:.3f} "
                  f"rappel={m['rappel']:.1%}")


if __name__ == "__main__":
    main()
