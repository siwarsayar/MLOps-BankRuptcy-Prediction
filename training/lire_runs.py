"""Compare les runs MLflow et designe le meilleur candidat.

Usage : python -m training.lire_runs
"""
import mlflow

from training.commun import EXPERIENCE, SUIVI_MLFLOW


def meilleur_run():
    """Meilleur candidat selon la PR-AUC de VALIDATION (jamais celle du test)."""
    mlflow.set_tracking_uri(SUIVI_MLFLOW)
    runs = mlflow.search_runs(
        experiment_names=[EXPERIENCE],
        filter_string="tags.role = 'candidat' and attributes.status = 'FINISHED'",
        order_by=["metrics.val_pr_auc DESC"])
    if runs.empty:
        raise SystemExit("Aucun run : lancer d'abord python -m training.train_mlflow")
    return runs.iloc[0]


if __name__ == "__main__":
    mlflow.set_tracking_uri(SUIVI_MLFLOW)
    runs = mlflow.search_runs(experiment_names=[EXPERIENCE],
                              order_by=["metrics.val_pr_auc DESC"])
    colonnes = ["tags.mlflow.runName", "metrics.val_pr_auc", "metrics.val_roc_auc",
                "metrics.val_rappel", "metrics.val_precision"]
    print(runs[colonnes].round(3).to_string(index=False))
    print("\nMeilleur candidat :", meilleur_run()["tags.mlflow.runName"])
