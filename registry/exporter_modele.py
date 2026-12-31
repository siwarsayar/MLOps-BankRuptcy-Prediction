"""Exporte le modele champion vers api/model et l'evalue sur le jeu de TEST.

Le test (2015-2018) n'est utilise qu'ici, une fois le modele choisi.
Usage : python -m registry.exporter_modele
"""
import mlflow
import mlflow.sklearn

from training.commun import (
    NOM_REGISTRE, SUIVI_MLFLOW, charger_donnees, decouper, evaluer, exporter, probabilites,
)


def main() -> None:
    mlflow.set_tracking_uri(SUIVI_MLFLOW)
    client = mlflow.MlflowClient()
    version = client.get_model_version_by_alias(NOM_REGISTRE, "champion")
    modele = mlflow.sklearn.load_model(f"models:/{NOM_REGISTRE}@champion")
    mesures = client.get_run(version.run_id).data.metrics

    test = decouper(charger_donnees())["test"]
    m = evaluer(test["defaut"], probabilites(modele, test), mesures["seuil_alerte"])
    client.log_metric(version.run_id, "test_pr_auc", m["pr_auc"])
    client.log_metric(version.run_id, "test_roc_auc", m["roc_auc"])
    client.log_metric(version.run_id, "test_rappel", m["rappel"])

    exporter(modele, {
        "modele": version.tags["essai"], "version": f"registre-v{version.version}",
        "seuil_alerte": mesures["seuil_alerte"],
        "seuil_vigilance": mesures["seuil_vigilance"], "test": m})
    print(f"Champion v{version.version} exporte. Test 2015-2018 :",
          {k: round(v, 3) for k, v in m.items()})


if __name__ == "__main__":
    main()
