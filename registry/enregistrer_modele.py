"""Enregistre le meilleur run dans le registre MLflow avec l'alias "champion".

Usage : python -m registry.enregistrer_modele
"""
import mlflow

from training.commun import NOM_REGISTRE
from training.lire_runs import meilleur_run


def main() -> None:
    run = meilleur_run()
    nom = run["tags.mlflow.runName"]
    version = mlflow.register_model(f"runs:/{run['run_id']}/model", NOM_REGISTRE).version
    client = mlflow.MlflowClient()
    client.set_model_version_tag(NOM_REGISTRE, version, "essai", nom)
    client.set_registered_model_alias(NOM_REGISTRE, "champion", version)
    print(f"{NOM_REGISTRE} v{version} ({nom}) -> alias champion")


if __name__ == "__main__":
    main()
