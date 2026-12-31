"""Deplace l'alias "champion" vers une autre version (retour arriere).

Usage : python -m registry.deplacer_alias 1
"""
import sys

import mlflow

from training.commun import NOM_REGISTRE, SUIVI_MLFLOW

if __name__ == "__main__":
    if len(sys.argv) != 2 or not sys.argv[1].isdigit():
        raise SystemExit(__doc__)
    mlflow.set_tracking_uri(SUIVI_MLFLOW)
    mlflow.MlflowClient().set_registered_model_alias(NOM_REGISTRE, "champion", sys.argv[1])
    print(f"champion -> {NOM_REGISTRE} v{sys.argv[1]} (penser a relancer registry.exporter_modele)")
