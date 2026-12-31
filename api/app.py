"""API de prediction du risque de faillite.

Usage local : uvicorn api.app:app --reload   puis http://localhost:8000/docs
"""
import json
from pathlib import Path
from typing import Literal

import joblib
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel, ConfigDict, Field, model_validator

from api.ratios import calculer_ratios, z_altman

DOSSIER = Path(__file__).resolve().parent / "model"

# Charges une seule fois, au demarrage
MODELE = joblib.load(DOSSIER / "model.joblib")
INFOS = json.loads((DOSSIER / "metadata.json").read_text(encoding="utf-8"))

app = FastAPI(title="Risque de faillite d'entreprise", version="1.0.0")


class Bilan(BaseModel):
    """Derniers comptes annuels, en millions de dollars."""
    model_config = ConfigDict(
        extra="forbid", allow_inf_nan=False,
        json_schema_extra={"example": {
            "actif_total": 329.328, "actif_courant": 257.186, "stocks": 146.603,
            "passif_total": 364.455, "passif_courant": 53.283, "dette_long_terme": 298.764,
            "benefices_non_repartis": -279.23, "ebit": -30.63, "resultat_net": -107.982,
            "chiffre_affaires": 533.15, "valeur_marche": 8.2066}})

    actif_total: float = Field(gt=0)
    actif_courant: float = Field(ge=0)
    stocks: float = Field(ge=0)
    passif_total: float = Field(gt=0)
    passif_courant: float = Field(gt=0)
    dette_long_terme: float = Field(ge=0)
    benefices_non_repartis: float
    ebit: float
    resultat_net: float
    chiffre_affaires: float = Field(ge=0)
    valeur_marche: float = Field(gt=0)

    @model_validator(mode="after")
    def verifier_coherence(self):
        """Une partie ne peut pas depasser le tout."""
        if self.actif_courant > self.actif_total:
            raise ValueError("actif_courant ne peut pas depasser actif_total")
        if self.stocks > self.actif_courant:
            raise ValueError("stocks ne peut pas depasser actif_courant")
        if self.passif_courant > self.passif_total:
            raise ValueError("passif_courant ne peut pas depasser passif_total")
        return self


class Prediction(BaseModel):
    probabilite_faillite: float
    niveau_risque: Literal["faible", "modere", "eleve"]
    alerte: bool
    seuil_alerte: float
    z_altman: float
    modele: str
    version: str


@app.get("/health")
def health():
    return {"status": "ok", "modele": INFOS["modele"], "version": INFOS["version"]}


@app.post("/predict", response_model=Prediction)
def predict(bilan: Bilan):
    ratios = calculer_ratios(pd.DataFrame([bilan.model_dump()]))
    proba = float(MODELE.predict_proba(ratios)[0, 1])
    alerte = proba >= INFOS["seuil_alerte"]
    niveau = ("eleve" if alerte
              else "modere" if proba >= INFOS["seuil_vigilance"] else "faible")
    return Prediction(
        probabilite_faillite=round(proba, 4), niveau_risque=niveau, alerte=alerte,
        seuil_alerte=round(INFOS["seuil_alerte"], 4),
        z_altman=round(float(z_altman(ratios).iloc[0]), 2),
        modele=INFOS["modele"], version=INFOS["version"])
