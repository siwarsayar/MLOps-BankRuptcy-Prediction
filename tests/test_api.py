"""Tests de l'API : reponses, et refus des entrees invalides."""
import pytest
from fastapi.testclient import TestClient

from api.app import Bilan, app

client = TestClient(app)

# Deux bilans reels du jeu de test : C_281 en 2016 (faillite) et C_6063 en 2017
EN_DIFFICULTE = Bilan.model_config["json_schema_extra"]["example"]
SAINE = {
    "actif_total": 1410.2, "actif_courant": 561.5, "stocks": 209.8,
    "passif_total": 615.9, "passif_courant": 261.6, "dette_long_terme": 205.8,
    "benefices_non_repartis": 566.5, "ebit": 132.4, "resultat_net": 61.8,
    "chiffre_affaires": 1306.8, "valeur_marche": 1719.1806,
}


def test_health():
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"


def test_entreprise_en_difficulte():
    r = client.post("/predict", json=EN_DIFFICULTE)
    assert r.status_code == 200
    assert r.json()["alerte"] is True
    assert r.json()["niveau_risque"] == "eleve"


def test_entreprise_saine():
    corps = client.post("/predict", json=SAINE).json()
    assert corps["alerte"] is False
    assert corps["niveau_risque"] == "faible"
    assert 0 <= corps["probabilite_faillite"] <= 1


@pytest.mark.parametrize("modification", [
    {"actif_total": 0},                  # division par zero
    {"actif_total": -5},                 # montant impossible
    {"ebit": "beaucoup"},                # mauvais type
    {"actif_courant": 99999},            # une partie depasse le tout
    {"passif_courant": 99999},
    {"stocks": 99999},
    {"champ_inconnu": 1},                # faute de frappe dans un nom de champ
])
def test_entrees_invalides_refusees(modification):
    assert client.post("/predict", json={**SAINE, **modification}).status_code == 422


@pytest.mark.parametrize("champ", list(EN_DIFFICULTE))
def test_champ_manquant_refuse(champ):
    incomplet = {k: v for k, v in SAINE.items() if k != champ}
    assert client.post("/predict", json=incomplet).status_code == 422
