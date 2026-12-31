"""Tests des donnees, des ratios et du modele, lances par la CI."""
import json

import pandas as pd
import pytest

from api.ratios import RATIOS, calculer_ratios, z_altman
from ci.entrainer_ci import ROC_AUC_MINIMUM
from data.prepare_data import corriger_decimales
from training.commun import DOSSIER_MODELE, charger_donnees, decouper


@pytest.fixture(scope="module")
def df():
    return charger_donnees()


def test_donnees_completes(df):
    assert df.isna().sum().sum() == 0
    assert not df.duplicated(["entreprise", "annee"]).any()
    assert set(df["defaut"]) == {0, 1}


def test_un_seul_defaut_par_entreprise_et_en_derniere_annee(df):
    assert df.groupby("entreprise")["defaut"].sum().max() == 1
    derniere = df.groupby("entreprise")["annee"].transform("max")
    assert (df.loc[df["defaut"] == 1, "annee"] == derniere[df["defaut"] == 1]).all()


def test_decoupage_respecte_le_temps(df):
    lots = decouper(df)
    assert sum(len(lot) for lot in lots.values()) == len(df)
    assert lots["train"]["annee"].max() < lots["validation"]["annee"].min()
    assert lots["validation"]["annee"].max() < lots["test"]["annee"].min()


def test_correction_des_decimales():
    texte = pd.DataFrame({"X1": ["511267", "45.79", "-5522", "0"]})
    assert corriger_decimales(texte)["X1"].tolist() == [511.267, 45.79, -5.522, 0.0]


def test_ratios_calcules_a_la_main():
    bilan = pd.DataFrame([{
        "actif_total": 100, "actif_courant": 50, "stocks": 10, "passif_total": 40,
        "passif_courant": 20, "dette_long_terme": 15, "benefices_non_repartis": 30,
        "ebit": 10, "resultat_net": 5, "chiffre_affaires": 120, "valeur_marche": 80}])
    r = calculer_ratios(bilan)
    assert list(r.columns) == RATIOS
    assert r.loc[0, "fonds_roulement_actif"] == pytest.approx(0.30)
    assert r.loc[0, "liquidite_reduite"] == pytest.approx(2.0)
    assert r.loc[0, "endettement"] == pytest.approx(0.40)
    # 1.2*0.3 + 1.4*0.3 + 3.3*0.1 + 0.6*2 + 1.0*1.2
    assert z_altman(r)[0] == pytest.approx(3.51)


def test_modele_exporte_assez_bon():
    infos = json.loads((DOSSIER_MODELE / "metadata.json").read_text(encoding="utf-8"))
    assert infos["ratios"] == RATIOS
    assert infos["test"]["roc_auc"] >= ROC_AUC_MINIMUM
    assert 0 < infos["seuil_vigilance"] < infos["seuil_alerte"] < 1
