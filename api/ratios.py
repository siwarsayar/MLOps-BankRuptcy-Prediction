"""Ratios financiers, calcules par UNE seule fonction.

L'entrainement et l'API importent ce fichier : un ratio ne peut donc pas etre
calcule differemment a l'apprentissage et en production (training-serving skew).
"""
import numpy as np
import pandas as pd

RATIOS = [
    "fonds_roulement_actif", "benefices_accumules_actif", "ebit_actif",
    "valeur_marche_dettes", "rotation_actif", "liquidite_reduite",
    "endettement", "rentabilite_actif", "dette_lt_actif", "taille",
]


def calculer_ratios(df: pd.DataFrame) -> pd.DataFrame:
    """Transforme les montants du bilan en 10 ratios comparables entre entreprises."""
    actif, dettes = df["actif_total"], df["passif_total"]
    r = pd.DataFrame(index=df.index)
    # Les cinq ratios du Z-score d'Altman (1968)
    r["fonds_roulement_actif"] = (df["actif_courant"] - df["passif_courant"]) / actif
    r["benefices_accumules_actif"] = df["benefices_non_repartis"] / actif
    r["ebit_actif"] = df["ebit"] / actif
    r["valeur_marche_dettes"] = df["valeur_marche"] / dettes
    r["rotation_actif"] = df["chiffre_affaires"] / actif
    # Liquidite, endettement, rentabilite, taille
    r["liquidite_reduite"] = (df["actif_courant"] - df["stocks"]) / df["passif_courant"]
    r["endettement"] = dettes / actif
    r["rentabilite_actif"] = df["resultat_net"] / actif
    r["dette_lt_actif"] = df["dette_long_terme"] / actif
    r["taille"] = np.log1p(actif)
    return r[RATIOS]


def z_altman(ratios: pd.DataFrame) -> pd.Series:
    """Z-score d'Altman (1968) : la reference metier, sans apprentissage."""
    return (1.2 * ratios["fonds_roulement_actif"]
            + 1.4 * ratios["benefices_accumules_actif"]
            + 3.3 * ratios["ebit_actif"]
            + 0.6 * ratios["valeur_marche_dettes"]
            + 1.0 * ratios["rotation_actif"])
