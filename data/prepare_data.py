"""Telecharge, corrige et prepare les donnees -> data/entreprises.csv

Source : Lombardo et al. (2022), 8 000+ entreprises cotees NYSE / NASDAQ, 1999-2018.
         https://github.com/sowide/bankruptcy_dataset (licence CC BY 4.0)

Deux problemes de qualite sont traites ici :
1. Le fichier publie a perdu une partie de ses virgules : 511.267 y est ecrit 511267.
   Une valeur sans point doit etre divisee par 1000. On le prouve avec deux
   identites comptables, verifiees avant et apres correction.
2. Une entreprise en faillite est etiquetee "failed" sur TOUTES ses annees.
   On veut predire la faillite de l'exercice suivant : seule sa derniere
   annee connue recoit defaut = 1.
"""
import urllib.request
from pathlib import Path

import pandas as pd

DOSSIER = Path(__file__).resolve().parent
BRUT = DOSSIER / "raw" / "american_bankruptcy_dataset.csv"
SORTIE = DOSSIER / "entreprises.csv"
URL = ("https://raw.githubusercontent.com/sowide/bankruptcy_dataset/"
       "HEAD/american_bankruptcy_dataset.csv")

# Signification de X1..X18 (meme ordre que les fichiers nommes des auteurs)
COLONNES = [
    "actif_courant", "actif_total", "cout_des_ventes", "dette_long_terme",
    "amortissements", "ebit", "ebitda", "marge_brute", "stocks",
    "passif_courant", "resultat_net", "benefices_non_repartis", "creances",
    "revenu_total", "valeur_marche", "passif_total", "chiffre_affaires",
    "charges_exploitation",
]
# Colonnes utiles au modele, en millions de dollars
UTILES = [
    "actif_total", "actif_courant", "stocks", "passif_total", "passif_courant",
    "dette_long_terme", "benefices_non_repartis", "ebit", "resultat_net",
    "chiffre_affaires", "valeur_marche",
]


def taux_identites(df: pd.DataFrame) -> float:
    """Part des lignes ou CA = cout + marge ET EBITDA = EBIT + amortissements."""
    def egal(a, b):
        return (a - b).abs() <= 0.002 + 1e-4 * a.abs()
    ok = egal(df["chiffre_affaires"], df["cout_des_ventes"] + df["marge_brute"])
    ok &= egal(df["ebitda"], df["ebit"] + df["amortissements"])
    return float(ok.mean())


def corriger_decimales(texte: pd.DataFrame) -> pd.DataFrame:
    """Divise par 1000 les valeurs dont la virgule a disparu."""
    a_un_point = texte.apply(lambda s: s.str.contains(".", regex=False))
    valeurs = texte.astype(float)
    return valeurs.where(a_un_point, valeurs / 1000)


def main() -> None:
    if not BRUT.exists():
        BRUT.parent.mkdir(exist_ok=True)
        print("Telechargement :", URL)
        urllib.request.urlretrieve(URL, BRUT)

    # Lecture en texte : on doit voir si le point decimal est present
    brut = pd.read_csv(BRUT, dtype=str)
    texte = brut[[f"X{i}" for i in range(1, 19)]].set_axis(COLONNES, axis=1)
    avant = taux_identites(texte.astype(float))
    df = corriger_decimales(texte)
    apres = taux_identites(df)
    print(f"Identites comptables verifiees : {avant:.1%} avant, {apres:.2%} apres correction")
    if apres < 0.999:
        raise SystemExit("Correction invalide : le format de la source a change.")

    df.insert(0, "entreprise", brut["company_name"])
    df.insert(1, "annee", brut["fyear"].astype(float).astype(int))
    derniere = df["annee"] == df.groupby("entreprise")["annee"].transform("max")
    df["defaut"] = ((brut["status_label"] == "failed") & derniere).astype(int)

    # Memes regles de coherence que la validation de l'API
    coherent = (
        (df["actif_courant"] >= 0) & (df["actif_courant"] <= df["actif_total"])
        & (df["stocks"] <= df["actif_courant"])
        & (df["passif_courant"] <= df["passif_total"])
        & (df["dette_long_terme"] >= 0) & (df["chiffre_affaires"] >= 0)
    )
    print(f"Lignes incoherentes retirees : {(~coherent).sum()} "
          f"(dont {df.loc[~coherent, 'defaut'].sum()} defauts)")
    df = df.loc[coherent, ["entreprise", "annee", *UTILES, "defaut"]].round(4)
    df.to_csv(SORTIE, index=False)
    print(f"{SORTIE.name} : {len(df)} lignes, {df['entreprise'].nunique()} entreprises, "
          f"{df['defaut'].sum()} defauts ({df['defaut'].mean():.2%})")


if __name__ == "__main__":
    main()
