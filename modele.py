"""Prévision de la température maximale du lendemain."""
import sqlite3

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error


def preparer(df):
    """Crée les colonnes que le modèle utilise pour apprendre."""
    df = df.sort_values(["ville", "date"]).copy()
    df["date"] = pd.to_datetime(df["date"])
    groupe = df.groupby("ville")

    # Températures des jours précédents
    df["temp_hier"] = groupe["temp_max"].shift(1)
    df["temp_avant_hier"] = groupe["temp_max"].shift(2)

    # Saison (le 31 décembre est proche du 1er janvier)
    angle = 2 * np.pi * df["date"].dt.dayofyear / 365.25
    df["saison_sin"] = np.sin(angle)
    df["saison_cos"] = np.cos(angle)

    # Ce qu'on veut prévoir : la température de demain
    df["temp_demain"] = groupe["temp_max"].shift(-1)

    # Une colonne 0/1 par ville
    for ville in sorted(df["ville"].unique()):
        df[f"ville_{ville}"] = (df["ville"] == ville).astype(int)
    return df


def main():
    connexion = sqlite3.connect("meteo.db")
    df = pd.read_sql("SELECT * FROM meteo_propre", connexion)
    connexion.close()

    df = preparer(df)
    colonnes = ["temp_max", "temp_min", "pluie_mm", "temp_hier",
                "temp_avant_hier", "saison_sin", "saison_cos"]
    colonnes += [c for c in df.columns if c.startswith("ville_")]
    data = df.dropna(subset=colonnes + ["temp_demain"])

    # Entraînement sur le passé, test sur les 365 derniers jours
    limite = data["date"].max() - pd.Timedelta(days=365)
    train = data[data["date"] < limite]  # exclut le jour limite (sa cible est dans le test)
    test = data[data["date"] > limite]

    erreur_simple = mean_absolute_error(test["temp_demain"], test["temp_max"])
    print(f"Prévision simple (demain = aujourd'hui) : {erreur_simple:.2f} °C")

    modeles = {
        "Linear Regression": LinearRegression(),
        "Random Forest": RandomForestRegressor(
            n_estimators=200, min_samples_leaf=5, random_state=42, n_jobs=-1),
    }
    resultats = {}
    for nom, modele in modeles.items():
        modele.fit(train[colonnes], train["temp_demain"])
        erreur = mean_absolute_error(test["temp_demain"], modele.predict(test[colonnes]))
        resultats[nom] = erreur
        print(f"{nom} : {erreur:.2f} °C")

    meilleur = min(resultats, key=resultats.get)
    joblib.dump({"modele": modeles[meilleur], "colonnes": colonnes, "nom": meilleur,
                 "erreur": resultats[meilleur]}, "modele.joblib")
    print(f"\nMeilleur modèle : {meilleur} (enregistré dans modele.joblib)")


if __name__ == "__main__":
    main()