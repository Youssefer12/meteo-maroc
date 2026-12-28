"""Prétraitement, analyse et feature engineering pour Météo Maroc."""
import numpy as np
import pandas as pd


def analyser_donnees(df: pd.DataFrame) -> dict:
    """Analyse les valeurs manquantes et les valeurs aberrantes (IQR)."""
    manquantes = df.isnull().sum().to_dict()
    aberrantes = {}
    for col in ["temp_max", "temp_min", "pluie_mm"]:
        q1 = df[col].quantile(0.25)
        q3 = df[col].quantile(0.75)
        iqr = q3 - q1
        nb = int(((df[col] < q1 - 3 * iqr) | (df[col] > q3 + 3 * iqr)).sum())
        aberrantes[col] = nb
    return {"manquantes": manquantes, "aberrantes_extremes": aberrantes}


def preparer_features(df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """Crée les variables temporelles, lags et moyennes mobiles sans Data Leakage."""
    df = df.sort_values(["ville", "date"]).copy()
    df["date"] = pd.to_datetime(df["date"])

    # Traitement prudent des éventuelles valeurs manquantes
    df[["temp_max", "temp_min", "pluie_mm"]] = (
        df.groupby("ville")[["temp_max", "temp_min", "pluie_mm"]]
        .ffill()
        .bfill()
    )

    groupe = df.groupby("ville")

    # Lags de température maximale
    df["temp_hier"] = groupe["temp_max"].shift(1)
    df["temp_avant_hier"] = groupe["temp_max"].shift(2)
    df["temp_j3"] = groupe["temp_max"].shift(3)
    df["temp_j7"] = groupe["temp_max"].shift(7)

    # Moyennes mobiles (passé uniquement)
    df["temp_moy_7j"] = groupe["temp_max"].transform(
        lambda s: s.rolling(window=7, min_periods=1).mean()
    )
    df["temp_moy_14j"] = groupe["temp_max"].transform(
        lambda s: s.rolling(window=14, min_periods=1).mean()
    )

    # Amplitude thermique du jour
    df["amplitude"] = df["temp_max"] - df["temp_min"]

    # Variables temporelles
    df["mois"] = df["date"].dt.month
    df["jour_annee"] = df["date"].dt.dayofyear
    angle = 2 * np.pi * df["jour_annee"] / 365.25
    df["saison_sin"] = np.sin(angle)
    df["saison_cos"] = np.cos(angle)

    # Cible : température maximale du lendemain
    df["temp_demain"] = groupe["temp_max"].shift(-1)

    # Encodage One-Hot des villes
    villes_cols = []
    for ville in sorted(df["ville"].unique()):
        col_name = f"ville_{ville}"
        df[col_name] = (df["ville"] == ville).astype(int)
        villes_cols.append(col_name)

    features = [
        "temp_max",
        "temp_min",
        "pluie_mm",
        "amplitude",
        "temp_hier",
        "temp_avant_hier",
        "temp_j3",
        "temp_j7",
        "temp_moy_7j",
        "temp_moy_14j",
        "mois",
        "saison_sin",
        "saison_cos",
    ] + villes_cols

    return df, features


def calculer_correlation(df: pd.DataFrame) -> dict:
    """Calcule la matrice de corrélation sur les variables numériques principales."""
    cols = [
        "temp_max",
        "temp_min",
        "pluie_mm",
        "amplitude",
        "temp_hier",
        "temp_moy_7j",
        "mois",
        "temp_demain",
    ]
    cols_dispo = [c for c in cols if c in df.columns]
    corr = df[cols_dispo].corr().round(3)
    return {
        "colonnes": cols_dispo,
        "matrice": corr.values.tolist(),
    }
