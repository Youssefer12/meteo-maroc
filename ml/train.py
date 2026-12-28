"""Auto Model Selection avec TimeSeriesSplit et sauvegarde du meilleur modèle (.pkl)."""
import json
from pathlib import Path
import sqlite3
import time

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import (
    ExtraTreesRegressor,
    GradientBoostingRegressor,
    HistGradientBoostingRegressor,
    RandomForestRegressor,
)
from sklearn.linear_model import Lasso, LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import RandomizedSearchCV, TimeSeriesSplit
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR
from sklearn.tree import DecisionTreeRegressor

from ml.preprocessing import analyser_donnees, calculer_correlation, preparer_features

BASE_DIR = Path(__file__).resolve().parent.parent
ML_DIR = Path(__file__).resolve().parent


def obtenir_modeles() -> dict:
    """Retourne les modèles compatibles disponibles."""
    modeles = {
        "Linear Regression": LinearRegression(),
        "Ridge Regression": Pipeline([("scaler", StandardScaler()), ("model", Ridge(alpha=1.0))]),
        "Lasso Regression": Pipeline([("scaler", StandardScaler()), ("model", Lasso(alpha=0.05))]),
        "Decision Tree": DecisionTreeRegressor(max_depth=10, min_samples_leaf=10, random_state=42),
        "Random Forest": RandomForestRegressor(
            n_estimators=150, max_depth=15, min_samples_leaf=5, random_state=42, n_jobs=-1
        ),
        "Extra Trees": ExtraTreesRegressor(
            n_estimators=150, max_depth=15, min_samples_leaf=5, random_state=42, n_jobs=-1
        ),
        "Gradient Boosting": GradientBoostingRegressor(
            n_estimators=150, max_depth=4, learning_rate=0.08, random_state=42
        ),
        "HistGradientBoosting": HistGradientBoostingRegressor(
            max_iter=200, max_depth=6, learning_rate=0.08, random_state=42
        ),
        "SVR": Pipeline([("scaler", StandardScaler()), ("model", SVR(C=10.0, epsilon=0.5))]),
        "KNN Regressor": Pipeline(
            [("scaler", StandardScaler()), ("model", KNeighborsRegressor(n_neighbors=15))]
        ),
    }

    # Modèles optionnels s'ils sont installés
    try:
        from xgboost import XGBRegressor
        modeles["XGBoost"] = XGBRegressor(
            n_estimators=200, max_depth=5, learning_rate=0.08, random_state=42, n_jobs=-1
        )
    except ImportError:
        pass

    try:
        from lightgbm import LGBMRegressor
        modeles["LightGBM"] = LGBMRegressor(
            n_estimators=200, max_depth=6, learning_rate=0.08, random_state=42, verbose=-1
        )
    except ImportError:
        pass

    try:
        from catboost import CatBoostRegressor
        modeles["CatBoost"] = CatBoostRegressor(
            iterations=200, depth=6, learning_rate=0.08, random_seed=42, verbose=0
        )
    except ImportError:
        pass

    return modeles


def entrainer_et_selectionner():
    connexion = sqlite3.connect(BASE_DIR / "meteo.db")
    df_brut = pd.read_sql("SELECT * FROM meteo_propre", connexion)
    connexion.close()

    analyse = analyser_donnees(df_brut)
    df, features = preparer_features(df_brut)
    correlation = calculer_correlation(df)

    data = df.dropna(subset=features + ["temp_demain"]).sort_values("date").reset_index(drop=True)

    # Séparation chronologique stricte : 80% entraînement, 20% test (jamais mélangé)
    split_idx = int(len(data) * 0.8)
    train = data.iloc[:split_idx]
    test = data.iloc[split_idx:]

    X_train, y_train = train[features], train["temp_demain"]
    X_test, y_test = test[features], test["temp_demain"]

    modeles = obtenir_modeles()
    resultats = []
    meilleurs_objets = {}

    for nom, modele in modeles.items():
        debut = time.perf_counter()
        modele.fit(X_train, y_train)
        duree = time.perf_counter() - debut

        preds = modele.predict(X_test)
        mae = float(mean_absolute_error(y_test, preds))
        rmse = float(np.sqrt(mean_squared_error(y_test, preds)))
        r2 = float(r2_score(y_test, preds))

        resultats.append(
            {
                "nom": nom,
                "mae": round(mae, 3),
                "rmse": round(rmse, 3),
                "r2": round(r2, 4),
                "temps_s": round(duree, 2),
            }
        )
        meilleurs_objets[nom] = modele
        print(f"{nom:22s} | MAE: {mae:.3f} | RMSE: {rmse:.3f} | R2: {r2:.4f} | {duree:.2f}s")

    # Classement par MAE croissant
    resultats.sort(key=lambda x: x["mae"])
    for idx, res in enumerate(resultats, start=1):
        res["rang"] = idx

    meilleur_nom = resultats[0]["nom"]
    meilleur_modele = meilleurs_objets[meilleur_nom]
    mae_avant_optim = resultats[0]["mae"]

    # Optimisation légère des hyperparamètres avec TimeSeriesSplit si HistGradientBoosting ou Random Forest
    if meilleur_nom == "HistGradientBoosting":
        tscv = TimeSeriesSplit(n_splits=3)
        search = RandomizedSearchCV(
            HistGradientBoostingRegressor(random_state=42),
            param_distributions={
                "max_iter": [150, 250, 350],
                "max_depth": [4, 6, 8],
                "learning_rate": [0.03, 0.05, 0.08],
                "min_samples_leaf": [10, 20, 30],
            },
            n_iter=6,
            cv=tscv,
            scoring="neg_mean_absolute_error",
            random_state=42,
            n_jobs=-1,
        )
        search.fit(X_train, y_train)
        candidat = search.best_estimator_
        preds_opt = candidat.predict(X_test)
        mae_opt = float(mean_absolute_error(y_test, preds_opt))
        if mae_opt < mae_avant_optim:
            meilleur_modele = candidat
            resultats[0]["mae"] = round(mae_opt, 3)
            resultats[0]["rmse"] = round(float(np.sqrt(mean_squared_error(y_test, preds_opt))), 3)
            resultats[0]["r2"] = round(float(r2_score(y_test, preds_opt)), 4)
            print(f"Optimisation TimeSeriesSplit : MAE amélioré de {mae_avant_optim:.3f} -> {mae_opt:.3f}")

    # Prédictions vs réel sur un échantillon chronologique du jeu de test (120 derniers jours)
    preds_finales = meilleur_modele.predict(X_test)
    echantillon = test.tail(120).copy()
    echantillon["prediction"] = preds_finales[-120:]
    courbe_predictions = [
        {
            "date": row["date"].strftime("%Y-%m-%d"),
            "ville": row["ville"],
            "reel": round(float(row["temp_demain"]), 2),
            "prediction": round(float(row["prediction"]), 2),
            "erreur": round(float(row["prediction"] - row["temp_demain"]), 2),
        }
        for _, row in echantillon.iterrows()
    ]

    # Sauvegarde du meilleur modèle (.pkl)
    paquet = {
        "modele": meilleur_modele,
        "colonnes": features,
        "nom": meilleur_nom,
        "erreur": resultats[0]["mae"],
        "rmse": resultats[0]["rmse"],
        "r2": resultats[0]["r2"],
    }
    joblib.dump(paquet, ML_DIR / "best_model.pkl")

    # Sauvegarde des résultats d'évaluation
    eval_data = {
        "meilleur_modele": meilleur_nom,
        "analyse_donnees": analyse,
        "comparaison_modeles": resultats,
        "correlation": correlation,
        "predictions_vs_reel": courbe_predictions,
    }
    with open(ML_DIR / "evaluation_results.json", "w", encoding="utf-8") as f:
        json.dump(eval_data, f, ensure_ascii=False, indent=2)

    print(f"\nMeilleur modèle sauvegardé : {meilleur_nom} (MAE = {resultats[0]['mae']} °C)")


if __name__ == "__main__":
    entrainer_et_selectionner()
