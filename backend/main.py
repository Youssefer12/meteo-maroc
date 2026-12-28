
import json
from pathlib import Path
import sqlite3
import sys

import joblib
import numpy as np
import pandas as pd

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

BASE_DIR = Path(__file__).resolve().parent.parent
ARTIFACTS_DIR = BASE_DIR / "artifacts"
PLOTS_DIR = ARTIFACTS_DIR / "plots"
DB_PATH = BASE_DIR / "meteo.db"

sys.path.insert(0, str(BASE_DIR))

from ml.preprocessing import preparer_features  # noqa: E402


app = FastAPI(
    title="API Météo Maroc – Smart Weather Prediction",
    version="1.0.0",
)

# Configuration CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173",
        "https://meteo-maroc.vercel.app",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# Vérification des fichiers nécessaires
required_files = [
    DB_PATH,
    ARTIFACTS_DIR / "best_model.pkl",
    ARTIFACTS_DIR / "preprocessing.pkl",
    ARTIFACTS_DIR / "metrics.json",
    ARTIFACTS_DIR / "model_comparison.csv",
]

for file_path in required_files:
    if not file_path.exists():
        raise FileNotFoundError(
            f"Fichier nécessaire introuvable : {file_path}"
        )


# Chargement des données
try:
    with sqlite3.connect(DB_PATH) as connexion:
        df_brut = pd.read_sql(
            "SELECT * FROM meteo_propre",
            connexion,
        )

    if df_brut.empty:
        raise ValueError("La table meteo_propre est vide.")

    DF, _ = preparer_features(df_brut)

    BEST_MODEL = joblib.load(
        ARTIFACTS_DIR / "best_model.pkl"
    )

    PREPROCESSING = joblib.load(
        ARTIFACTS_DIR / "preprocessing.pkl"
    )

    FEATURES = PREPROCESSING["features"]

    with open(
        ARTIFACTS_DIR / "metrics.json",
        "r",
        encoding="utf-8",
    ) as f:
        METRICS = json.load(f)

    MODEL_COMPARISON = pd.read_csv(
        ARTIFACTS_DIR / "model_comparison.csv"
    ).to_dict(orient="records")

except Exception as e:
    raise RuntimeError(
        f"Erreur lors du chargement des données ou du modèle : {e}"
    ) from e


# Publication des graphiques
if PLOTS_DIR.exists():
    app.mount(
        "/artifacts/plots",
        StaticFiles(directory=str(PLOTS_DIR)),
        name="plots",
    )


@app.get("/")
def home():
    return {
        "message": "API Météo Maroc opérationnelle",
        "status": "OK",
        "docs": "/docs",
    }


@app.get("/api/health")
def health():
    return {
        "status": "healthy",
        "database": "loaded",
        "model": METRICS.get("best_model", "unknown"),
    }


@app.get("/api/villes")
def get_villes():
    villes = sorted(DF["ville"].dropna().unique().tolist())

    cities_info = []

    for ville in villes:
        donnees = DF[DF["ville"] == ville].sort_values("date")

        if donnees.empty:
            continue

        dernier = donnees.iloc[-1]

        cities_info.append({
            "ville": ville,
            "date": dernier["date"].strftime("%d/%m/%Y"),
            "temp_max": round(float(dernier["temp_max"]), 1),
            "temp_min": round(float(dernier["temp_min"]), 1),
            "pluie_mm": round(float(dernier["pluie_mm"]), 1),
        })

    return {
        "villes": villes,
        "cities": cities_info,
    }


def predict_temperature(ville: str, target_date_str: str) -> dict:
    """Prédiction récursive de la température maximale."""

    donnees_ville = (
        DF[DF["ville"] == ville]
        .sort_values("date")
    )

    if donnees_ville.empty:
        raise HTTPException(
            status_code=404,
            detail=f"Ville introuvable : {ville}",
        )

    try:
        target_date = pd.to_datetime(
            target_date_str,
            format="%Y-%m-%d",
            errors="raise",
        ).normalize()

    except Exception:
        raise HTTPException(
            status_code=400,
            detail="Format de date invalide (attendu : YYYY-MM-DD).",
        )

    last_date = donnees_ville["date"].max().normalize()

    if target_date <= last_date:
        raise HTTPException(
            status_code=400,
            detail=(
                "La date doit être postérieure au dernier jour disponible "
                f"({last_date.strftime('%d/%m/%Y')})."
            ),
        )

    horizon = (target_date - last_date).days

    if horizon > 30:
        raise HTTPException(
            status_code=400,
            detail=(
                "La prédiction est limitée à 30 jours "
                "après la dernière observation."
            ),
        )

    hist_temps = donnees_ville["temp_max"].tail(14).tolist()

    if len(hist_temps) < 14:
        raise HTTPException(
            status_code=400,
            detail="Historique insuffisant pour effectuer la prédiction.",
        )

    villes_list = PREPROCESSING.get(
        "villes",
        sorted(DF["ville"].unique().tolist()),
    )

    forecast_series = [
        {
            "date": row["date"].strftime("%Y-%m-%d"),
            "actual": round(float(row["temp_max"]), 1),
            "predicted": None,
        }
        for _, row in donnees_ville.tail(30).iterrows()
    ]

    predicted_val = None

    for step in range(1, horizon + 1):

        d = last_date + pd.Timedelta(days=step)

        jour_annee = d.dayofyear
        angle = 2 * np.pi * jour_annee / 365.25

        row_dict = {
            "temp_hier": hist_temps[-1],
            "temp_avant_hier": hist_temps[-2],
            "temp_j3": hist_temps[-3],
            "temp_j7": hist_temps[-7],

            "temp_moy_7j": float(
                np.mean(hist_temps[-7:])
            ),

            "temp_moy_14j": float(
                np.mean(hist_temps[-14:])
            ),

            "temp_ewm_3j": float(
                pd.Series(hist_temps[-14:])
                .ewm(span=3, adjust=False)
                .mean()
                .iloc[-1]
            ),

            "temp_std_7j": float(
                np.std(hist_temps[-7:], ddof=1)
            ),

            "tendance_1j": (
                hist_temps[-1] - hist_temps[-2]
            ),

            "tendance_3j": (
                hist_temps[-1] - hist_temps[-3]
            ),

            "annee": d.year,
            "mois": d.month,
            "jour": d.day,
            "jour_annee": jour_annee,

            "saison_sin": float(np.sin(angle)),
            "saison_cos": float(np.cos(angle)),
        }

        for v in villes_list:
            row_dict[f"ville_{v}"] = (
                1 if v == ville else 0
            )

        X_step = pd.DataFrame(
            [row_dict]
        ).reindex(columns=FEATURES, fill_value=0)

        predicted_val = float(
            BEST_MODEL.predict(X_step)[0]
        )

        hist_temps.append(predicted_val)

        forecast_series.append({
            "date": d.strftime("%Y-%m-%d"),
            "actual": None,
            "predicted": round(predicted_val, 1),
        })

    return {
        "ville": ville,
        "date": target_date.strftime("%d/%m/%Y"),
        "predicted_temp": round(predicted_val, 1),
        "model_name": METRICS["best_model"],
        "mae": METRICS["mae"],
        "rmse": METRICS["rmse"],
        "last_historical_date": last_date.strftime("%d/%m/%Y"),
        "forecast_series": forecast_series,
    }


@app.get("/api/predict")
def api_predict(
    ville: str = Query(..., description="Nom de la ville"),
    date: str = Query(..., description="Date future (YYYY-MM-DD)"),
):
    return predict_temperature(ville, date)


@app.get("/api/dashboard")
def get_dashboard(
    ville: str = Query(..., description="Nom de la ville"),
):
    donnees_ville = DF[DF["ville"] == ville]

    if donnees_ville.empty:
        raise HTTPException(
            status_code=404,
            detail=f"Ville introuvable : {ville}",
        )

    dernier = donnees_ville.sort_values("date").tail(1)

    next_day = (
        dernier["date"].iloc[0] + pd.Timedelta(days=1)
    ).strftime("%Y-%m-%d")

    pred_info = predict_temperature(ville, next_day)

    prevision = pred_info["predicted_temp"]
    date_prevue = pred_info["date"]

    filtre_trie = donnees_ville.sort_values("date")

    temperatures = [
        {
            "date": row["date"].strftime("%Y-%m-%d"),
            "temp_max": round(float(row["temp_max"]), 1),
            "temp_min": round(float(row["temp_min"]), 1),
        }
        for _, row in filtre_trie.iterrows()
    ]

    pluie_mensuelle = (
        donnees_ville
        .set_index("date")["pluie_mm"]
        .resample("MS")
        .sum()
    )

    pluie_par_mois = [
        {
            "mois": idx.strftime("%Y-%m"),
            "pluie_mm": round(float(val), 1),
        }
        for idx, val in pluie_mensuelle.items()
    ]

    return {
        "ville": ville,

        "prevision": {
            "date": date_prevue,
            "temp_max": round(prevision, 1),
        },

        "temp_max_moyenne": round(
            float(donnees_ville["temp_max"].mean()), 1
        ),

        "temp_min_moyenne": round(
            float(donnees_ville["temp_min"].mean()), 1
        ),

        "pluie_totale": round(
            float(donnees_ville["pluie_mm"].sum())
        ),

        "modele": {
            "nom": METRICS["best_model"],
            "erreur": round(float(METRICS["mae"]), 2),
        },

        "temperatures": temperatures,
        "pluie_par_mois": pluie_par_mois,
    }


@app.get("/api/compare")
def get_compare_cities(
    villes: list[str] = Query(
        ...,
        description="Villes à comparer",
    ),
):
    filtre = DF[DF["ville"].isin(villes)]

    if filtre.empty:
        return {
            "resume": [],
            "evolution": [],
        }

    resume = []

    for v in villes:
        sub = filtre[filtre["ville"] == v]

        if sub.empty:
            continue

        resume.append({
            "ville": v,

            "temp_moyenne": round(
                float(
                    ((sub["temp_max"] + sub["temp_min"]) / 2).mean()
                ), 1
            ),

            "temp_max": round(
                float(sub["temp_max"].max()), 1
            ),

            "temp_min": round(
                float(sub["temp_min"].min()), 1
            ),

            "pluie_totale": round(
                float(sub["pluie_mm"].sum()), 1
            ),
        })

    mensuel = (
        filtre.assign(
            mois=filtre["date"].dt.to_period("M").astype(str)
        )
        .groupby(["mois", "ville"])["temp_max"]
        .mean()
        .unstack(fill_value=None)
        .sort_index()
    )

    evolution = []

    for mois, row in mensuel.iterrows():

        point = {"mois": mois}

        for v in villes:
            if v in row.index and pd.notna(row[v]):
                point[v] = round(float(row[v]), 1)

        evolution.append(point)

    return {
        "resume": resume,
        "evolution": evolution,
    }


@app.get("/api/notebook-results")
def get_notebook_results():

    plots = (
        sorted([
            p.name
            for p in PLOTS_DIR.glob("*.png")
        ])
        if PLOTS_DIR.exists()
        else []
    )

    return {
        "metrics": METRICS,
        "comparison": MODEL_COMPARISON,
        "plots": plots,
    }
