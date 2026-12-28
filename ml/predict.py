"""Chargement du meilleur modèle sauvegardé (.pkl) et prédiction."""
from pathlib import Path
import joblib
import pandas as pd

ML_DIR = Path(__file__).resolve().parent


def charger_meilleur_modele():
    """Charge ml/best_model.pkl."""
    return joblib.load(ML_DIR / "best_model.pkl")


def prevoir_lendemain(paquet: dict, dernier_jour_df: pd.DataFrame) -> float:
    """Prédit la température maximale du lendemain à partir du dernier jour disponible."""
    return float(paquet["modele"].predict(dernier_jour_df[paquet["colonnes"]])[0])
