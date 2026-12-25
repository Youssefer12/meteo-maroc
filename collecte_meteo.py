"""Collecte la météo quotidienne de villes marocaines (Open-Meteo) dans SQLite."""

from datetime import date, timedelta
from pathlib import Path
import sqlite3
import time

import pandas as pd
import requests

URL = "https://archive-api.open-meteo.com/v1/archive"
URL_RECENT = "https://api.open-meteo.com/v1/forecast"

BASE_DIR = Path(__file__).resolve().parent
DB_PATH = BASE_DIR / "meteo.db"

VILLES = {
    "Casablanca": (33.5731, -7.5898),
    "Rabat": (34.0209, -6.8416),
    "Marrakech": (31.6295, -7.9811),
    "Fes": (34.0331, -5.0003),
    "Tanger": (35.7595, -5.8340),
    "Agadir": (30.4278, -9.5981),
    "El Jadida": (33.2316, -8.5007),
    "Sidi Bennour": (32.6524, -8.4277),
}


def telecharger(url, ville, latitude, longitude, periode, max_tentatives=4):
    """Retourne un tableau avec une ligne par jour pour une ville."""
    params = {
        "latitude": latitude,
        "longitude": longitude,
        **periode,
        "daily": "temperature_2m_max,temperature_2m_min,precipitation_sum",
        "timezone": "auto",
    }

    for tentative in range(1, max_tentatives + 1):
        try:
            reponse = requests.get(url, params=params, timeout=45)
            if reponse.status_code == 429:
                retry_after = int(reponse.headers.get("Retry-After", 10 * tentative))
                print(f"Rate limit (429) pour {ville}, attente {retry_after}s...")
                time.sleep(retry_after)
                continue
            reponse.raise_for_status()
            payload = reponse.json()
            break
        except requests.RequestException as exc:
            if tentative == max_tentatives:
                raise
            attente = 5 * tentative
            print(f"Erreur {ville} (tentative {tentative}/{max_tentatives}) : {exc} -> retry dans {attente}s")
            time.sleep(attente)

    df = pd.DataFrame(payload["daily"])
    df = df.rename(
        columns={
            "time": "date",
            "temperature_2m_max": "temp_max",
            "temperature_2m_min": "temp_min",
            "precipitation_sum": "pluie_mm",
        }
    )
    df.insert(0, "ville", ville)
    return df


def main():
    fin = date.today() - timedelta(days=7)  # l'archive a quelques jours de retard
    debut = date(fin.year - 5, 1, 1)

    archive = {"start_date": debut.isoformat(), "end_date": fin.isoformat()}
    recent = {"past_days": 14, "forecast_days": 1}  # 14 derniers jours + aujourd'hui

    tableaux = []
    for ville, (lat, lon) in VILLES.items():
        print(f"Téléchargement : {ville}")
        tableaux.append(telecharger(URL, ville, lat, lon, archive))
        time.sleep(1.5)
        tableaux.append(telecharger(URL_RECENT, ville, lat, lon, recent))
        time.sleep(2.0)

    meteo = pd.concat(tableaux, ignore_index=True)
    # Pour les dates présentes deux fois, on garde l'archive (la première)
    meteo = meteo.drop_duplicates(["ville", "date"], keep="first")

    connexion = sqlite3.connect(DB_PATH)
    meteo.to_sql("meteo", connexion, if_exists="replace", index=False)
    connexion.close()

    print(f"{len(meteo)} lignes enregistrées dans {DB_PATH}")
    print("Dernière date :", meteo["date"].max())


if __name__ == "__main__":
    main()