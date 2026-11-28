"""Collecte la météo quotidienne de villes marocaines (Open-Meteo) dans SQLite."""
import sqlite3
from datetime import date, timedelta

import pandas as pd
import requests

URL = "https://archive-api.open-meteo.com/v1/archive"

VILLES = {
    "Casablanca": (33.5731, -7.5898),
    "Rabat": (34.0209, -6.8416),
    "Marrakech": (31.6295, -7.9811),
    "Fes": (34.0331, -5.0003),
    "Tanger": (35.7595, -5.8340),
    "Agadir": (30.4278, -9.5981),
    "El Jadida": (33.2316, -8.5007),
}


def telecharger(ville, latitude, longitude, debut, fin):
    """Retourne un tableau avec une ligne par jour pour une ville."""
    params = {
        "latitude": latitude,
        "longitude": longitude,
        "start_date": debut,
        "end_date": fin,
        "daily": "temperature_2m_max,temperature_2m_min,precipitation_sum",
        "timezone": "auto",
    }
    reponse = requests.get(URL, params=params, timeout=30)
    reponse.raise_for_status()  # arrête le script si l'API renvoie une erreur
    df = pd.DataFrame(reponse.json()["daily"])
    df = df.rename(columns={
        "time": "date",
        "temperature_2m_max": "temp_max",
        "temperature_2m_min": "temp_min",
        "precipitation_sum": "pluie_mm",
    })
    df.insert(0, "ville", ville)
    return df


def main():
    fin = date.today() - timedelta(days=7)  # l'archive a quelques jours de retard
    debut = date(fin.year - 5, 1, 1)

    tableaux = []
    for ville, (lat, lon) in VILLES.items():
        print(f"Téléchargement : {ville}")
        tableaux.append(telecharger(ville, lat, lon, debut.isoformat(), fin.isoformat()))
    meteo = pd.concat(tableaux, ignore_index=True)

    connexion = sqlite3.connect("meteo.db")
    meteo.to_sql("meteo", connexion, if_exists="replace", index=False)
    connexion.close()

    print(f"{len(meteo)} lignes enregistrées dans meteo.db")
    print(meteo.head())


if __name__ == "__main__":
    main()