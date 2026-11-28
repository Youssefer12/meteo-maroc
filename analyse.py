"""Nettoyage, analyse et graphiques des données météo."""
import os
import sqlite3

import matplotlib.pyplot as plt
import pandas as pd

# 1. Lecture
connexion = sqlite3.connect("meteo.db")
df = pd.read_sql("SELECT * FROM meteo", connexion)

# 2. Nettoyage
df["date"] = pd.to_datetime(df["date"])
df = df.dropna().drop_duplicates(["ville", "date"])
valides = (df["temp_max"] >= df["temp_min"]) & (df["pluie_mm"] >= 0)
print("Lignes incohérentes supprimées :", (~valides).sum())
df = df[valides].copy()
df.to_sql("meteo_propre", connexion, if_exists="replace", index=False)
connexion.close()

# 3. Analyse (années complètes seulement, pour comparer équitablement)
df["annee"] = df["date"].dt.year
df["mois"] = df["date"].dt.month
complet = df[df["annee"] < df["annee"].max()]

temp_ville = complet.groupby("ville")["temp_max"].mean().sort_values(ascending=False)
pluie_mois = (complet.groupby(["ville", "annee", "mois"])["pluie_mm"].sum()
              .groupby("mois").mean())
temp_annee = complet.groupby(["annee", "ville"])["temp_max"].mean().unstack()

print("\nTempérature max moyenne par ville :\n", temp_ville.round(1))
print("\nPluie moyenne par mois (mm) :\n", pluie_mois.round(1))
print("\nTempérature max moyenne par année :\n", temp_annee.round(1))

# 4. Graphiques
os.makedirs("graphiques", exist_ok=True)


def enregistrer(nom, titre, ylabel):
    plt.title(titre)
    plt.ylabel(ylabel)
    plt.tight_layout()
    plt.savefig(f"graphiques/{nom}.png", dpi=150)
    plt.close()


temp_ville.plot(kind="bar", figsize=(8, 5))
enregistrer("temperature_villes", "Température max moyenne par ville", "°C")

pluie_mois.plot(kind="bar", figsize=(8, 5))
enregistrer("pluie_mois", "Pluie mensuelle moyenne (7 villes)", "mm")

temp_annee.plot(marker="o", figsize=(9, 5))
plt.xticks(temp_annee.index)
enregistrer("temperature_annees", "Évolution de la température max", "°C")

print("\nGraphiques enregistrés dans le dossier graphiques/")