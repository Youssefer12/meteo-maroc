"""Dashboard météo : lancer avec  streamlit run app.py"""
import sqlite3

import joblib
import pandas as pd
import streamlit as st

from modele import preparer

st.set_page_config(page_title="Météo Maroc", layout="wide")


@st.cache_data
def charger_donnees():
    connexion = sqlite3.connect("meteo.db")
    df = pd.read_sql("SELECT * FROM meteo_propre", connexion)
    connexion.close()
    return preparer(df)


df = charger_donnees()
paquet = joblib.load("modele.joblib")

st.title("Météo au Maroc")

ville = st.sidebar.selectbox("Ville", sorted(df["ville"].unique()))
annees = sorted(df["date"].dt.year.unique().tolist())
choix = st.sidebar.multiselect("Années", annees, default=annees)

donnees_ville = df[df["ville"] == ville]
filtre = donnees_ville[donnees_ville["date"].dt.year.isin(choix)]

if filtre.empty:
    st.warning("Choisissez au moins une année.")
    st.stop()

# Prévision à partir du dernier jour disponible
dernier = donnees_ville.sort_values("date").tail(1)
prevision = paquet["modele"].predict(dernier[paquet["colonnes"]])[0]
date_prevue = dernier["date"].iloc[0] + pd.Timedelta(days=1)

col1, col2, col3 = st.columns(3)
col1.metric(f"Prévision pour le {date_prevue:%d/%m/%Y}", f"{prevision:.1f} °C")
col2.metric("Température max moyenne", f"{filtre['temp_max'].mean():.1f} °C" )
col3.metric("Erreur moyenne du modèle", f"{paquet['erreur']:.2f} °C")
st.caption(f"Modèle : {paquet['nom']}. Source des données : Open-Meteo.com")

st.subheader(f"Températures à {ville} (°C)")
st.line_chart(filtre.set_index("date")[["temp_max", "temp_min"]], color=["red", "blue"])

st.subheader("Pluie par mois (mm)")
pluie = filtre.set_index("date")["pluie_mm"].resample("MS").sum()
pluie = pluie[pluie.index.year.isin(choix)]
st.bar_chart(pluie)

st.subheader("Comparaison des villes : température max moyenne (°C)")
comparaison = df[df["date"].dt.year.isin(choix)].groupby("ville")["temp_max"].mean()
st.bar_chart(comparaison)