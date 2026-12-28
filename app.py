"""Dashboard météo : lancer avec  streamlit run app.py"""
import sqlite3

import joblib
import pandas as pd
import streamlit as st

from modele import preparer

st.set_page_config(page_title="Météo Maroc", page_icon="🌤️", layout="wide")


@st.cache_data
def charger_donnees():
    connexion = sqlite3.connect("meteo.db")
    df = pd.read_sql("SELECT * FROM meteo_propre", connexion)
    connexion.close()
    return preparer(df)


df = charger_donnees()
paquet = joblib.load("modele.joblib")

# ---------- Barre latérale ----------
with st.sidebar:
    st.header("Filtres")
    ville = st.selectbox("📍 Ville", sorted(df["ville"].unique()))
    annees = sorted(df["date"].dt.year.unique().tolist())
    choix = st.multiselect("📅 Années", annees, default=annees)
    st.divider()
    st.caption(f"Modèle : {paquet['nom']}")
    st.caption("Source des données : Open-Meteo.com")

donnees_ville = df[df["ville"] == ville]
filtre = donnees_ville[donnees_ville["date"].dt.year.isin(choix)]

st.title(f"🌤️ Météo à {ville}")

if filtre.empty:
    st.warning("Choisissez au moins une année.")
    st.stop()

# ---------- Indicateurs ----------
# Prévision à partir du dernier jour disponible
dernier = donnees_ville.sort_values("date").tail(1)
prevision = paquet["modele"].predict(dernier[paquet["colonnes"]])[0]
date_prevue = dernier["date"].iloc[0] + pd.Timedelta(days=1)

col1, col2, col3, col4 = st.columns(4)
col1.metric(f"Prévision du {date_prevue:%d/%m/%Y}", f"{prevision:.1f} °C", border=True)
col2.metric("Température max moyenne", f"{filtre['temp_max'].mean():.1f} °C", border=True)
col3.metric("Pluie totale", f"{filtre['pluie_mm'].sum():.0f} mm", border=True)
col4.metric("Erreur moyenne du modèle", f"{paquet['erreur']:.2f} °C", border=True)

# ---------- Graphiques ----------
onglet_temp, onglet_pluie, onglet_villes = st.tabs(
    ["🌡️ Températures", "🌧️ Pluie", "🏙️ Comparaison des villes"]
)

with onglet_temp:
    st.subheader("Températures quotidiennes (°C)")
    st.line_chart(
        filtre.set_index("date")[["temp_max", "temp_min"]],
        color=["#e4572e", "#2e86ab"],
        height=420,
    )

with onglet_pluie:
    st.subheader("Pluie par mois (mm)")
    pluie = filtre.set_index("date")["pluie_mm"].resample("MS").sum()
    pluie = pluie[pluie.index.year.isin(choix)]
    st.bar_chart(pluie, color="#2e86ab", height=420)

with onglet_villes:
    st.subheader("Température max moyenne (°C)")
    comparaison = df[df["date"].dt.year.isin(choix)].groupby("ville")["temp_max"].mean()
    st.bar_chart(comparaison, color="#e4572e", horizontal=True, height=420)