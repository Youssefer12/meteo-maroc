# Météo Maroc – Smart Weather Prediction

Application web moderne de prédiction météorologique pour les villes du Maroc, combinant :
- **Météo temps réel, prévisions horaires (24h) et 7 jours** via l'API **Open-Meteo** (heure GMT).
- **Analyse historique** à partir de la base SQLite (`meteo.db`).
- **Prédiction de température future par Machine Learning** via un modèle entraîné et sélectionné automatiquement dans **Jupyter Notebook** (`meteo_maroc_ml.ipynb`).

---

## Fonctionnalités

- **Découverte des villes marocaines** : barre de recherche avec autocomplétion et cartes illustrées par des photographies réelles (`Casablanca`, `Rabat`, `Marrakech`, `Fès`, `Tanger`, `Agadir`, `El Jadida`, `Sidi Bennour`).
- **Interface dynamique Jour / Nuit** : arrière-plan adaptatif selon les heures réelles de lever et coucher du soleil.
- **Prévisions Open-Meteo** : météo actuelle, prévisions horaires sur 24h avec courbe interactive, et prévisions sur 7 jours.
- **Prédiction ML réelle (`predict_temperature`)** : prévision récursive de température future jusqu'à 30 jours, sans Data Leakage.
- **Performances ML & Résultats du Notebook** : tableau comparatif des modèles et affichage direct des 11 graphiques PNG exportés.
- **Comparaison multi-villes** : comparaison des températures moyennes, min/max, précipitations et évolution mensuelle.

---

## Architecture & Technologies

- **Frontend** : React 18, Vite, Recharts, CSS3 (Dark Glassmorphism, Golden Ratio `1.618`, Responsive `320px`–`1920px`).
- **Backend** : Python, FastAPI, Uvicorn (inférence uniquement, aucun entraînement côté serveur).
- **Machine Learning** : Jupyter Notebook (`meteo_maroc_ml.ipynb`), `scikit-learn`, `pandas`, `numpy`, `matplotlib`, `joblib`.
- **Base de données** : SQLite (`meteo.db`, table `meteo_propre`).

---

## Structure des dossiers

```text
meteo-maroc/
├── meteo.db                        # Base de données SQLite
├── meteo_maroc_ml.ipynb            # Notebook ML (entraînement, sélection & export)
├── collecte_meteo.py               # Script de collecte des données
├── analyse.py                      # Script d'analyse exploratoire
├── requirements.txt                # Dépendances globales (Notebook)
├── .gitignore
├── README.md
│
├── artifacts/                      # Artefacts exportés par le Notebook
│   ├── best_model.pkl              # Meilleur modèle sélectionné (Lasso Regression)
│   ├── preprocessing.pkl           # Liste des features et villes
│   ├── model_comparison.csv        # Tableau comparatif des modèles
│   ├── metrics.json                # Métriques du meilleur modèle
│   └── plots/                      # 11 graphiques PNG générés par le Notebook
│
├── ml/
│   └── preprocessing.py            # Fonctions de feature engineering
│
├── backend/
│   ├── main.py                     # API FastAPI (/api/villes, /api/dashboard, /api/predict, /api/compare, /api/notebook-results)
│   └── requirements.txt
│
└── frontend/
    ├── index.html
    ├── package.json
    ├── vite.config.js
    ├── public/
    │   └── cities.json             # Configuration centralisée des villes
    └── src/
        ├── main.jsx
        ├── App.jsx
        └── App.css
```

---

## Installation et lancement (Windows PowerShell)

### 1. Backend (FastAPI)

```powershell
cd backend
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
uvicorn main:app --reload --port 8000
```

### 2. Frontend (React + Vite)

Dans un second terminal PowerShell :

```powershell
cd frontend
npm install
npm run dev
```

Ouvrez ensuite `http://localhost:5173` dans votre navigateur.

---

## Modèle Machine Learning & Résultats

L'entraînement et la comparaison de 10 algorithmes de régression ont été réalisés de manière chronologique (split 80% / 20%, sans Data Leakage) dans `meteo_maroc_ml.ipynb` :

- **Meilleur modèle sélectionné** : `Lasso Regression`
- **MAE** : `1.605 °C`
- **RMSE** : `2.207 °C`
- **R² Score** : `0.892`
- **MAPE** : `6.89%`

Tous les graphiques d'évaluation sont exportés dans `artifacts/plots/` et affichés dans l'onglet **Performances ML** de l'application.
