
import { useEffect, useMemo, useState } from "react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  Legend,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";

// URL du backend : Render en production ou localhost en développement
const API_BASE_URL = (
  import.meta.env.VITE_API_URL || "http://localhost:8000"
).replace(/\/+$/, "");

const API_URL = `${API_BASE_URL}/api`;

const CITY_PHOTOS = {
  Casablanca:
    "https://images.unsplash.com/photo-1577147443647-81856d5151af?auto=format&fit=crop&w=800&q=80",
  Rabat:
    "https://images.unsplash.com/photo-1569383746724-6f1b882b8f46?auto=format&fit=crop&w=800&q=80",
  Marrakech:
    "https://images.unsplash.com/photo-1597212618440-806262de4f6b?auto=format&fit=crop&w=800&q=80",
  Fes:
    "https://images.unsplash.com/photo-1548013146-72479768bada?auto=format&fit=crop&w=800&q=80",
  Tanger:
    "https://images.unsplash.com/photo-1553522991-71439aa72771?auto=format&fit=crop&w=800&q=80",
  Agadir:
    "https://images.unsplash.com/photo-1590073242678-70ee3fc28e8e?auto=format&fit=crop&w=800&q=80",
  "El Jadida":
    "https://images.unsplash.com/photo-1507525428034-b723cf961d3e?auto=format&fit=crop&w=800&q=80",
  "Sidi Bennour":
    "https://images.unsplash.com/photo-1500382017468-9049fed747ef?auto=format&fit=crop&w=800&q=80",
};

const COMPARE_COLORS = [
  "#38bdf8",
  "#fb923c",
  "#4ade80",
  "#f472b6",
  "#a78bfa",
  "#facc15",
];

function getWeatherDesc(pluie, tempMax) {
  if (pluie > 2) return "🌧️ Pluvieux";
  if (tempMax >= 30) return "☀️ Chaud & Ensoleillé";
  if (tempMax >= 22) return "🌤️ Ensoleillé";
  return "⛅ Temps doux";
}

function decodeWmoCode(code) {
  if (code === 0) return "☀️ Ciel dégagé";
  if (code >= 1 && code <= 3) return "⛅ Temps nuageux";
  if (code === 45 || code === 48) return "🌫️ Brouillard";
  if (code >= 51 && code <= 67) return "🌧️ Pluie";
  if (code >= 71 && code <= 77) return "❄️ Neige";
  if (code >= 80 && code <= 82) return "🌦️ Averses";
  if (code >= 95) return "⛈️ Orage";
  return "🌤️ Variable";
}

function getAtmosphereClass(sunriseIso, sunsetIso) {
  if (!sunriseIso || !sunsetIso) return "atmo-night";

  const now = Date.now();
  const sr = new Date(sunriseIso).getTime();
  const ss = new Date(sunsetIso).getTime();
  const min = 60 * 1000;

  if (now >= sr - 30 * min && now <= sr + 45 * min)
    return "atmo-sunrise";

  if (now > sr + 45 * min && now < (sr + ss) / 2)
    return "atmo-morning";

  if (now >= (sr + ss) / 2 && now < ss - 45 * min)
    return "atmo-afternoon";

  if (now >= ss - 45 * min && now <= ss + 30 * min)
    return "atmo-sunset";

  if (now > ss + 30 * min && now <= ss + 90 * min)
    return "atmo-evening";

  return "atmo-night";
}

function formatRemaining(targetIso) {
  const diffMs = new Date(targetIso).getTime() - Date.now();

  if (diffMs <= 0) return "0h 00m";

  const h = Math.floor(diffMs / 3600000);
  const m = Math.floor((diffMs % 3600000) / 60000);

  return `${h}h ${String(m).padStart(2, "0")}m`;
}

export default function App() {
  const [citiesConfig, setCitiesConfig] = useState({});
  const [liveWeather, setLiveWeather] = useState({});
  const [cityForecast, setCityForecast] = useState(null);
  const [liveLoading, setLiveLoading] = useState(true);
  const [liveError, setLiveError] = useState(null);
  const [citiesInfo, setCitiesInfo] = useState([]);
  const [ville, setVille] = useState("");
  const [recherche, setRecherche] = useState("");
  const [showSuggestions, setShowSuggestions] = useState(false);

  const [dashboard, setDashboard] = useState(null);
  const [modelsData, setModelsData] = useState(null);
  const [selectedCompareCities, setSelectedCompareCities] = useState([]);
  const [compareData, setCompareData] = useState({
    resume: [],
    evolution: [],
  });
  const [onglet, setOnglet] = useState("temperatures");
  const [periode, setPeriode] = useState("1a");

  const [chargementInit, setChargementInit] = useState(true);
  const [chargementData, setChargementData] = useState(false);
  const [erreur, setErreur] = useState(null);

  const [predictDate, setPredictDate] = useState("2026-12-28");
  const [predictionResult, setPredictionResult] = useState(null);
  const [predictError, setPredictError] = useState(null);
  const [predictLoading, setPredictLoading] = useState(false);

  const currentDateMorocco = useMemo(() => {
    return new Intl.DateTimeFormat("fr-FR", {
      timeZone: "GMT",
      dateStyle: "full",
    }).format(new Date());
  }, []);

  // 1. Charger les villes, la configuration et les résultats ML
  useEffect(() => {
    Promise.all([
      fetch(`${API_URL}/villes`).then((r) => {
        if (!r.ok) throw new Error("Impossible de charger les villes.");
        return r.json();
      }),
      fetch(`${API_URL}/notebook-results`).then((r) =>
        r.ok ? r.json() : null
      ),
      fetch("/cities.json").then((r) => (r.ok ? r.json() : [])),
    ])
      .then(([villesRes, modelsRes, cfgList]) => {
        const cfgMap = {};

        (cfgList || []).forEach((item) => {
          cfgMap[item.dataset_id] = item;
        });

        setCitiesConfig(cfgMap);

        // Récupérer la météo temps réel Open-Meteo
        const fetchLiveAll = () => {
          setLiveLoading(true);
          setLiveError(null);

          Promise.all(
            (cfgList || []).map((c) =>
              fetch(
                `https://api.open-meteo.com/v1/forecast?latitude=${c.lat}&longitude=${c.lon}&current=temperature_2m,relative_humidity_2m,wind_speed_10m,weather_code&daily=temperature_2m_max,temperature_2m_min&timezone=GMT&forecast_days=1`
              )
                .then((r) => {
                  if (!r.ok) throw new Error("Open-Meteo indisponible");
                  return r.json();
                })
                .then((w) => ({
                  id: c.dataset_id,
                  temp:
                    Math.round(w.current.temperature_2m * 10) / 10,
                  humidity: w.current.relative_humidity_2m,
                  wind: Math.round(w.current.wind_speed_10m),
                  condition: decodeWmoCode(w.current.weather_code),
                  tempMax:
                    Math.round(w.daily.temperature_2m_max[0] * 10) / 10,
                  tempMin:
                    Math.round(w.daily.temperature_2m_min[0] * 10) / 10,
                  date: new Date(w.current.time + "Z").toLocaleDateString(
                    "fr-FR",
                    { timeZone: "GMT" }
                  ),
                  time: new Date(w.current.time + "Z").toLocaleTimeString(
                    "fr-FR",
                    {
                      timeZone: "GMT",
                      hour: "2-digit",
                      minute: "2-digit",
                    }
                  ),
                }))
            )
          )
            .then((items) => {
              const map = {};

              items.forEach((it) => {
                map[it.id] = it;
              });

              setLiveWeather(map);
              localStorage.setItem(
                "live_weather_cache",
                JSON.stringify(map)
              );
            })
            .catch(() => {
              setLiveError("API Open-Meteo temporairement indisponible.");

              const cached = localStorage.getItem("live_weather_cache");
              if (cached) setLiveWeather(JSON.parse(cached));
            })
            .finally(() => setLiveLoading(false));
        };

        fetchLiveAll();

        const list = villesRes.cities || [];
        setCitiesInfo(list);

        if (list.length > 0) {
          setVille(list[0].ville);
          setSelectedCompareCities(
            list.slice(0, 3).map((c) => c.ville)
          );
        }

        setModelsData(modelsRes);
      })
      .catch((err) => setErreur(err.message))
      .finally(() => setChargementInit(false));
  }, []);

  // 2. Charger le dashboard de la ville sélectionnée
  useEffect(() => {
    if (!ville) return;

    setChargementData(true);
    setErreur(null);

    fetch(`${API_URL}/dashboard?ville=${encodeURIComponent(ville)}`)
      .then(async (res) => {
        if (!res.ok) {
          const body = await res.json().catch(() => ({}));
          throw new Error(
            body.detail || "Erreur lors du chargement du dashboard."
          );
        }

        return res.json();
      })
      .then((data) => setDashboard(data))
      .catch((err) => setErreur(err.message))
      .finally(() => setChargementData(false));
  }, [ville]);

  // 3. Charger la comparaison multi-villes
  useEffect(() => {
    if (selectedCompareCities.length === 0) {
      setCompareData({ resume: [], evolution: [] });
      return;
    }

    const params = selectedCompareCities
      .map((v) => `villes=${encodeURIComponent(v)}`)
      .join("&");

    fetch(`${API_URL}/compare?${params}`)
      .then((r) =>
        r.ok ? r.json() : { resume: [], evolution: [] }
      )
      .then((data) => setCompareData(data))
      .catch(() => {});
  }, [selectedCompareCities]);

  const suggestions = useMemo(() => {
    const q = recherche.trim().toLowerCase();

    if (!q) return citiesInfo;

    return citiesInfo.filter((c) =>
      c.ville.toLowerCase().includes(q)
    );
  }, [recherche, citiesInfo]);

  const selectCity = (cityName) => {
    setVille(cityName);
    setRecherche("");
    setShowSuggestions(false);
  };

  const handlePredict = () => {
    if (!ville || !predictDate) return;

    setPredictLoading(true);
    setPredictError(null);

    fetch(
      `${API_URL}/predict?ville=${encodeURIComponent(ville)}&date=${predictDate}`
    )
      .then(async (res) => {
        if (!res.ok) {
          const body = await res.json().catch(() => ({}));

          throw new Error(
            body.detail || "Erreur lors de la prédiction."
          );
        }

        return res.json();
      })
      .then((data) => setPredictionResult(data))
      .catch((err) => {
        setPredictionResult(null);
        setPredictError(err.message);
      })
      .finally(() => setPredictLoading(false));
  };

  // 4. Prévisions horaires et journalières Open-Meteo
  useEffect(() => {
    if (ville) handlePredict();

    const cfg = citiesConfig[ville];

    if (cfg) {
      fetch(
        `https://api.open-meteo.com/v1/forecast?latitude=${cfg.lat}&longitude=${cfg.lon}&hourly=temperature_2m,precipitation_probability,weather_code,wind_speed_10m&daily=temperature_2m_max,temperature_2m_min,precipitation_probability_max,weather_code,sunrise,sunset&timezone=GMT&forecast_days=7`
      )
        .then((r) => (r.ok ? r.json() : null))
        .then((data) => {
          if (!data) return;

          const nowHour = new Date().toISOString().slice(0, 13);

          let startIdx = data.hourly.time.findIndex(
            (t) => t.slice(0, 13) >= nowHour
          );

          if (startIdx < 0) startIdx = 0;

          const hourly24 = data.hourly.time
            .slice(startIdx, startIdx + 24)
            .map((t, idx) => ({
              hour: t.slice(11, 16),
              isCurrent: idx === 0,
              temp:
                Math.round(
                  data.hourly.temperature_2m[startIdx + idx] * 10
                ) / 10,
              precip:
                data.hourly.precipitation_probability[startIdx + idx] ?? 0,
              wind: Math.round(
                data.hourly.wind_speed_10m[startIdx + idx]
              ),
              icon: decodeWmoCode(
                data.hourly.weather_code[startIdx + idx]
              ).split(" ")[0],
            }));

          const daily7 = data.daily.time.map((d, i) => ({
            day: new Date(d).toLocaleDateString("fr-FR", {
              weekday: "short",
              day: "numeric",
              month: "short",
            }),
            max:
              Math.round(data.daily.temperature_2m_max[i] * 10) / 10,
            min:
              Math.round(data.daily.temperature_2m_min[i] * 10) / 10,
            precip:
              data.daily.precipitation_probability_max[i] ?? 0,
            icon: decodeWmoCode(
              data.daily.weather_code[i]
            ).split(" ")[0],
          }));

          setCityForecast({
            sunrise: data.daily.sunrise[0],
            sunset: data.daily.sunset[0],
            nextSunrise:
              data.daily.sunrise[1] || data.daily.sunrise[0],
            hourly24,
            daily7,
          });
        })
        .catch(() => {});
    }
  }, [ville, citiesConfig]);

  const toggleCompareCity = (cityName) => {
    setSelectedCompareCities((prev) =>
      prev.includes(cityName)
        ? prev.filter((c) => c !== cityName)
        : [...prev, cityName]
    );
  };

  if (chargementInit) {
    return (
      <div className="status-screen">
        Chargement de Météo Maroc – Smart Weather Prediction...
      </div>
    );
  }

  const atmoClass = getAtmosphereClass(
    cityForecast?.sunrise,
    cityForecast?.sunset
  );

  const currentLive = liveWeather[ville];

  return (
    <div className={`app-shell ${atmoClass}`}>
      {/* Barre latérale de navigation et découverte des villes */}
      <aside className="sidebar-rail">
        <div className="brand">
          <span className="brand-icon">🌤️</span>
          <div>
            <h1 className="brand-title">Météo Maroc</h1>
            <p className="brand-sub">Smart Weather Prediction</p>
          </div>
        </div>

        <div className="search-box">
          <input
            type="text"
            placeholder="🔍 Rechercher une ville..."
            value={recherche}
            onFocus={() => setShowSuggestions(true)}
            onBlur={() =>
              setTimeout(() => setShowSuggestions(false), 180)
            }
            onChange={(e) => {
              setRecherche(e.target.value);
              setShowSuggestions(true);
            }}
          />

          {showSuggestions && suggestions.length > 0 && (
            <ul className="suggestions-list">
              {suggestions.map((c) => (
                <li
                  key={c.ville}
                  onMouseDown={() => selectCity(c.ville)}
                >
                  <span>
                    {citiesConfig[c.ville]?.name || c.ville}
                  </span>

                  <span className="suggestion-temp">
                    {liveWeather[c.ville]
                      ? `${liveWeather[c.ville].temp} °C`
                      : "..."}
                  </span>
                </li>
              ))}
            </ul>
          )}
        </div>

        <div className="cities-vertical">
          {citiesInfo.map((c) => {
            const live = liveWeather[c.ville];

            return (
              <button
                key={c.ville}
                type="button"
                className={`city-card ${
                  ville === c.ville ? "active" : ""
                }`}
                onClick={() => selectCity(c.ville)}
              >
                <div
                  className="city-card-bg"
                  style={{
                    backgroundImage: `url(${
                      citiesConfig[c.ville]?.image ||
                      CITY_PHOTOS[c.ville] ||
                      CITY_PHOTOS.Casablanca
                    })`,
                  }}
                />

                <div className="city-card-overlay">
                  <div className="city-card-top">
                    <span className="city-name">
                      {citiesConfig[c.ville]?.name || c.ville}
                    </span>

                    <span className="city-temp">
                      {live ? `${live.temp} °C` : "..."}
                    </span>
                  </div>

                  <div className="city-card-bottom">
                    <span>
                      {live ? live.condition : "Chargement..."}
                    </span>

                    <span>{live ? live.time : ""}</span>
                  </div>
                </div>
              </button>
            );
          })}
        </div>
      </aside>

      {/* Scène principale Widescreen */}
      <main className="main-stage">
        {erreur && <div className="alert-error">{erreur}</div>}
        {liveError && <div className="alert-error">{liveError}</div>}

        {chargementData ? (
          <div className="status-inline">
            Chargement des données pour {ville}...
          </div>
        ) : (
          dashboard && (
            <>
              {/* Grand Hero Météo Immersif */}
              <section
                className="hero-immersive"
                style={{
                  backgroundImage: `url(${
                    citiesConfig[dashboard.ville]?.image ||
                    CITY_PHOTOS[dashboard.ville] ||
                    CITY_PHOTOS.Casablanca
                  })`,
                }}
              >
                <div className="hero-top">
                  <div>
                    <h2 className="hero-city-title">
                      {citiesConfig[dashboard.ville]?.name ||
                        dashboard.ville}
                    </h2>

                    <p className="hero-subtitle">
                      {currentDateMorocco} (Africa/Casablanca) • Source :
                      Open-Meteo.com
                    </p>
                  </div>

                  <div>
                    <div className="hero-giant-temp">
                      {currentLive ? `${currentLive.temp}°C` : "..."}
                    </div>

                    <div className="hero-condition">
                      {currentLive
                        ? currentLive.condition
                        : "Météo temps réel"}
                    </div>
                  </div>
                </div>

                <div className="hero-stats-strip">
                  <div className="hero-stat-pill">
                    <span>Min / Max aujourd&apos;hui</span>
                    <strong>
                      {currentLive
                        ? `${currentLive.tempMin}° / ${currentLive.tempMax}°C`
                        : "--"}
                    </strong>
                  </div>

                  <div className="hero-stat-pill">
                    <span>Humidité & Vent</span>
                    <strong>
                      {currentLive
                        ? `${currentLive.humidity}% • ${currentLive.wind} km/h`
                        : "--"}
                    </strong>
                  </div>

                  <div className="hero-stat-pill">
                    <span>Lever / Coucher</span>
                    <strong>
                      {cityForecast
                        ? `${cityForecast.sunrise.slice(11, 16)} / ${cityForecast.sunset.slice(11, 16)}`
                        : "--"}
                    </strong>
                  </div>

                  <div className="hero-stat-pill">
                    <span>Statut solaire</span>
                    <strong>
                      {cityForecast
                        ? Date.now() >=
                            new Date(cityForecast.sunrise).getTime() &&
                          Date.now() <=
                            new Date(cityForecast.sunset).getTime()
                          ? `☀️ Coucher dans ${formatRemaining(
                              cityForecast.sunset
                            )}`
                          : `🌙 Lever dans ${formatRemaining(
                              new Date(cityForecast.sunrise).getTime() >
                                Date.now()
                                ? cityForecast.sunrise
                                : cityForecast.nextSunrise
                            )}`
                        : "--"}
                    </strong>
                  </div>
                </div>
              </section>

              {/* Prévisions 24h et 7 jours */}
              {cityForecast && (
                <section className="golden-grid">
                  <div className="glass-panel">
                    <h3>
                      🕒 Prévisions horaires (24h – Open-Meteo)
                    </h3>

                    <div className="hourly-strip">
                      {cityForecast.hourly24.map((h) => (
                        <div
                          key={h.hour}
                          className={`hour-card ${
                            h.isCurrent ? "current-hour" : ""
                          }`}
                        >
                          <strong>{h.hour}</strong>
                          <span style={{ fontSize: "1.25rem" }}>
                            {h.icon}
                          </span>
                          <strong>{h.temp} °C</strong>
                          <span style={{ color: "#38bdf8" }}>
                            💧 {h.precip}%
                          </span>
                        </div>
                      ))}
                    </div>

                    <ResponsiveContainer width="100%" height={210}>
                      <LineChart data={cityForecast.hourly24}>
                        <CartesianGrid
                          strokeDasharray="3 3"
                          stroke="rgba(255,255,255,0.08)"
                        />
                        <XAxis dataKey="hour" stroke="#94a3b8" />
                        <YAxis unit=" °C" stroke="#94a3b8" />
                        <Tooltip />
                        <Line
                          type="monotone"
                          dataKey="temp"
                          name="Température (°C)"
                          stroke="#38bdf8"
                          strokeWidth={2.5}
                          dot={{ r: 2 }}
                        />
                      </LineChart>
                    </ResponsiveContainer>
                  </div>

                  <div className="glass-panel">
                    <h3>📅 Prévisions sur 7 jours</h3>

                    <div className="daily-list">
                      {cityForecast.daily7.map((d) => (
                        <div key={d.day} className="day-row">
                          <span style={{ minWidth: "90px" }}>
                            {d.day}
                          </span>
                          <span style={{ fontSize: "1.2rem" }}>
                            {d.icon}
                          </span>
                          <span
                            style={{
                              color: "#38bdf8",
                              fontSize: "0.82rem",
                            }}
                          >
                            💧 {d.precip}%
                          </span>
                          <strong>
                            ↑ {d.max}° / ↓ {d.min}°
                          </strong>
                        </div>
                      ))}
                    </div>
                  </div>
                </section>
              )}

              {/* Prévision de Température ML */}
              <section className="ml-hero-panel">
                <h3>🔮 Prévision de Température</h3>

                <div
                  style={{
                    display: "flex",
                    flexWrap: "wrap",
                    gap: "1rem",
                    alignItems: "center",
                    marginBottom: "1rem",
                  }}
                >
                  <input
                    type="date"
                    value={predictDate}
                    onChange={(e) => setPredictDate(e.target.value)}
                    style={{
                      padding: "0.55rem 0.9rem",
                      borderRadius: "8px",
                      border: "1px solid var(--border)",
                      background: "rgba(15,23,42,0.85)",
                      color: "#fff",
                    }}
                  />

                  <button
                    type="button"
                    className="tab active"
                    onClick={handlePredict}
                    disabled={predictLoading}
                  >
                    {predictLoading
                      ? "Calcul en cours..."
                      : "Prédire la température"}
                  </button>
                </div>

                {predictError && (
                  <div className="alert-error">{predictError}</div>
                )}

                {predictionResult && (
                  <>
                    <div
                      className="metrics-grid"
                      style={{ marginBottom: "1.25rem" }}
                    >
                      <div className="metric-card">
                        <span className="metric-label">
                          Température prédite ({predictionResult.date})
                        </span>

                        <strong
                          className="metric-value"
                          style={{
                            color: "#fbbf24",
                            fontSize: "1.9rem",
                          }}
                        >
                          {predictionResult.predicted_temp} °C
                        </strong>
                      </div>

                      <div className="metric-card">
                        <span className="metric-label">
                          Modèle ML sélectionné
                        </span>

                        <strong
                          className="metric-value"
                          style={{ fontSize: "1.15rem" }}
                        >
                          {predictionResult.model_name}
                        </strong>
                      </div>

                      <div className="metric-card">
                        <span className="metric-label">Erreur MAE</span>
                        <strong className="metric-value">
                          {predictionResult.mae} °C
                        </strong>
                      </div>

                      <div className="metric-card">
                        <span className="metric-label">Erreur RMSE</span>
                        <strong className="metric-value">
                          {predictionResult.rmse} °C
                        </strong>
                      </div>
                    </div>

                    <ResponsiveContainer width="100%" height={280}>
                      <LineChart
                        data={predictionResult.forecast_series}
                      >
                        <CartesianGrid
                          strokeDasharray="3 3"
                          stroke="rgba(255,255,255,0.1)"
                        />
                        <XAxis
                          dataKey="date"
                          minTickGap={20}
                          stroke="#94a3b8"
                        />
                        <YAxis unit=" °C" stroke="#94a3b8" />
                        <Tooltip />
                        <Legend />

                        <Line
                          type="monotone"
                          dataKey="actual"
                          name="Historique réel (°C)"
                          stroke="#38bdf8"
                          dot={false}
                          strokeWidth={2}
                        />

                        <Line
                          type="monotone"
                          dataKey="predicted"
                          name="Prédiction future (°C)"
                          stroke="#fbbf24"
                          strokeDasharray="5 5"
                          dot={{ r: 3 }}
                          strokeWidth={2.5}
                        />
                      </LineChart>
                    </ResponsiveContainer>
                  </>
                )}
              </section>

              {/* 4 cartes d'indicateurs */}
              <section className="metrics-grid">
                <div className="metric-card">
                  <span className="metric-label">
                    Prévision du {dashboard.prevision.date}
                  </span>
                  <strong className="metric-value">
                    {dashboard.prevision.temp_max.toFixed(1)} °C
                  </strong>
                </div>

                <div className="metric-card">
                  <span className="metric-label">
                    Température max moyenne
                  </span>
                  <strong className="metric-value">
                    {dashboard.temp_max_moyenne.toFixed(1)} °C
                  </strong>
                </div>

                <div className="metric-card">
                  <span className="metric-label">
                    Pluie totale enregistrée
                  </span>
                  <strong className="metric-value">
                    {dashboard.pluie_totale} mm
                  </strong>
                </div>

                <div className="metric-card">
                  <span className="metric-label">Erreur moyenne (MAE)</span>
                  <strong className="metric-value">
                    {dashboard.modele.erreur.toFixed(2)} °C
                  </strong>
                </div>
              </section>

              {/* Onglets */}
              <div className="tabs">
                <button
                  type="button"
                  className={
                    onglet === "temperatures" ? "tab active" : "tab"
                  }
                  onClick={() => setOnglet("temperatures")}
                >
                  🌡️ Températures
                </button>

                <button
                  type="button"
                  className={onglet === "pluie" ? "tab active" : "tab"}
                  onClick={() => setOnglet("pluie")}
                >
                  🌧️ Pluie
                </button>

                <button
                  type="button"
                  className={
                    onglet === "comparaison" ? "tab active" : "tab"
                  }
                  onClick={() => setOnglet("comparaison")}
                >
                  🏙️ Comparaison des villes
                </button>

                <button
                  type="button"
                  className={onglet === "ml" ? "tab active" : "tab"}
                  onClick={() => setOnglet("ml")}
                >
                  🤖 Performances ML
                </button>
              </div>

              {/* Contenu des onglets */}
              <section className="chart-card">
                {onglet === "temperatures" && (
                  <>
                    <div
                      style={{
                        display: "flex",
                        justifyContent: "space-between",
                        alignItems: "center",
                        flexWrap: "wrap",
                        gap: "10px",
                        marginBottom: "14px",
                      }}
                    >
                      <h3 style={{ margin: 0 }}>
                        Évolution des températures quotidiennes (°C)
                      </h3>

                      <div
                        className="compare-pills"
                        style={{ marginBottom: 0 }}
                      >
                        {[
                          { id: "30j", label: "30 jours" },
                          { id: "3m", label: "3 mois" },
                          { id: "1a", label: "1 an" },
                          { id: "tout", label: "Tout" },
                        ].map((p) => (
                          <button
                            key={p.id}
                            type="button"
                            className={`pill ${
                              periode === p.id ? "selected" : ""
                            }`}
                            onClick={() => setPeriode(p.id)}
                          >
                            {p.label}
                          </button>
                        ))}
                      </div>
                    </div>

                    <ResponsiveContainer width="100%" height={400}>
                      <LineChart
                        data={
                          periode === "30j"
                            ? dashboard.temperatures.slice(-30)
                            : periode === "3m"
                              ? dashboard.temperatures.slice(-90)
                              : periode === "1a"
                                ? dashboard.temperatures.slice(-365)
                                : dashboard.temperatures
                        }
                      >
                        <CartesianGrid
                          strokeDasharray="3 3"
                          stroke="rgba(255,255,255,0.1)"
                        />
                        <XAxis
                          dataKey="date"
                          minTickGap={40}
                          stroke="#94a3b8"
                        />
                        <YAxis unit=" °C" stroke="#94a3b8" />
                        <Tooltip />
                        <Legend />

                        <Line
                          type="monotone"
                          dataKey="temp_max"
                          name="Température max"
                          stroke="#fb923c"
                          dot={false}
                          strokeWidth={2}
                        />

                        <Line
                          type="monotone"
                          dataKey="temp_min"
                          name="Température min"
                          stroke="#38bdf8"
                          dot={false}
                          strokeWidth={2}
                        />
                      </LineChart>
                    </ResponsiveContainer>
                  </>
                )}

                {onglet === "pluie" && (
                  <>
                    <div
                      style={{
                        display: "flex",
                        justifyContent: "space-between",
                        alignItems: "center",
                        flexWrap: "wrap",
                        gap: "10px",
                        marginBottom: "14px",
                      }}
                    >
                      <h3 style={{ margin: 0 }}>
                        Évolution des précipitations par mois (mm)
                      </h3>

                      <div
                        className="compare-pills"
                        style={{ marginBottom: 0 }}
                      >
                        {[
                          { id: "1a", label: "1 an" },
                          { id: "tout", label: "Tout" },
                        ].map((p) => (
                          <button
                            key={p.id}
                            type="button"
                            className={`pill ${
                              periode === p.id ? "selected" : ""
                            }`}
                            onClick={() => setPeriode(p.id)}
                          >
                            {p.label}
                          </button>
                        ))}
                      </div>
                    </div>

                    <ResponsiveContainer width="100%" height={400}>
                      <BarChart
                        data={
                          periode === "1a"
                            ? dashboard.pluie_par_mois.slice(-12)
                            : dashboard.pluie_par_mois
                        }
                      >
                        <CartesianGrid
                          strokeDasharray="3 3"
                          stroke="rgba(255,255,255,0.1)"
                        />
                        <XAxis
                          dataKey="mois"
                          minTickGap={25}
                          stroke="#94a3b8"
                        />
                        <YAxis unit=" mm" stroke="#94a3b8" />
                        <Tooltip />

                        <Bar
                          dataKey="pluie_mm"
                          name="Pluie (mm)"
                          fill="#38bdf8"
                          radius={[4, 4, 0, 0]}
                        />
                      </BarChart>
                    </ResponsiveContainer>
                  </>
                )}

                {onglet === "comparaison" && (
                  <div className="compare-container">
                    <h3>Comparaison multi-villes</h3>

                    <div className="compare-pills">
                      {citiesInfo.map((c) => (
                        <button
                          key={c.ville}
                          type="button"
                          className={`pill ${
                            selectedCompareCities.includes(c.ville)
                              ? "selected"
                              : ""
                          }`}
                          onClick={() => toggleCompareCity(c.ville)}
                        >
                          {c.ville}
                        </button>
                      ))}
                    </div>

                    {compareData.resume.length > 0 && (
                      <>
                        <div className="table-wrapper">
                          <table className="data-table">
                            <thead>
                              <tr>
                                <th>Ville</th>
                                <th>Temp. moyenne</th>
                                <th>Temp. max absolue</th>
                                <th>Temp. min absolue</th>
                                <th>Pluie totale</th>
                              </tr>
                            </thead>

                            <tbody>
                              {compareData.resume.map((r) => (
                                <tr key={r.ville}>
                                  <td>{r.ville}</td>
                                  <td>{r.temp_moyenne} °C</td>
                                  <td>{r.temp_max} °C</td>
                                  <td>{r.temp_min} °C</td>
                                  <td>{r.pluie_totale} mm</td>
                                </tr>
                              ))}
                            </tbody>
                          </table>
                        </div>

                        <h4 style={{ marginTop: "1.5rem" }}>
                          Évolution climatique mensuelle (Température max
                          moyenne)
                        </h4>

                        <ResponsiveContainer width="100%" height={360}>
                          <LineChart data={compareData.evolution}>
                            <CartesianGrid
                              strokeDasharray="3 3"
                              stroke="rgba(255,255,255,0.1)"
                            />
                            <XAxis
                              dataKey="mois"
                              minTickGap={25}
                              stroke="#94a3b8"
                            />
                            <YAxis unit=" °C" stroke="#94a3b8" />
                            <Tooltip />
                            <Legend />

                            {selectedCompareCities.map((v, idx) => (
                              <Line
                                key={v}
                                type="monotone"
                                dataKey={v}
                                stroke={
                                  COMPARE_COLORS[
                                    idx % COMPARE_COLORS.length
                                  ]
                                }
                                dot={false}
                                strokeWidth={2}
                              />
                            ))}
                          </LineChart>
                        </ResponsiveContainer>
                      </>
                    )}
                  </div>
                )}

                {onglet === "ml" && modelsData && (
                  <div className="ml-container">
                    <h3>Machine Learning Performance</h3>

                    <div
                      className="metrics-grid"
                      style={{ marginBottom: "1.5rem" }}
                    >
                      <div className="metric-card">
                        <span className="metric-label">
                          Meilleur Modèle
                        </span>
                        <strong className="metric-value">
                          {modelsData.metrics.best_model}
                        </strong>
                      </div>

                      <div className="metric-card">
                        <span className="metric-label">
                          Validation MAE
                        </span>
                        <strong className="metric-value">
                          {modelsData.metrics.mae} °C
                        </strong>
                      </div>

                      <div className="metric-card">
                        <span className="metric-label">
                          Validation RMSE
                        </span>
                        <strong className="metric-value">
                          {modelsData.metrics.rmse} °C
                        </strong>
                      </div>

                      <div className="metric-card">
                        <span className="metric-label">
                          R² Score / MAPE
                        </span>
                        <strong className="metric-value">
                          {modelsData.metrics.r2} (
                          {modelsData.metrics.mape}%)
                        </strong>
                      </div>
                    </div>

                    <div className="table-wrapper">
                      <table className="data-table">
                        <thead>
                          <tr>
                            <th>Rang</th>
                            <th>Modèle</th>
                            <th>Train MAE</th>
                            <th>Val MAE (°C)</th>
                            <th>RMSE (°C)</th>
                            <th>R² Score</th>
                            <th>MAPE (%)</th>
                            <th>Temps (s)</th>
                          </tr>
                        </thead>

                        <tbody>
                          {modelsData.comparison.map((m) => (
                            <tr
                              key={m.model}
                              className={
                                m.model === modelsData.metrics.best_model
                                  ? "best-row"
                                  : ""
                              }
                            >
                              <td>#{m.rank}</td>

                              <td>
                                {m.model}{" "}
                                {m.model === modelsData.metrics.best_model && (
                                  <span className="best-badge">
                                    ★ Meilleur Modèle
                                  </span>
                                )}
                              </td>

                              <td>{m.train_mae}</td>
                              <td>{m.mae}</td>
                              <td>{m.rmse}</td>
                              <td>{m.r2}</td>
                              <td>{m.mape}%</td>
                              <td>{m.train_time_s}s</td>
                            </tr>
                          ))}
                        </tbody>
                      </table>
                    </div>

                    <h3 style={{ marginTop: "2.25rem" }}>
                      Jupyter Notebook Results
                    </h3>

                    <div className="plots-grid">
                      {modelsData.plots.map((plotName) => (
                        <div key={plotName} className="plot-card">
                          <img
                            src={`${API_BASE_URL}/artifacts/plots/${plotName}`}
                            alt={plotName}
                            loading="lazy"
                          />
                        </div>
                      ))}
                    </div>
                  </div>
                )}
              </section>
            </>
          )
        )}
      </main>
    </div>
  );
}
