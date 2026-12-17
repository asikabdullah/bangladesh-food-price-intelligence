# Bangladesh Essential Food Price & Supply Shock Intelligence Engine

[![CI](https://github.com/asikabdullah/bangladesh-food-price-intelligence/actions/workflows/ci.yml/badge.svg)](https://github.com/asikabdullah/bangladesh-food-price-intelligence/actions/workflows/ci.yml)
[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://asik-bd-food-prices.streamlit.app/)

**Live Interactive Dashboard:** https://asik-bd-food-prices.streamlit.app/

An end-to-end **Bangladesh Commodity Price Forecasting, Supply Shock Detection, and Regional Spread Analytics** system built on **11 years of real market observations (2016–2026)** across **all 8 divisions** (`Dhaka`, `Chattogram`, `Rajshahi`, `Khulna`, `Sylhet`, `Rangpur`, `Barisal`, `Mymensingh`).

---

## Visual Overview

![Bangladesh Price Forecast and Benchmark](assets/bd_forecast_and_benchmark.png)

![Bangladesh Division Spread and 11-Item Inflation](assets/bd_divisions_and_inflation.png)

---

## Real Data Sources
- **Retail Food Prices & 123 Markets:** [UN World Food Programme (WFP) / HDX Bangladesh Food Prices](https://data.humdata.org/dataset/wfp-food-prices-for-bangladesh) (`2016-02-15` to `2026-11-15`).
- **Division-Level Weather & Monsoon Intensity:** [Open-Meteo Historical Archive API](https://open-meteo.com/) (`temp_c`, `rainfall_mm`, `heavy_rain_days >= 20 mm` per division capital).
- **Calendar & Festival Signals:** `holidays` (`BD`) including Eid/Ramadan months and Boro/Aman rice harvest cycles.

---

## 6-Month Holdout Accuracy Across All 8 Divisions

| Commodity | Unit | Best Model | MAE (BDT) | RMSE (BDT) | WAPE (%) |
|---|---|---|---:|---:|---:|
| `Rice (coarse)` | KG | **LightGBM** | 1.66 | 1.95 | **3.42%** |
| `Wheat flour` | KG | **LightGBM** | 3.11 | 3.81 | **5.45%** |
| `Lentils (masur)` | KG | **Ensemble** | 3.22 | 4.49 | **3.46%** |
| `Oil (palm)` | L | **Ensemble** | 3.15 | 4.08 | **1.87%** |

---

## Core Modules
1. **Multi-Division Price Forecasting (`LightGBM` + `Prophet` + `Ensemble`)**:
   - Pooled multi-division **LightGBM Quantile Forecaster** (`P10`, `P50`, `P90`) + division-level **Prophet** with weather, Eid, and implied USD/BDT exchange rate regressors.
   - Interactive **What-If Climate & Macro Shock Simulator** (Monsoon Rainfall Shock %, Temperature Anomaly °C, USD/BDT FX Shift, Eid Window).
2. **Bangladesh Division Geo Map & Supply Shock Alerts (`src/intelligence.py`)**:
   - Flags `STABLE`, `ELEVATED`, and `SHOCK_ALERT` divisions using **MoM %**, **YoY %**, and **12-Month Rolling Z-Scores**.
   - Computes **Inter-Division Arbitrage Spread** (lowest-cost source vs highest-price destination division).
3. **11-Item Essential Food Inflation Tracker (2024–2026)**:
   - Tracks `Rice (coarse)`, `Wheat flour`, `Lentils (masur)`, `Oil (palm)`, `Oil (soybean, fortified)`, `Potatoes`, `Onions`, `Sugar`, `Eggs`, `Broiler Chicken`, and `Green Chili`.

---

## Quickstart

### Local Python Setup
```powershell
git clone https://github.com/asikabdullah/bangladesh-food-price-intelligence.git
cd bangladesh-food-price-intelligence
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pytest -v
```

### Run FastAPI + Dashboard Together (Windows)
```bat
run_all.bat
```
- **Dashboard:** `http://localhost:8502`
- **FastAPI Swagger Docs:** `http://127.0.0.1:8002/docs`

### Docker
```bash
# Run Interactive Streamlit Dashboard
docker build -t bd-food-price-intel .
docker run -p 8502:8502 bd-food-price-intel

# Or run FastAPI service
docker run -p 8002:8002 bd-food-price-intel uvicorn app.main:app --host 0.0.0.0 --port 8002
```

### Deploy Free on Streamlit Community Cloud
1. Push this repository to GitHub.
2. Go to [share.streamlit.io](https://share.streamlit.io/) → **Create app** → select your repository and branch (`main`).
3. Set **Main file path** to `dashboard/app.py` and click **Deploy** (uses `data/bd_food_prices_panel.csv` and `data/bd_market_basket.csv` directly in standalone engine mode).
