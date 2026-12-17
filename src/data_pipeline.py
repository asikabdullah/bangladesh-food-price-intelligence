"""Build clean Bangladesh division-commodity monthly panel with Open-Meteo weather & BD holidays."""

from __future__ import annotations

import holidays
import httpx
import numpy as np
import pandas as pd

from src.config import (
    BASKET_COMMODITIES,
    BD_DIVISIONS,
    CORE_COMMODITIES,
    DATA_DIR,
    RAW_DIR,
    WFP_MARKETS_URL,
    WFP_PRICES_URL,
)

PANEL_CSV = DATA_DIR / "bd_food_prices_panel.csv"
BASKET_CSV = DATA_DIR / "bd_market_basket.csv"
WEATHER_CSV = DATA_DIR / "bd_division_weather_monthly.csv"


def ensure_raw_wfp_files() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Download WFP Bangladesh food prices & markets CSVs if not already cached locally."""
    prices_path = RAW_DIR / "wfp_food_prices_bgd.csv"
    markets_path = RAW_DIR / "wfp_markets_bgd.csv"

    if not prices_path.exists():
        resp = httpx.get(WFP_PRICES_URL, follow_redirects=True, timeout=60.0)
        resp.raise_for_status()
        prices_path.write_bytes(resp.content)

    if not markets_path.exists():
        resp = httpx.get(WFP_MARKETS_URL, follow_redirects=True, timeout=30.0)
        resp.raise_for_status()
        markets_path.write_bytes(resp.content)

    prices_df = pd.read_csv(prices_path, low_memory=False)
    if len(prices_df) and prices_df.iloc[0].astype(str).str.startswith("#").any():
        prices_df = prices_df.iloc[1:].reset_index(drop=True)

    markets_df = pd.read_csv(markets_path, low_memory=False)
    if len(markets_df) and markets_df.iloc[0].astype(str).str.startswith("#").any():
        markets_df = markets_df.iloc[1:].reset_index(drop=True)

    return prices_df, markets_df


def fetch_bd_division_weather_monthly(start_date: str = "2016-01-01", end_date: str = "2026-11-30") -> pd.DataFrame:
    """Fetch or load monthly temperature, total rainfall, and heavy-rain days per BD division."""
    if WEATHER_CSV.exists():
        return pd.read_csv(WEATHER_CSV)

    rows = []
    for div, coords in BD_DIVISIONS.items():
        url = (
            "https://archive-api.open-meteo.com/v1/archive"
            f"?latitude={coords['lat']}&longitude={coords['lon']}"
            f"&start_date={start_date}&end_date={end_date}"
            "&daily=temperature_2m_mean,precipitation_sum&timezone=Asia/Dhaka"
        )
        r = httpx.get(url, timeout=30.0)
        r.raise_for_status()
        daily = r.json()["daily"]
        d_df = pd.DataFrame(
            {
                "date": pd.to_datetime(daily["time"]),
                "temp_c": pd.to_numeric(daily["temperature_2m_mean"], errors="coerce"),
                "precip_mm": pd.to_numeric(daily["precipitation_sum"], errors="coerce"),
            }
        )
        d_df["month"] = d_df["date"].dt.to_period("M").dt.to_timestamp() + pd.Timedelta(days=14)
        d_df["heavy_rain_day"] = (d_df["precip_mm"] >= 20.0).astype(int)
        m_df = (
            d_df.groupby("month", as_index=False)
            .agg(
                temp_c=("temp_c", "mean"),
                rainfall_mm=("precip_mm", "sum"),
                heavy_rain_days=("heavy_rain_day", "sum"),
            )
        )
        m_df["division"] = div
        m_df["date"] = m_df["month"].dt.strftime("%Y-%m-%d")
        m_df["temp_c"] = np.round(m_df["temp_c"], 2)
        m_df["rainfall_mm"] = np.round(m_df["rainfall_mm"], 1)
        rows.append(m_df[["date", "division", "temp_c", "rainfall_mm", "heavy_rain_days"]])

    weather_df = pd.concat(rows, ignore_index=True)
    weather_df.to_csv(WEATHER_CSV, index=False)
    return weather_df


def _month_holiday_features(dates: pd.Series) -> pd.DataFrame:
    """Compute Bangladesh holiday count and Eid/festival indicator per month."""
    years = sorted({int(str(d)[:4]) for d in dates} | {2027, 2028})
    bd_cal = holidays.country_holidays("BD", years=years)

    holiday_dates_by_ym: dict[str, list[str]] = {}
    for dt, name in bd_cal.items():
        ym = f"{dt.year:04d}-{dt.month:02d}"
        holiday_dates_by_ym.setdefault(ym, []).append(str(name))

    out = []
    for d_str in dates:
        ym = str(d_str)[:7]
        names = holiday_dates_by_ym.get(ym, [])
        is_eid = int(any("eid" in n.lower() or "ramadan" in n.lower() or "shab" in n.lower() for n in names))
        out.append({"bd_holiday_count": len(names), "is_eid_month": is_eid})
    return pd.DataFrame(out)


def build_bangladesh_datasets(force_rebuild: bool = False) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build and cache the monthly core forecasting panel and 11-item market basket."""
    if not force_rebuild and PANEL_CSV.exists() and BASKET_CSV.exists():
        return pd.read_csv(PANEL_CSV), pd.read_csv(BASKET_CSV)

    prices_df, _ = ensure_raw_wfp_files()
    prices_df["price"] = pd.to_numeric(prices_df["price"], errors="coerce")
    prices_df["usdprice"] = pd.to_numeric(prices_df["usdprice"], errors="coerce")
    prices_df["latitude"] = pd.to_numeric(prices_df["latitude"], errors="coerce")
    prices_df["longitude"] = pd.to_numeric(prices_df["longitude"], errors="coerce")

    retail = prices_df[
        (prices_df["pricetype"] == "Retail")
        & (prices_df["date"] >= "2016-01-01")
        & (prices_df["admin1"].isin(BD_DIVISIONS.keys()))
    ].dropna(subset=["price", "admin1", "commodity"]).copy()

    # Standardize month anchor to YYYY-MM-15
    retail["month_date"] = pd.to_datetime(retail["date"]).dt.to_period("M").dt.to_timestamp() + pd.Timedelta(days=14)
    retail["date_std"] = retail["month_date"].dt.strftime("%Y-%m-%d")

    min_d = retail["date_std"].min()
    max_d = retail["date_std"].max()
    weather_df = fetch_bd_division_weather_monthly(
        start_date=f"{min_d[:7]}-01",
        end_date=f"{max_d[:7]}-28",
    )

    # 1. Core 4-commodity monthly panel (2016–2026) across all 8 divisions
    core_sub = retail[retail["commodity"].isin(CORE_COMMODITIES)].copy()
    core_agg = (
        core_sub.groupby(["date_std", "admin1", "commodity", "unit"], as_index=False)
        .agg(
            price_bdt=("price", "median"),
            usd_price=("usdprice", "median"),
            market_count=("market", "nunique"),
        )
        .rename(columns={"date_std": "date", "admin1": "division"})
    )

    all_months = pd.date_range(min_d, max_d, freq="MS") + pd.Timedelta(days=14)
    month_strs = all_months.strftime("%Y-%m-%d")

    panel_frames = []
    unit_map = core_agg.groupby("commodity")["unit"].first().to_dict()
    for div in BD_DIVISIONS:
        for comm in CORE_COMMODITIES:
            sub = core_agg[(core_agg["division"] == div) & (core_agg["commodity"] == comm)]
            grid = pd.DataFrame({"date": month_strs}).merge(sub, on="date", how="left")
            grid["division"] = div
            grid["commodity"] = comm
            grid["unit"] = unit_map.get(comm, "KG")
            grid["price_bdt"] = grid["price_bdt"].interpolate(method="linear").ffill().bfill()
            grid["usd_price"] = grid["usd_price"].interpolate(method="linear").ffill().bfill()
            grid["market_count"] = grid["market_count"].fillna(1).astype(int)
            panel_frames.append(grid)

    panel = pd.concat(panel_frames, ignore_index=True)
    panel = panel.merge(weather_df, on=["date", "division"], how="left")
    panel["temp_c"] = panel["temp_c"].ffill().bfill().fillna(26.0)
    panel["rainfall_mm"] = panel["rainfall_mm"].fillna(0.0)
    panel["heavy_rain_days"] = panel["heavy_rain_days"].fillna(0).astype(int)
    panel["implied_fx_bdt_usd"] = np.round(panel["price_bdt"] / np.maximum(panel["usd_price"], 0.01), 2)

    hol_feats = _month_holiday_features(panel["date"])
    panel = pd.concat([panel, hol_feats], axis=1)
    panel["price_bdt"] = np.round(panel["price_bdt"], 2)
    panel["usd_price"] = np.round(panel["usd_price"], 3)
    panel.to_csv(PANEL_CSV, index=False)

    # 2. Recent 11-item market basket across divisions & markets (2024–2026)
    basket_sub = retail[retail["commodity"].isin(BASKET_COMMODITIES) & (retail["date"] >= "2024-01-01")].copy()
    basket_agg = (
        basket_sub.groupby(["date_std", "admin1", "admin2", "market", "commodity", "unit"], as_index=False)
        .agg(
            price_bdt=("price", "median"),
            usd_price=("usdprice", "median"),
            latitude=("latitude", "first"),
            longitude=("longitude", "first"),
        )
        .rename(columns={"date_std": "date", "admin1": "division", "admin2": "district"})
    )
    basket_agg["price_bdt"] = np.round(basket_agg["price_bdt"], 2)
    basket_agg.to_csv(BASKET_CSV, index=False)

    return panel, basket_agg
