"""Leak-free monthly feature engineering for Bangladesh commodity price forecasting."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.config import BD_DIVISIONS

DIVISION_TO_ID = {div: idx for idx, div in enumerate(sorted(BD_DIVISIONS.keys()))}

EXOG_COLS = [
    "temp_c",
    "rainfall_mm",
    "heavy_rain_days",
    "bd_holiday_count",
    "is_eid_month",
    "implied_fx_bdt_usd",
]

LAG_MONTHS = (1, 2, 3, 6, 12)
ROLL_MONTHS = (3, 6)

FEATURE_COLS = [
    "division_id",
    "trend_idx",
    "month",
    "month_sin",
    "month_cos",
    "is_monsoon",
    "is_boro_aman_harvest",
    "temp_c",
    "rainfall_mm",
    "heavy_rain_days",
    "bd_holiday_count",
    "is_eid_month",
    "implied_fx_bdt_usd",
    "lag_1",
    "lag_2",
    "lag_3",
    "lag_6",
    "lag_12",
    "roll_mean_3",
    "roll_mean_6",
    "roll_std_6",
    "mom_pct_lag1",
]


def _add_calendar_weather_features(df: pd.DataFrame, origin_date: pd.Timestamp) -> pd.DataFrame:
    out = df.copy()
    dts = pd.to_datetime(out["date"])
    out["division_id"] = out["division"].map(DIVISION_TO_ID).fillna(0).astype(int)
    out["trend_idx"] = ((dts.dt.year - origin_date.year) * 12 + (dts.dt.month - origin_date.month)).astype(float)
    out["month"] = dts.dt.month.astype(int)
    out["month_sin"] = np.sin(2.0 * np.pi * out["month"] / 12.0)
    out["month_cos"] = np.cos(2.0 * np.pi * out["month"] / 12.0)
    # Bangladesh monsoon (June–September) and main rice harvest windows (May–June Boro, Nov–Dec Aman)
    out["is_monsoon"] = out["month"].isin([6, 7, 8, 9]).astype(int)
    out["is_boro_aman_harvest"] = out["month"].isin([5, 6, 11, 12]).astype(int)
    return out


def build_commodity_training_features(
    commodity_df: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.Timestamp]:
    """Build pooled multi-division leak-free feature matrix for one commodity."""
    df = commodity_df.sort_values(["division", "date"]).reset_index(drop=True).copy()
    origin_date = pd.to_datetime(df["date"]).min()
    df = _add_calendar_weather_features(df, origin_date=origin_date)

    grouped_frames = []
    for _, grp in df.groupby("division", sort=False):
        g = grp.sort_values("date").copy()
        shifted = g["price_bdt"].shift(1)
        for lag in LAG_MONTHS:
            g[f"lag_{lag}"] = shifted.shift(lag - 1) if lag > 1 else shifted
        for win in ROLL_MONTHS:
            g[f"roll_mean_{win}"] = shifted.rolling(win, min_periods=win).mean()
        g["roll_std_6"] = shifted.rolling(6, min_periods=6).std().fillna(0.0)
        g["mom_pct_lag1"] = ((g["lag_1"] - g["lag_2"]) / np.maximum(g["lag_2"], 1.0)) * 100.0
        grouped_frames.append(g)

    out = pd.concat(grouped_frames, ignore_index=True)
    out = out.dropna(subset=[f"lag_{max(LAG_MONTHS)}", "roll_mean_6", "mom_pct_lag1"]).reset_index(drop=True)
    return out, origin_date


def build_single_month_features(
    future_row: dict,
    price_history: list[float],
    origin_date: pd.Timestamp,
) -> pd.DataFrame:
    """Build a 1-row feature frame for recursive multi-month forecasting."""
    frame = pd.DataFrame([future_row])
    frame = _add_calendar_weather_features(frame, origin_date=origin_date)

    hist = np.asarray(price_history, dtype=float)
    for lag in LAG_MONTHS:
        frame[f"lag_{lag}"] = float(hist[-lag]) if len(hist) >= lag else float(np.mean(hist))
    for win in ROLL_MONTHS:
        sl = hist[-win:] if len(hist) >= win else hist
        frame[f"roll_mean_{win}"] = float(np.mean(sl))
    last6 = hist[-6:] if len(hist) >= 6 else hist
    frame["roll_std_6"] = float(np.std(last6, ddof=1)) if len(last6) > 1 else 0.0
    lag1 = float(frame["lag_1"].iloc[0])
    lag2 = float(frame["lag_2"].iloc[0])
    frame["mom_pct_lag1"] = ((lag1 - lag2) / max(lag2, 1.0)) * 100.0
    return frame[FEATURE_COLS]
