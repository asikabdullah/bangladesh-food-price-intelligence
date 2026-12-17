"""Bangladesh supply shock detection, division spread analysis, and inflation basket analytics."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from src.config import BD_DIVISIONS


def compute_supply_shock_report(panel_df: pd.DataFrame, commodity: str) -> list[dict[str, Any]]:
    """Evaluate MoM %, YoY %, 12-month rolling z-score, and shock status across all 8 divisions."""
    sub = panel_df[panel_df["commodity"] == commodity].sort_values(["division", "date"])
    rows = []
    for div, grp in sub.groupby("division"):
        g = grp.sort_values("date").reset_index(drop=True)
        latest = g.iloc[-1]
        cur_p = float(latest["price_bdt"])
        prev_1m = float(g.iloc[-2]["price_bdt"]) if len(g) >= 2 else cur_p
        prev_12m = float(g.iloc[-13]["price_bdt"]) if len(g) >= 13 else float(g.iloc[0]["price_bdt"])

        mom_pct = ((cur_p - prev_1m) / max(prev_1m, 1.0)) * 100.0
        yoy_pct = ((cur_p - prev_12m) / max(prev_12m, 1.0)) * 100.0

        tail_12 = g["price_bdt"].tail(13).iloc[:-1] if len(g) >= 13 else g["price_bdt"]
        mu = float(tail_12.mean())
        sd = float(tail_12.std(ddof=1)) if len(tail_12) > 1 else 1.0
        zscore = (cur_p - mu) / max(sd, 0.5)

        if abs(zscore) >= 2.2 or abs(mom_pct) >= 12.0:
            status = "SHOCK_ALERT"
        elif abs(zscore) >= 1.4 or abs(mom_pct) >= 6.0:
            status = "ELEVATED"
        else:
            status = "STABLE"

        rows.append(
            {
                "division": div,
                "division_bn": BD_DIVISIONS[div]["bn"],
                "lat": BD_DIVISIONS[div]["lat"],
                "lon": BD_DIVISIONS[div]["lon"],
                "latest_date": str(latest["date"]),
                "current_price_bdt": round(cur_p, 2),
                "mom_pct": round(mom_pct, 2),
                "yoy_pct": round(yoy_pct, 2),
                "zscore_12m": round(zscore, 2),
                "rainfall_mm": round(float(latest["rainfall_mm"]), 1),
                "temp_c": round(float(latest["temp_c"]), 1),
                "status": status,
            }
        )
    return sorted(rows, key=lambda r: r["current_price_bdt"], reverse=True)


def compute_division_arbitrage_matrix(panel_df: pd.DataFrame, commodity: str) -> dict[str, Any]:
    """Identify lowest-cost source division vs highest-price destination division."""
    shock_rows = compute_supply_shock_report(panel_df, commodity)
    cheapest = min(shock_rows, key=lambda r: r["current_price_bdt"])
    priciest = max(shock_rows, key=lambda r: r["current_price_bdt"])
    spread_bdt = round(priciest["current_price_bdt"] - cheapest["current_price_bdt"], 2)
    spread_pct = round((spread_bdt / max(cheapest["current_price_bdt"], 1.0)) * 100.0, 2)
    national_avg = round(float(np.mean([r["current_price_bdt"] for r in shock_rows])), 2)

    return {
        "commodity": commodity,
        "latest_date": cheapest["latest_date"],
        "national_avg_bdt": national_avg,
        "cheapest_division": cheapest["division"],
        "cheapest_price_bdt": cheapest["current_price_bdt"],
        "priciest_division": priciest["division"],
        "priciest_price_bdt": priciest["current_price_bdt"],
        "inter_division_spread_bdt": spread_bdt,
        "inter_division_spread_pct": spread_pct,
        "divisions": shock_rows,
    }


def compute_basket_inflation_summary(basket_df: pd.DataFrame, division: str | None = None) -> dict[str, Any]:
    """Compute recent 11-item essential food basket prices & YoY/MoM inflation."""
    df = basket_df.copy()
    if division and division != "All Bangladesh":
        df = df[df["division"] == division]

    latest_date = str(df["date"].max())
    dates_sorted = sorted(df["date"].unique())
    prev_1m_date = dates_sorted[-2] if len(dates_sorted) >= 2 else latest_date
    prev_12m_date = dates_sorted[-13] if len(dates_sorted) >= 13 else dates_sorted[0]

    def _agg(d: str) -> pd.Series:
        return df[df["date"] == d].groupby("commodity")["price_bdt"].median()

    cur_s = _agg(latest_date)
    m1_s = _agg(prev_1m_date)
    y1_s = _agg(prev_12m_date)
    unit_s = df.groupby("commodity")["unit"].first()

    items = []
    for comm, cur_val in cur_s.items():
        p1 = float(m1_s.get(comm, cur_val))
        p12 = float(y1_s.get(comm, cur_val))
        items.append(
            {
                "commodity": comm,
                "unit": str(unit_s.get(comm, "KG")),
                "current_bdt": round(float(cur_val), 2),
                "mom_pct": round(((float(cur_val) - p1) / max(p1, 1.0)) * 100.0, 2),
                "yoy_pct": round(((float(cur_val) - p12) / max(p12, 1.0)) * 100.0, 2),
            }
        )

    items.sort(key=lambda x: x["yoy_pct"], reverse=True)
    avg_yoy = round(float(np.mean([i["yoy_pct"] for i in items])), 2) if items else 0.0

    # Market coordinates for Geo map on latest month
    market_pts = (
        df[df["date"] == latest_date]
        .groupby(["division", "district", "market"], as_index=False)
        .agg(
            avg_basket_item_bdt=("price_bdt", "mean"),
            latitude=("latitude", "first"),
            longitude=("longitude", "first"),
        )
        .dropna(subset=["latitude", "longitude"])
    )
    market_pts["avg_basket_item_bdt"] = np.round(market_pts["avg_basket_item_bdt"], 2)

    return {
        "division": division or "All Bangladesh",
        "latest_date": latest_date,
        "comparison_12m_date": prev_12m_date,
        "avg_basket_yoy_inflation_pct": avg_yoy,
        "items": items,
        "markets": market_pts.to_dict(orient="records"),
    }
