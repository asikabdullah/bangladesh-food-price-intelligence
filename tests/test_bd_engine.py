"""Tests for Bangladesh Food Price Intelligence Engine."""

from __future__ import annotations

from fastapi.testclient import TestClient

from app.main import app
from src.config import BD_DIVISIONS, CORE_COMMODITIES
from src.data_pipeline import build_bangladesh_datasets
from src.features import FEATURE_COLS, build_commodity_training_features
from src.intelligence import compute_basket_inflation_summary, compute_division_arbitrage_matrix


def test_bangladesh_datasets_and_features() -> None:
    panel, basket = build_bangladesh_datasets(force_rebuild=False)
    assert set(panel["division"].unique()) == set(BD_DIVISIONS.keys())
    assert set(panel["commodity"].unique()) == set(CORE_COMMODITIES)
    assert basket["commodity"].nunique() >= 10

    rice_df = panel[panel["commodity"] == "Rice (coarse)"].copy()
    feat_df, _ = build_commodity_training_features(rice_df)
    assert all(col in feat_df.columns for col in FEATURE_COLS)

    # Verify lag_1 in Dhaka matches prior month's actual price (no leakage)
    dhk_raw = rice_df[rice_df["division"] == "Dhaka"].sort_values("date").reset_index(drop=True)
    dhk_feat = feat_df[feat_df["division"] == "Dhaka"].sort_values("date").reset_index(drop=True)
    d1 = dhk_feat["date"].iloc[1]
    idx = dhk_raw[dhk_raw["date"] == d1].index[0]
    assert dhk_feat["lag_1"].iloc[1] == dhk_raw["price_bdt"].iloc[idx - 1]


def test_arbitrage_and_basket_analytics() -> None:
    panel, basket = build_bangladesh_datasets(force_rebuild=False)
    arb = compute_division_arbitrage_matrix(panel, "Rice (coarse)")
    assert arb["priciest_price_bdt"] >= arb["cheapest_price_bdt"]
    assert len(arb["divisions"]) == 8

    summary = compute_basket_inflation_summary(basket, division="Dhaka")
    assert len(summary["items"]) >= 8


def test_fastapi_endpoints() -> None:
    with TestClient(app) as client:
        h = client.get("/health")
        assert h.status_code == 200
        assert h.json()["commodities_loaded"] == len(CORE_COMMODITIES)

        fcst = client.post(
            "/forecast",
            json={
                "commodity": "Rice (coarse)",
                "division": "Sylhet",
                "horizon_months": 6,
                "model_name": "ensemble",
                "rainfall_shock_pct": 80.0,
                "fx_delta_bdt": 5.0,
                "force_eid_month": True,
            },
        )
        assert fcst.status_code == 200
        preds = fcst.json()["predictions"]
        assert len(preds) == 6
        for row in preds:
            assert row["p10"] <= row["p50"] <= row["p90"]

        intel = client.get("/intelligence?commodity=Oil%20(palm)&basket_division=Dhaka")
        assert intel.status_code == 200
        assert len(intel.json()["arbitrage_and_shocks"]["divisions"]) == 8
