"""End-to-end training, inference, shock monitoring, and market intelligence orchestration."""

from __future__ import annotations

import json
from datetime import datetime
from typing import Any

import joblib
import numpy as np
import pandas as pd

from src.config import ARTIFACTS_DIR, BD_DIVISIONS, CORE_COMMODITIES, HOLD_OUT_MONTHS
from src.data_pipeline import _month_holiday_features, build_bangladesh_datasets
from src.features import build_commodity_training_features
from src.forecasters import (
    LightGBMPriceForecaster,
    ProphetPriceForecaster,
    blend_forecasts,
    compute_metrics,
)
from src.intelligence import (
    compute_basket_inflation_summary,
    compute_division_arbitrage_matrix,
    compute_supply_shock_report,
)

BUNDLE_PATH = ARTIFACTS_DIR / "bd_engine_bundle.joblib"
METRICS_PATH = ARTIFACTS_DIR / "bd_metrics_summary.json"


class BangladeshPriceEngine:
    """Orchestrates Bangladesh multi-division commodity forecasting, arbitrage, and shock alerts."""

    def __init__(self) -> None:
        self.panel_df: pd.DataFrame = pd.DataFrame()
        self.basket_df: pd.DataFrame = pd.DataFrame()
        self.commodity_models: dict[str, dict[str, Any]] = {}
        self.prophet_models: dict[tuple[str, str], ProphetPriceForecaster] = {}
        self.backtests: dict[tuple[str, str], dict[str, Any]] = {}
        self.metrics_summary: dict[str, Any] = {}

    def load_or_train(self, force_retrain: bool = False) -> "BangladeshPriceEngine":
        if not force_retrain and BUNDLE_PATH.exists():
            payload = joblib.load(BUNDLE_PATH)
            self.panel_df = payload["panel_df"]
            self.basket_df = payload["basket_df"]
            self.commodity_models = payload["commodity_models"]
            self.prophet_models = payload["prophet_models"]
            self.backtests = payload["backtests"]
            self.metrics_summary = payload["metrics_summary"]
            return self
        return self.train_all()

    def train_all(self, force_rebuild_data: bool = False) -> "BangladeshPriceEngine":
        self.panel_df, self.basket_df = build_bangladesh_datasets(force_rebuild=force_rebuild_data)
        self.commodity_models = {}
        self.prophet_models = {}
        self.backtests = {}
        self.metrics_summary = {}

        for comm in CORE_COMMODITIES:
            comm_df = self.panel_df[self.panel_df["commodity"] == comm].sort_values(["division", "date"]).reset_index(drop=True)
            feat_df, origin_date = build_commodity_training_features(comm_df)

            unique_dates = sorted(feat_df["date"].unique())
            split_date = unique_dates[-HOLD_OUT_MONTHS]

            train_feat = feat_df[feat_df["date"] < split_date].reset_index(drop=True)
            test_feat = feat_df[feat_df["date"] >= split_date].reset_index(drop=True)

            lgb_eval = LightGBMPriceForecaster().fit(train_feat, train_feat["price_bdt"])
            lgb_prod = LightGBMPriceForecaster().fit(feat_df, feat_df["price_bdt"])

            self.commodity_models[comm] = {
                "lgb_prod": lgb_prod,
                "origin_date": origin_date,
                "feature_importances": lgb_prod.feature_importances(top_n=12),
                "unit": str(comm_df["unit"].iloc[0]),
            }

            div_metrics: dict[str, Any] = {}
            all_y, all_lgb, all_pro, all_ens = [], [], [], []

            for div in BD_DIVISIONS:
                div_raw = comm_df[comm_df["division"] == div].sort_values("date").reset_index(drop=True)
                div_train_raw = div_raw[div_raw["date"] < split_date].reset_index(drop=True)
                div_test_raw = div_raw[div_raw["date"] >= split_date].reset_index(drop=True)

                div_train_feat = train_feat[train_feat["division"] == div].sort_values("date")
                hist = div_train_feat["price_bdt"].astype(float).tolist()
                lgb_fcst = lgb_eval.predict_horizon(div_test_raw, hist, origin_date)

                pro_eval = ProphetPriceForecaster().fit(div_train_raw)
                pro_fcst = pro_eval.predict(div_test_raw)
                ens_fcst = blend_forecasts(lgb_fcst, pro_fcst)

                y_true = div_test_raw["price_bdt"].to_numpy(dtype=float)
                all_y.append(y_true)
                all_lgb.append(lgb_fcst["p50"].to_numpy())
                all_pro.append(pro_fcst["p50"].to_numpy())
                all_ens.append(ens_fcst["p50"].to_numpy())

                div_metrics[div] = {
                    "lightgbm": compute_metrics(y_true, lgb_fcst["p50"].to_numpy()),
                    "prophet": compute_metrics(y_true, pro_fcst["p50"].to_numpy()),
                    "ensemble": compute_metrics(y_true, ens_fcst["p50"].to_numpy()),
                }

                self.backtests[(comm, div)] = {
                    "dates": div_test_raw["date"].tolist(),
                    "actual": y_true.tolist(),
                    "lightgbm": lgb_fcst["p50"].tolist(),
                    "prophet": pro_fcst["p50"].tolist(),
                    "ensemble": ens_fcst["p50"].tolist(),
                    "metrics": div_metrics[div],
                }

                self.prophet_models[(comm, div)] = ProphetPriceForecaster().fit(div_raw)

            self.metrics_summary[comm] = {
                "unit": str(comm_df["unit"].iloc[0]),
                "holdout_months": HOLD_OUT_MONTHS,
                "overall": {
                    "lightgbm": compute_metrics(np.concatenate(all_y), np.concatenate(all_lgb)),
                    "prophet": compute_metrics(np.concatenate(all_y), np.concatenate(all_pro)),
                    "ensemble": compute_metrics(np.concatenate(all_y), np.concatenate(all_ens)),
                },
                "by_division": div_metrics,
                "feature_importances": self.commodity_models[comm]["feature_importances"],
            }

        joblib.dump(
            {
                "panel_df": self.panel_df,
                "basket_df": self.basket_df,
                "commodity_models": self.commodity_models,
                "prophet_models": self.prophet_models,
                "backtests": self.backtests,
                "metrics_summary": self.metrics_summary,
            },
            BUNDLE_PATH,
        )
        METRICS_PATH.write_text(json.dumps(self.metrics_summary, indent=2), encoding="utf-8")
        return self

    def metadata(self) -> dict[str, Any]:
        return {
            "commodities": CORE_COMMODITIES,
            "divisions": [
                {"division": d, **meta} for d, meta in BD_DIVISIONS.items()
            ],
            "date_min": str(self.panel_df["date"].min()),
            "date_max": str(self.panel_df["date"].max()),
            "total_panel_rows": int(len(self.panel_df)),
            "total_basket_markets": int(self.basket_df["market"].nunique()),
        }

    def forecast(
        self,
        commodity: str,
        division: str,
        horizon_months: int = 6,
        model_name: str = "ensemble",
        rainfall_shock_pct: float = 0.0,
        temp_delta_c: float = 0.0,
        fx_delta_bdt: float = 0.0,
        force_eid_month: bool = False,
    ) -> dict[str, Any]:
        if commodity not in self.commodity_models:
            raise KeyError(f"Unknown commodity: {commodity}")
        if division not in BD_DIVISIONS:
            raise KeyError(f"Unknown division: {division}")

        sub = (
            self.panel_df[(self.panel_df["commodity"] == commodity) & (self.panel_df["division"] == division)]
            .sort_values("date")
            .reset_index(drop=True)
        )
        last_dt = datetime.strptime(str(sub["date"].iloc[-1]), "%Y-%m-%d")

        # Monthly seasonal climatology from historical division weather
        sub_m = sub.copy()
        sub_m["m_num"] = pd.to_datetime(sub_m["date"]).dt.month
        clim = sub_m.groupby("m_num")[["temp_c", "rainfall_mm", "heavy_rain_days"]].mean()
        latest_fx = float(sub["implied_fx_bdt_usd"].iloc[-1])

        future_dates = pd.date_range(last_dt, periods=horizon_months + 1, freq="MS")[1:] + pd.Timedelta(days=14)
        future_strs = future_dates.strftime("%Y-%m-%d")
        hol_df = _month_holiday_features(pd.Series(future_strs))

        rows = []
        for idx, dt in enumerate(future_dates):
            m = dt.month
            base_temp = float(clim.loc[m, "temp_c"]) if m in clim.index else 26.0
            base_rain = float(clim.loc[m, "rainfall_mm"]) if m in clim.index else 150.0
            base_heavy = float(clim.loc[m, "heavy_rain_days"]) if m in clim.index else 2.0

            rain = max(base_rain * (1.0 + rainfall_shock_pct / 100.0), 0.0)
            heavy = max(int(round(base_heavy * (1.0 + max(rainfall_shock_pct, 0.0) / 100.0))), 0)
            rows.append(
                {
                    "date": dt.strftime("%Y-%m-%d"),
                    "division": division,
                    "temp_c": round(base_temp + temp_delta_c, 2),
                    "rainfall_mm": round(rain, 1),
                    "heavy_rain_days": heavy,
                    "bd_holiday_count": int(hol_df.iloc[idx]["bd_holiday_count"]),
                    "is_eid_month": int(force_eid_month or hol_df.iloc[idx]["is_eid_month"]),
                    "implied_fx_bdt_usd": round(max(latest_fx + fx_delta_bdt, 75.0), 2),
                }
            )
        future_exog = pd.DataFrame(rows)

        c_art = self.commodity_models[commodity]
        hist_prices = sub["price_bdt"].astype(float).tolist()
        lgb_fcst = c_art["lgb_prod"].predict_horizon(future_exog, hist_prices, c_art["origin_date"])
        pro_fcst = self.prophet_models[(commodity, division)].predict(future_exog)
        ens_fcst = blend_forecasts(lgb_fcst, pro_fcst)

        key = model_name.lower()
        if key == "lightgbm":
            selected = lgb_fcst
        elif key == "prophet":
            selected = pro_fcst
        else:
            key = "ensemble"
            selected = ens_fcst

        merged = future_exog.merge(selected, on="date")
        merged["lgb_p50"] = lgb_fcst["p50"]
        merged["prophet_p50"] = pro_fcst["p50"]

        current_price = float(sub["price_bdt"].iloc[-1])
        end_price = float(merged["p50"].iloc[-1])
        expected_change_pct = ((end_price - current_price) / max(current_price, 1.0)) * 100.0

        recent_hist = sub.tail(24)[["date", "price_bdt", "temp_c", "rainfall_mm", "is_eid_month"]]

        return {
            "commodity": commodity,
            "unit": c_art["unit"],
            "division": division,
            "division_bn": BD_DIVISIONS[division]["bn"],
            "model_used": key,
            "horizon_months": horizon_months,
            "current_price_bdt": round(current_price, 2),
            "projected_end_price_bdt": round(end_price, 2),
            "projected_change_pct": round(expected_change_pct, 2),
            "predictions": merged.to_dict(orient="records"),
            "recent_history": recent_hist.to_dict(orient="records"),
        }

    def market_intelligence(self, commodity: str, basket_division: str = "All Bangladesh") -> dict[str, Any]:
        return {
            "arbitrage_and_shocks": compute_division_arbitrage_matrix(self.panel_df, commodity),
            "basket_inflation": compute_basket_inflation_summary(self.basket_df, division=basket_division),
        }
