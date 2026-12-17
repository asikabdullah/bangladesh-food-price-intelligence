"""LightGBM multi-quantile and Prophet forecasters for Bangladesh commodity prices."""

from __future__ import annotations

import logging

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

from src.features import EXOG_COLS, FEATURE_COLS, build_single_month_features

logger = logging.getLogger(__name__)


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """Compute MAE (BDT), RMSE (BDT), MAPE (%), and WAPE (%)."""
    yt = np.asarray(y_true, dtype=float)
    yp = np.asarray(y_pred, dtype=float)
    abs_err = np.abs(yt - yp)
    mae = float(np.mean(abs_err))
    rmse = float(np.sqrt(np.mean((yt - yp) ** 2)))
    mask = np.abs(yt) > 0
    mape = float(np.mean(abs_err[mask] / np.abs(yt[mask])) * 100.0) if np.any(mask) else 0.0
    denom = float(np.sum(np.abs(yt)))
    wape = float((np.sum(abs_err) / denom) * 100.0) if denom > 1e-6 else 0.0
    return {
        "mae_bdt": round(mae, 2),
        "rmse_bdt": round(rmse, 2),
        "mape_pct": round(mape, 2),
        "wape_pct": round(wape, 2),
    }


class LightGBMPriceForecaster:
    """Pooled multi-division LightGBM quantile forecaster (P10, P50, P90)."""

    def __init__(self, random_state: int = 42) -> None:
        self.random_state = random_state
        self.models: dict[str, lgb.LGBMRegressor] = {}

    def fit(self, X: pd.DataFrame, y: pd.Series) -> "LightGBMPriceForecaster":
        params = {
            "n_estimators": 240,
            "learning_rate": 0.04,
            "num_leaves": 20,
            "min_child_samples": 10,
            "subsample": 0.85,
            "colsample_bytree": 0.85,
            "random_state": self.random_state,
            "verbose": -1,
            "n_jobs": 1,
        }
        self.models["p50"] = lgb.LGBMRegressor(objective="regression", **params)
        self.models["p10"] = lgb.LGBMRegressor(objective="quantile", alpha=0.10, **params)
        self.models["p90"] = lgb.LGBMRegressor(objective="quantile", alpha=0.90, **params)
        for model in self.models.values():
            model.fit(X[FEATURE_COLS], y)
        return self

    def predict_horizon(
        self,
        future_exog: pd.DataFrame,
        price_history: list[float],
        origin_date: pd.Timestamp,
    ) -> pd.DataFrame:
        """Recursively predict monthly prices for one division."""
        hist = list(map(float, price_history))
        rows = []
        for _, row in future_exog.iterrows():
            X_step = build_single_month_features(row.to_dict(), hist, origin_date)
            p50 = max(float(self.models["p50"].predict(X_step)[0]), 1.0)
            p10 = max(min(float(self.models["p10"].predict(X_step)[0]), p50), 1.0)
            p90 = max(float(self.models["p90"].predict(X_step)[0]), p50)
            hist.append(p50)
            rows.append(
                {
                    "date": str(row["date"]),
                    "p10": round(p10, 2),
                    "p50": round(p50, 2),
                    "p90": round(p90, 2),
                }
            )
        return pd.DataFrame(rows)

    def feature_importances(self, top_n: int = 12) -> list[dict[str, float | str]]:
        raw = np.asarray(self.models["p50"].feature_importances_, dtype=float)
        total = float(np.sum(raw)) or 1.0
        pairs = sorted(zip(FEATURE_COLS, raw / total), key=lambda item: item[1], reverse=True)
        return [{"feature": name, "importance": round(float(score), 4)} for name, score in pairs[:top_n]]


class ProphetPriceForecaster:
    """Division-commodity Prophet forecaster with Bangladesh weather, Eid, and FX regressors."""

    def __init__(self) -> None:
        self.model = None
        self.backend = "prophet"
        self._fallback: Ridge | None = None
        self._origin: pd.Timestamp | None = None

    def fit(self, train_df: pd.DataFrame) -> "ProphetPriceForecaster":
        df = train_df.sort_values("date").reset_index(drop=True).copy()
        p_df = pd.DataFrame({"ds": pd.to_datetime(df["date"]), "y": df["price_bdt"].astype(float)})
        for col in EXOG_COLS:
            p_df[col] = df[col].astype(float)

        try:
            from prophet import Prophet

            m = Prophet(
                yearly_seasonality=True,
                weekly_seasonality=False,
                daily_seasonality=False,
                changepoint_prior_scale=0.12,
                seasonality_mode="multiplicative",
                interval_width=0.80,
            )
            for col in EXOG_COLS:
                m.add_regressor(col)
            m.fit(p_df)
            self.model = m
            self.backend = "prophet"
        except Exception as exc:  # pragma: no cover
            logger.warning("Prophet fallback: %s", exc)
            self.backend = "ridge_fallback"
            self._origin = p_df["ds"].iloc[0]
            X_fb = self._fallback_matrix(df)
            self._fallback = Ridge(alpha=1.0).fit(X_fb, df["price_bdt"].astype(float))
        return self

    def _fallback_matrix(self, df: pd.DataFrame) -> np.ndarray:
        dts = pd.to_datetime(df["date"])
        origin = self._origin or dts.iloc[0]
        t_months = ((dts.dt.year - origin.year) * 12 + (dts.dt.month - origin.month)).to_numpy(dtype=float)
        m = dts.dt.month.to_numpy(dtype=float)
        cols = [t_months, np.sin(2.0 * np.pi * m / 12.0), np.cos(2.0 * np.pi * m / 12.0)]
        for col in EXOG_COLS:
            cols.append(df[col].to_numpy(dtype=float))
        return np.column_stack(cols)

    def predict(self, future_df: pd.DataFrame) -> pd.DataFrame:
        if self.backend == "prophet" and self.model is not None:
            fut = pd.DataFrame({"ds": pd.to_datetime(future_df["date"])})
            for col in EXOG_COLS:
                fut[col] = future_df[col].astype(float).to_numpy()
            fcst = self.model.predict(fut)
            p50 = np.maximum(fcst["yhat"].to_numpy(), 1.0)
            p10 = np.maximum(np.minimum(fcst["yhat_lower"].to_numpy(), p50), 1.0)
            p90 = np.maximum(np.maximum(fcst["yhat_upper"].to_numpy(), p50), 1.0)
        else:
            assert self._fallback is not None
            p50 = np.maximum(self._fallback.predict(self._fallback_matrix(future_df)), 1.0)
            p10 = np.maximum(p50 * 0.90, 1.0)
            p90 = p50 * 1.10

        return pd.DataFrame(
            {
                "date": future_df["date"].astype(str).to_numpy(),
                "p10": np.round(p10, 2),
                "p50": np.round(p50, 2),
                "p90": np.round(p90, 2),
            }
        )


def blend_forecasts(lgb_df: pd.DataFrame, prophet_df: pd.DataFrame, lgb_weight: float = 0.60) -> pd.DataFrame:
    w_l = float(np.clip(lgb_weight, 0.0, 1.0))
    w_p = 1.0 - w_l
    p50 = w_l * lgb_df["p50"].to_numpy() + w_p * prophet_df["p50"].to_numpy()
    p10 = w_l * lgb_df["p10"].to_numpy() + w_p * prophet_df["p10"].to_numpy()
    p90 = w_l * lgb_df["p90"].to_numpy() + w_p * prophet_df["p90"].to_numpy()
    p10 = np.maximum(np.minimum(p10, p50), 1.0)
    p90 = np.maximum(p90, p50)
    return pd.DataFrame(
        {
            "date": lgb_df["date"].astype(str).to_numpy(),
            "p10": np.round(p10, 2),
            "p50": np.round(p50, 2),
            "p90": np.round(p90, 2),
        }
    )
