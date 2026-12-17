"""FastAPI service for Bangladesh Essential Commodity Price Forecasting & Shock Intelligence."""

from __future__ import annotations

from contextlib import asynccontextmanager
from threading import Lock
from typing import Any

from fastapi import FastAPI, HTTPException

from app.schemas import ForecastRequest
from src.config import BD_DIVISIONS, CORE_COMMODITIES
from src.pipeline import BangladeshPriceEngine

_engine = BangladeshPriceEngine()
_lock = Lock()


def get_engine() -> BangladeshPriceEngine:
    if not _engine.commodity_models:
        with _lock:
            if not _engine.commodity_models:
                _engine.load_or_train()
    return _engine


@asynccontextmanager
async def lifespan(_: FastAPI):
    get_engine()
    yield


app = FastAPI(
    title="Bangladesh Food Price & Supply Shock Intelligence API",
    description=(
        "Multi-division essential commodity price forecasting (LightGBM + Prophet), "
        "monsoon/Eid/FX shock simulation, inter-division price spread analytics, and 11-item inflation tracking."
    ),
    version="1.0.0",
    lifespan=lifespan,
)


def _validate(commodity: str, division: str | None = None) -> None:
    if commodity not in CORE_COMMODITIES:
        raise HTTPException(status_code=404, detail=f"Unknown commodity '{commodity}'. Valid: {CORE_COMMODITIES}")
    if division is not None and division not in BD_DIVISIONS:
        raise HTTPException(status_code=404, detail=f"Unknown division '{division}'. Valid: {list(BD_DIVISIONS)}")


@app.get("/health")
def health() -> dict[str, Any]:
    eng = get_engine()
    return {
        "status": "ok",
        "commodities_loaded": len(eng.commodity_models),
        "divisions": len(BD_DIVISIONS),
        "latest_month": str(eng.panel_df["date"].max()),
    }


@app.get("/metadata")
def metadata() -> dict[str, Any]:
    return get_engine().metadata()


@app.get("/metrics")
def metrics() -> dict[str, Any]:
    return get_engine().metrics_summary


@app.get("/backtest")
def backtest(commodity: str = "Rice (coarse)", division: str = "Dhaka") -> dict[str, Any]:
    _validate(commodity, division)
    eng = get_engine()
    return {
        "commodity": commodity,
        "division": division,
        **eng.backtests[(commodity, division)],
    }


@app.post("/forecast")
def forecast(req: ForecastRequest) -> dict[str, Any]:
    _validate(req.commodity, req.division)
    return get_engine().forecast(
        commodity=req.commodity,
        division=req.division,
        horizon_months=req.horizon_months,
        model_name=req.model_name,
        rainfall_shock_pct=req.rainfall_shock_pct,
        temp_delta_c=req.temp_delta_c,
        fx_delta_bdt=req.fx_delta_bdt,
        force_eid_month=req.force_eid_month,
    )


@app.get("/intelligence")
def intelligence(commodity: str = "Rice (coarse)", basket_division: str = "All Bangladesh") -> dict[str, Any]:
    _validate(commodity)
    return get_engine().market_intelligence(commodity=commodity, basket_division=basket_division)


@app.post("/retrain")
def retrain() -> dict[str, Any]:
    with _lock:
        _engine.train_all(force_rebuild_data=False)
    return {"status": "retrained", "metrics_summary": _engine.metrics_summary}
