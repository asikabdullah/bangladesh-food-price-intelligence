"""Pydantic schemas for Bangladesh Food Price Intelligence API."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class ForecastRequest(BaseModel):
    commodity: str = Field(default="Rice (coarse)")
    division: str = Field(default="Dhaka")
    horizon_months: int = Field(default=6, ge=1, le=12)
    model_name: Literal["ensemble", "lightgbm", "prophet"] = "ensemble"
    rainfall_shock_pct: float = Field(default=0.0, ge=-80.0, le=200.0)
    temp_delta_c: float = Field(default=0.0, ge=-5.0, le=6.0)
    fx_delta_bdt: float = Field(default=0.0, ge=-15.0, le=35.0)
    force_eid_month: bool = False
