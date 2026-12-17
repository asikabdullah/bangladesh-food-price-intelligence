"""Configuration, Bangladesh division coordinates, and core commodity metadata."""

from __future__ import annotations

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
RAW_DIR = DATA_DIR / "raw"
ARTIFACTS_DIR = BASE_DIR / "artifacts"

DATA_DIR.mkdir(parents=True, exist_ok=True)
RAW_DIR.mkdir(parents=True, exist_ok=True)
ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

# 8 Administrative Divisions of Bangladesh (matching WFP admin1 names)
BD_DIVISIONS: dict[str, dict[str, float | str]] = {
    "Dhaka": {"lat": 23.8103, "lon": 90.4125, "bn": "ঢাকা"},
    "Chittagong": {"lat": 22.3569, "lon": 91.7832, "bn": "চট্টগ্রাম"},
    "Rajshahi": {"lat": 24.3745, "lon": 88.6042, "bn": "রাজশাহী"},
    "Khulna": {"lat": 22.8456, "lon": 89.5403, "bn": "খুলনা"},
    "Sylhet": {"lat": 24.8949, "lon": 91.8687, "bn": "সিলেট"},
    "Rangpur": {"lat": 25.7439, "lon": 89.2752, "bn": "রংপুর"},
    "Barisal": {"lat": 22.7010, "lon": 90.3535, "bn": "বরিশাল"},
    "Mymensingh": {"lat": 24.7471, "lon": 90.4203, "bn": "ময়মনসিংহ"},
}

CORE_COMMODITIES = [
    "Rice (coarse)",
    "Wheat flour",
    "Lentils (masur)",
    "Oil (palm)",
]

BASKET_COMMODITIES = [
    "Rice (coarse)",
    "Wheat flour",
    "Lentils (masur)",
    "Oil (palm)",
    "Oil (soybean, fortified)",
    "Potatoes (Holland, white)",
    "Onions (imported, China)",
    "Sugar",
    "Eggs (brown)",
    "Meat (chicken, broiler)",
    "Chili (green)",
]

WFP_PRICES_URL = (
    "https://data.humdata.org/dataset/c76eabb7-fdb5-43b7-a5c4-09091bb8acde/"
    "resource/966ab7ac-56d6-4dac-8eba-dfe815d59a52/download/wfp_food_prices_bgd.csv"
)
WFP_MARKETS_URL = (
    "https://data.humdata.org/dataset/c76eabb7-fdb5-43b7-a5c4-09091bb8acde/"
    "resource/60852e15-3e4c-43eb-abf0-650e83c8eb91/download/wfp_markets_bgd.csv"
)

HOLD_OUT_MONTHS = 6
