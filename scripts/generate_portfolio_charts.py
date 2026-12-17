"""Generate high-resolution Bangladesh Food Price Intelligence charts for README.md."""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.pipeline import BangladeshPriceEngine  # noqa: E402

ASSETS_DIR = ROOT_DIR / "assets"
ASSETS_DIR.mkdir(parents=True, exist_ok=True)


def main() -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": "#0e1117",
            "axes.facecolor": "#161b22",
            "axes.edgecolor": "#30363d",
            "axes.labelcolor": "#e6edf3",
            "text.color": "#e6edf3",
            "xtick.color": "#8b949e",
            "ytick.color": "#8b949e",
            "grid.color": "#21262d",
            "font.size": 10,
        }
    )

    eng = BangladeshPriceEngine().load_or_train()

    # 1. Dhaka Rice Forecast: Baseline vs Climate/FX Shock Scenario
    base_fcst = eng.forecast(commodity="Rice (coarse)", division="Dhaka", horizon_months=6, model_name="ensemble")
    shock_fcst = eng.forecast(
        commodity="Rice (coarse)",
        division="Dhaka",
        horizon_months=6,
        model_name="ensemble",
        rainfall_shock_pct=80.0,
        fx_delta_bdt=12.0,
        force_eid_month=True,
    )
    hist_df = pd.DataFrame(base_fcst["recent_history"])
    pred_base = pd.DataFrame(base_fcst["predictions"])
    pred_shock = pd.DataFrame(shock_fcst["predictions"])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5.5), dpi=220)

    x_h = np.arange(len(hist_df))
    x_p = np.arange(len(hist_df), len(hist_df) + len(pred_base))
    ax1.plot(x_h, hist_df["price_bdt"], color="#00a86b", lw=2.3, label="Historical WFP Retail (BDT/kg)")
    ax1.fill_between(x_p, pred_base["p10"], pred_base["p90"], color="#58a6ff", alpha=0.20, label="Baseline P10–P90")
    ax1.plot(x_p, pred_base["p50"], color="#58a6ff", lw=2.5, marker="o", ms=5, label="Baseline Ensemble P50")
    ax1.plot(x_p, pred_shock["p50"], color="#f42a41", lw=2.2, ls="--", marker="^", ms=5, label="Shock (+80% Rain, +12 BDT FX, Eid)")
    ax1.axvline(len(hist_df) - 0.5, color="#8b949e", ls="--", lw=1)

    all_d = list(hist_df["date"]) + list(pred_base["date"])
    t_idx = np.linspace(0, len(all_d) - 1, 7, dtype=int)
    ax1.set_xticks(t_idx)
    ax1.set_xticklabels([all_d[i][:7] for i in t_idx], rotation=20)
    ax1.set_title("Dhaka Rice (Coarse) — 6-Month Forecast & Shock Simulation", fontweight="bold", pad=10)
    ax1.set_ylabel("Retail Price (BDT / kg)")
    ax1.grid(True, alpha=0.5)
    ax1.legend(loc="upper left", frameon=True, facecolor="#0e1117", edgecolor="#30363d", fontsize=8.5)

    # 2. Holdout Accuracy Comparison (WAPE %) across all 4 staples
    comms = list(eng.metrics_summary.keys())
    lgb_wape = [eng.metrics_summary[c]["overall"]["lightgbm"]["wape_pct"] for c in comms]
    pro_wape = [eng.metrics_summary[c]["overall"]["prophet"]["wape_pct"] for c in comms]
    ens_wape = [eng.metrics_summary[c]["overall"]["ensemble"]["wape_pct"] for c in comms]

    x = np.arange(len(comms))
    w = 0.25
    ax2.bar(x - w, lgb_wape, width=w, color="#58a6ff", label="LightGBM")
    ax2.bar(x, pro_wape, width=w, color="#bc8cff", label="Prophet")
    ax2.bar(x + w, ens_wape, width=w, color="#00a86b", label="Ensemble")
    ax2.set_xticks(x)
    ax2.set_xticklabels(comms, rotation=12)
    ax2.set_ylabel("6-Month Holdout WAPE (%) — Lower is Better")
    ax2.set_title("Model Benchmark Across 8 Bangladesh Divisions", fontweight="bold", pad=10)
    ax2.grid(True, axis="y", alpha=0.5)
    ax2.legend(loc="upper right", frameon=True, facecolor="#0e1117", edgecolor="#30363d", fontsize=9)

    fig.tight_layout(pad=2.0)
    fig.savefig(ASSETS_DIR / "bd_forecast_and_benchmark.png", dpi=220, bbox_inches="tight")
    plt.close(fig)

    # 3. Division Spread & 11-Item Essential Food Basket YoY Inflation
    intel = eng.market_intelligence("Rice (coarse)", "All Bangladesh")
    div_df = pd.DataFrame(intel["arbitrage_and_shocks"]["divisions"]).sort_values("current_price_bdt")
    basket_df = pd.DataFrame(intel["basket_inflation"]["items"]).sort_values("yoy_pct")

    fig2, (ax3, ax4) = plt.subplots(1, 2, figsize=(15, 5.5), dpi=220)
    div_colors = [
        "#f42a41" if s == "SHOCK_ALERT" else "#d29922" if s == "ELEVATED" else "#00a86b"
        for s in div_df["status"]
    ]
    ax3.barh(div_df["division"], div_df["current_price_bdt"], color=div_colors)
    for idx, (_, row) in enumerate(div_df.iterrows()):
        ax3.text(row["current_price_bdt"] + 0.4, idx, f"BDT {row['current_price_bdt']:.1f} ({row['mom_pct']:+.1f}% MoM)", va="center", fontsize=8.5)
    ax3.set_xlim(0, div_df["current_price_bdt"].max() * 1.32)
    ax3.set_xlabel("Latest Retail Price (BDT / kg)")
    ax3.set_title(f"Rice (Coarse) Across 8 BD Divisions ({intel['arbitrage_and_shocks']['latest_date']})", fontweight="bold", pad=10)
    ax3.grid(True, axis="x", alpha=0.5)

    inf_colors = ["#f42a41" if v > 8 else "#d29922" if v > 0 else "#00a86b" for v in basket_df["yoy_pct"]]
    ax4.barh(basket_df["commodity"], basket_df["yoy_pct"], color=inf_colors)
    ax4.axvline(0, color="#8b949e", lw=1)
    ax4.set_xlabel("Year-over-Year Price Change (%)")
    ax4.set_title(
        f"11-Item Essential Food Inflation ({intel['basket_inflation']['latest_date']})",
        fontweight="bold",
        pad=10,
    )
    ax4.grid(True, axis="x", alpha=0.5)

    fig2.tight_layout(pad=2.0)
    fig2.savefig(ASSETS_DIR / "bd_divisions_and_inflation.png", dpi=220, bbox_inches="tight")
    plt.close(fig2)
    print("Generated charts in", ASSETS_DIR)


if __name__ == "__main__":
    main()
