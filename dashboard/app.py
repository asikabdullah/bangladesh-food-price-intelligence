"""Interactive Streamlit & Plotly dashboard for Bangladesh Food Price Intelligence."""

from __future__ import annotations

import os
import sys
from pathlib import Path

import httpx
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.pipeline import BangladeshPriceEngine  # noqa: E402

API_URL = os.getenv("BD_API_URL", "http://127.0.0.1:8002")

st.set_page_config(
    page_title="Bangladesh Food Price & Supply Shock Intelligence",
    page_icon="🇧🇩",
    layout="wide",
)


@st.cache_resource
def get_local_engine() -> BangladeshPriceEngine:
    return BangladeshPriceEngine().load_or_train()


def api_available(url: str) -> bool:
    try:
        return httpx.get(f"{url}/health", timeout=1.5).status_code == 200
    except Exception:
        return False


def call_backend(use_api: bool, method: str, path: str, payload: dict | None = None, local_fn=None):
    if use_api:
        with httpx.Client(timeout=30.0) as client:
            resp = client.get(f"{API_URL}{path}") if method == "GET" else client.post(f"{API_URL}{path}", json=payload or {})
            resp.raise_for_status()
            return resp.json()
    return local_fn()


use_api = api_available(API_URL)
local_engine = None if use_api else get_local_engine()

st.title("Bangladesh Essential Food Price & Supply Shock Intelligence")
st.caption(
    "Real-data forecasting & market surveillance powered by WFP/HDX Bangladesh Retail Prices (2016–2026), "
    "Open-Meteo Division Weather, and Bangladesh Holiday/Eid Calendars."
)

meta = call_backend(use_api, "GET", "/metadata", local_fn=lambda: local_engine.metadata())
divisions = [d["division"] for d in meta["divisions"]]
div_bn_map = {d["division"]: d["bn"] for d in meta["divisions"]}
commodities = meta["commodities"]

with st.sidebar:
    st.header("Bangladesh Market Selector")
    if use_api:
        st.success(f"Connected to FastAPI ({API_URL})")
    else:
        st.info("Running in Local Engine mode")

    selected_commodity = st.selectbox("Staple Commodity", commodities, index=0)
    selected_division = st.selectbox(
        "Division (বিভাগ)",
        divisions,
        format_func=lambda d: f"{d} ({div_bn_map[d]})",
        index=0,
    )
    st.caption(f"Coverage: `{meta['date_min']}` → `{meta['date_max']}`")
    st.caption(f"Markets Tracked: `{meta['total_basket_markets']}` bazaars across 8 divisions")

    if st.button("Retrain Models", width="stretch"):
        with st.spinner("Retraining LightGBM & Prophet across 8 divisions..."):
            call_backend(use_api, "POST", "/retrain", local_fn=lambda: local_engine.train_all())
        st.success("All models retrained!")
        st.rerun()

tab1, tab2, tab3, tab4 = st.tabs(
    [
        "1. Price Forecast & Climate/FX Shocks",
        "2. Division Map & Supply Shock Alerts",
        "3. 11-Item Inflation Basket",
        "4. Model Accuracy & Drivers",
    ]
)

# ------------------------------------------------------------------
# TAB 1: Price Forecast & Shock Simulator
# ------------------------------------------------------------------
with tab1:
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        model_name = st.selectbox("Model", ["ensemble", "lightgbm", "prophet"], index=0)
        horizon_months = st.slider("Forecast Horizon (months)", min_value=1, max_value=12, value=6)
    with c2:
        rainfall_shock = st.slider("Monsoon / Flood Rainfall Shock (%)", min_value=-60.0, max_value=150.0, value=0.0, step=10.0)
    with c3:
        temp_delta = st.slider("Temperature Anomaly (°C)", min_value=-3.0, max_value=4.0, value=0.0, step=0.5)
    with c4:
        fx_delta = st.slider("USD/BDT FX Shift (৳)", min_value=-10.0, max_value=25.0, value=0.0, step=1.0)
        force_eid = st.checkbox("Force Eid / Ramadan Window", value=False)

    fcst_payload = {
        "commodity": selected_commodity,
        "division": selected_division,
        "horizon_months": horizon_months,
        "model_name": model_name,
        "rainfall_shock_pct": rainfall_shock,
        "temp_delta_c": temp_delta,
        "fx_delta_bdt": fx_delta,
        "force_eid_month": force_eid,
    }
    fcst = call_backend(
        use_api,
        "POST",
        "/forecast",
        payload=fcst_payload,
        local_fn=lambda: local_engine.forecast(**fcst_payload),
    )

    k1, k2, k3 = st.columns(3)
    k1.metric(
        f"Latest Price ({selected_division})",
        f"৳{fcst['current_price_bdt']:.2f} / {fcst['unit']}",
    )
    k2.metric(
        f"Projected Price (+{horizon_months}m)",
        f"৳{fcst['projected_end_price_bdt']:.2f} / {fcst['unit']}",
        f"{fcst['projected_change_pct']:+.2f}%",
        delta_color="inverse",
    )
    k3.metric("Active Forecast Model", fcst["model_used"].upper())

    hist_df = pd.DataFrame(fcst["recent_history"])
    pred_df = pd.DataFrame(fcst["predictions"])

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=hist_df["date"], y=hist_df["price_bdt"], name="Historical Retail (৳)", mode="lines+markers", line=dict(color="#006a4e", width=2.5)))
    fig.add_trace(
        go.Scatter(
            x=pd.concat([pred_df["date"], pred_df["date"][::-1]]),
            y=pd.concat([pred_df["p90"], pred_df["p10"][::-1]]),
            fill="toself",
            fillcolor="rgba(244, 42, 65, 0.16)",
            line=dict(color="rgba(255,255,255,0)"),
            name="P10–P90 Interval",
        )
    )
    fig.add_trace(go.Scatter(x=pred_df["date"], y=pred_df["p50"], name=f"Forecast P50 ({model_name})", mode="lines+markers", line=dict(color="#f42a41", width=3)))
    fig.add_trace(go.Scatter(x=pred_df["date"], y=pred_df["lgb_p50"], name="LightGBM P50", line=dict(color="#1f77b4", width=1.5, dash="dot")))
    fig.add_trace(go.Scatter(x=pred_df["date"], y=pred_df["prophet_p50"], name="Prophet P50", line=dict(color="#9467bd", width=1.5, dash="dash")))
    fig.update_layout(
        title=f"{selected_commodity} — {selected_division} ({fcst['division_bn']}) Monthly Forecast (BDT/{fcst['unit']})",
        xaxis_title="Month",
        yaxis_title=f"Retail Price (BDT / {fcst['unit']})",
        hovermode="x unified",
        height=430,
    )
    st.plotly_chart(fig, width="stretch")

    with st.expander("View Monthly Forecast & Simulated Weather/FX Table"):
        st.dataframe(pred_df, width="stretch", hide_index=True)

# ------------------------------------------------------------------
# TAB 2: Bangladesh Division Map & Supply Shock Alerts
# ------------------------------------------------------------------
with tab2:
    intel = call_backend(
        use_api,
        "GET",
        f"/intelligence?commodity={selected_commodity}&basket_division=All Bangladesh",
        local_fn=lambda: local_engine.market_intelligence(selected_commodity, "All Bangladesh"),
    )
    arb = intel["arbitrage_and_shocks"]
    div_df = pd.DataFrame(arb["divisions"])

    a1, a2, a3, a4 = st.columns(4)
    a1.metric("National Avg Price", f"৳{arb['national_avg_bdt']:.2f}")
    a2.metric("Lowest Division", f"{arb['cheapest_division']}", f"৳{arb['cheapest_price_bdt']:.2f}")
    a3.metric("Highest Division", f"{arb['priciest_division']}", f"৳{arb['priciest_price_bdt']:.2f}")
    a4.metric("Inter-Division Spread", f"৳{arb['inter_division_spread_bdt']:.2f}", f"{arb['inter_division_spread_pct']:.1f}% spread")

    col_map, col_bar = st.columns([1.2, 1])
    with col_map:
        color_map = {"SHOCK_ALERT": "#d62728", "ELEVATED": "#ff7f0e", "STABLE": "#006a4e"}
        map_fig = go.Figure(
            go.Scattermap(
                lat=div_df["lat"],
                lon=div_df["lon"],
                mode="markers+text",
                marker=dict(
                    size=18,
                    color=[color_map.get(s, "#006a4e") for s in div_df["status"]],
                ),
                text=[f"{r['division']} ৳{r['current_price_bdt']}" for _, r in div_df.iterrows()],
                textposition="top center",
                hovertext=[
                    f"{r['division']} ({r['division_bn']})<br>Price: ৳{r['current_price_bdt']}<br>"
                    f"MoM: {r['mom_pct']:+.1f}% | YoY: {r['yoy_pct']:+.1f}%<br>Status: {r['status']}"
                    for _, r in div_df.iterrows()
                ],
                hoverinfo="text",
            )
        )
        map_fig.update_layout(
            map=dict(style="open-street-map", center=dict(lat=23.75, lon=90.35), zoom=5.6),
            margin=dict(l=0, r=0, t=35, b=0),
            title=f"Bangladesh Division Price & Shock Map ({selected_commodity})",
            height=430,
        )
        st.plotly_chart(map_fig, width="stretch")

    with col_bar:
        bar_fig = go.Figure(
            go.Bar(
                x=div_df["current_price_bdt"],
                y=div_df["division"],
                orientation="h",
                marker_color=[color_map.get(s, "#006a4e") for s in div_df["status"]],
                text=[f"৳{p:.1f} ({m:+.1f}% MoM)" for p, m in zip(div_df["current_price_bdt"], div_df["mom_pct"])],
                textposition="auto",
            )
        )
        bar_fig.update_layout(title="Division Price Ranking (Latest Month)", xaxis_title="Retail Price (BDT)", height=430)
        st.plotly_chart(bar_fig, width="stretch")

    st.subheader("Division Supply Shock Diagnostics")
    st.dataframe(
        div_df[["division", "division_bn", "current_price_bdt", "mom_pct", "yoy_pct", "zscore_12m", "rainfall_mm", "temp_c", "status"]],
        width="stretch",
        hide_index=True,
    )

# ------------------------------------------------------------------
# TAB 3: 11-Item Essential Food Inflation Basket
# ------------------------------------------------------------------
with tab3:
    basket_div = st.selectbox("Filter Basket by Division", ["All Bangladesh", *divisions], index=0)
    b_intel = call_backend(
        use_api,
        "GET",
        f"/intelligence?commodity={selected_commodity}&basket_division={basket_div}",
        local_fn=lambda: local_engine.market_intelligence(selected_commodity, basket_div),
    )
    basket = b_intel["basket_inflation"]
    items_df = pd.DataFrame(basket["items"])

    bk1, bk2, bk3 = st.columns(3)
    bk1.metric("Basket Snapshot Date", basket["latest_date"])
    bk2.metric("12M Comparison Anchor", basket["comparison_12m_date"])
    bk3.metric("Avg 11-Item YoY Inflation", f"{basket['avg_basket_yoy_inflation_pct']:+.2f}%")

    if not items_df.empty:
        inf_colors = ["#d62728" if v > 8 else "#ff7f0e" if v > 0 else "#006a4e" for v in items_df["yoy_pct"]]
        inf_fig = go.Figure(
            go.Bar(
                x=items_df["yoy_pct"],
                y=items_df["commodity"],
                orientation="h",
                marker_color=inf_colors,
                text=[f"{v:+.1f}% (৳{p:.1f})" for v, p in zip(items_df["yoy_pct"], items_df["current_bdt"])],
                textposition="auto",
            )
        )
        inf_fig.update_layout(title=f"Year-over-Year Price Change (%) — {basket_div}", xaxis_title="YoY Change (%)", height=420)
        st.plotly_chart(inf_fig, width="stretch")
        st.dataframe(items_df, width="stretch", hide_index=True)

# ------------------------------------------------------------------
# TAB 4: Model Accuracy & Feature Drivers
# ------------------------------------------------------------------
with tab4:
    metrics_all = call_backend(use_api, "GET", "/metrics", local_fn=lambda: local_engine.metrics_summary)
    bt_res = call_backend(
        use_api,
        "GET",
        f"/backtest?commodity={selected_commodity}&division={selected_division}",
        local_fn=lambda: {
            "commodity": selected_commodity,
            "division": selected_division,
            **local_engine.backtests[(selected_commodity, selected_division)],
        },
    )

    st.subheader(f"6-Month Holdout Backtest — {selected_commodity} ({selected_division})")
    m_rows = [{"Model": k.upper(), **v} for k, v in bt_res["metrics"].items()]
    st.dataframe(pd.DataFrame(m_rows), width="stretch", hide_index=True)

    bt_fig = go.Figure()
    bt_fig.add_trace(go.Scatter(x=bt_res["dates"], y=bt_res["actual"], name="Actual (৳)", line=dict(color="#111111", width=3)))
    bt_fig.add_trace(go.Scatter(x=bt_res["dates"], y=bt_res["lightgbm"], name="LightGBM", line=dict(color="#1f77b4", width=2, dash="dot")))
    bt_fig.add_trace(go.Scatter(x=bt_res["dates"], y=bt_res["prophet"], name="Prophet", line=dict(color="#9467bd", width=2, dash="dash")))
    bt_fig.add_trace(go.Scatter(x=bt_res["dates"], y=bt_res["ensemble"], name="Ensemble", line=dict(color="#006a4e", width=2.5)))
    bt_fig.update_layout(title="Holdout Actual vs Predicted Price (BDT)", xaxis_title="Month", yaxis_title="BDT", height=380)
    st.plotly_chart(bt_fig, width="stretch")

    fi_df = pd.DataFrame(metrics_all[selected_commodity]["feature_importances"]).sort_values("importance", ascending=True)
    fi_fig = go.Figure(go.Bar(x=fi_df["importance"], y=fi_df["feature"], orientation="h", marker_color="#006a4e"))
    fi_fig.update_layout(title=f"Top Price Drivers Across All 8 Divisions ({selected_commodity})", xaxis_title="Importance Share", height=360)
    st.plotly_chart(fi_fig, width="stretch")
