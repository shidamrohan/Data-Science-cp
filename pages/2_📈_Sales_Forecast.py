"""
pages/2_📈_Sales_Forecast.py
─────────────────────────────────────────────────────────
Sales Revenue Forecasting in Clean Minimalist FinTech Light Theme.
Features:
  • Interactive parameter inputs (Category, Region, Month, Discount)
  • Top ML model predictions with delta growth indicator
  • Historical vs Forecast chart with confidence trajectories
  • 6-Month forward rolling projections table with CSV/Excel export
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import joblib
from pathlib import Path as _Path

from preprocessing import load_clean
from formatters import inr, inr_full, inr_compact
from ui_theme import apply_fintech_theme, update_plotly_theme, render_export_buttons, FINTECH_PALETTE

st.set_page_config(page_title="Sales Forecast", page_icon="📈", layout="wide")
apply_fintech_theme()

BASE_DIR   = _Path(__file__).resolve().parents[1]
MODELS_DIR = BASE_DIR / "models"
PROC_DIR   = BASE_DIR / "data" / "processed"


@st.cache_data(show_spinner=False)
def get_data():
    return load_clean()


@st.cache_resource(show_spinner=False)
def load_model():
    """Load the best available model: Random Forest > XGBoost > Linear Regression."""
    for fname, name in [
        ("sales_rf_model.pkl", "Random Forest Regressor (Best Model)"),
        ("sales_xgb_model.pkl", "XGBoost Regressor"),
        ("sales_lr_model.pkl", "Linear Regression"),
    ]:
        p = MODELS_DIR / fname
        if p.exists():
            return joblib.load(p), name
    return None, None


@st.cache_resource(show_spinner=False)
def load_artifacts():
    scaler = joblib.load(MODELS_DIR / "sales_scaler.pkl") if (MODELS_DIR / "sales_scaler.pkl").exists() else None
    feat_cols = joblib.load(MODELS_DIR / "sales_feature_cols.pkl") if (MODELS_DIR / "sales_feature_cols.pkl").exists() else None
    return scaler, feat_cols


def build_input_row(category, region, month, quarter, year, discount, prev_sales,
                    roll3, roll6, lag2, lag3, feat_cols):
    row = {
        "Quarter":       quarter,
        "Month_Sin":     np.sin(2 * np.pi * month / 12),
        "Month_Cos":     np.cos(2 * np.pi * month / 12),
        "Sales_Lag1":    prev_sales,
        "Sales_Lag2":    lag2,
        "Sales_Lag3":    lag3,
        "Sales_Roll3":   roll3,
        "Sales_Roll6":   roll6,
        "Discount":      discount / 100,
        "Quantity":      0,
        "Orders":        0,
    }
    for col in feat_cols:
        if col.startswith("Category_"):
            row[col] = 1 if col == f"Category_{category}" else 0
        if col.startswith("Region_"):
            row[col] = 1 if col == f"Region_{region}" else 0

    df_row = pd.DataFrame([row])
    for c in feat_cols:
        if c not in df_row.columns:
            df_row[c] = 0
    return df_row[feat_cols]


def compute_pair_history(df: pd.DataFrame, cat: str, reg: str) -> dict:
    """Extract latest lag and rolling revenue features for one (Category, Region) pair."""
    hist = df[(df["Category"] == cat) & (df["Region"] == reg)]
    monthly = hist.groupby("YearMonthStr")["Sales"].sum().sort_index()
    last_vals = monthly.values[-6:] if len(monthly) >= 6 else monthly.values
    prev_sales = float(last_vals[-1]) if len(last_vals) > 0 else 100000.0
    roll3 = float(np.mean(last_vals[-3:])) if len(last_vals) >= 3 else prev_sales
    roll6 = float(np.mean(last_vals[-6:])) if len(last_vals) >= 6 else prev_sales
    lag2 = float(last_vals[-2]) if len(last_vals) >= 2 else prev_sales
    lag3 = float(last_vals[-3]) if len(last_vals) >= 3 else prev_sales
    return {"prev_sales": prev_sales, "roll3": roll3, "roll6": roll6, "lag2": lag2, "lag3": lag3}


def predict_single(model, scaler, model_name: str, X_input: pd.DataFrame) -> float:
    if "Linear Regression" in model_name and scaler:
        val = float(model.predict(scaler.transform(X_input))[0])
    else:
        val = float(model.predict(X_input)[0])
    return max(0.0, val)


def main():
    st.markdown("## 📈 Revenue Predictive Modeling")
    st.caption("Forecast future monthly sales based on historical seasonality, category dynamics, and promotional pricing.")
    st.divider()

    df = get_data()
    model, model_name = load_model()

    if model is None:
        st.error("⚠️ No pre-trained model detected in models/. Please run python src/train_all.py first.")
        return

    scaler, feat_cols = load_artifacts()

    # ── Sidebar Input Controls ────────────────────────────────────
    with st.sidebar:
        st.markdown("<p style='font-weight:700; font-size:0.85rem; color:#0f172a; margin-bottom:4px;'>SCENARIO BUILDER</p>", unsafe_allow_html=True)
        st.info(f"Active Model: **{model_name}**")

        all_categories = sorted(df["Category"].unique())
        all_regions    = sorted(df["Region"].unique())

        sel_cat    = st.selectbox("📦 Target Category", ["All Categories"] + all_categories)
        sel_region = st.selectbox("🗺️ Target Region", ["All Regions"] + all_regions)
        sel_month  = st.slider("📅 Forecast Month (1=Jan … 12=Dec)", 1, 12, value=int(df["Month"].max() % 12) + 1)
        sel_year   = st.selectbox("📅 Forecast Year", [2017, 2018, 2019])
        sel_disc   = st.slider("🏷️ Planned Promotional Discount (%)", 0, 40, value=10)

        target_cats = all_categories if sel_cat == "All Categories" else [sel_cat]
        target_regs = all_regions if sel_region == "All Regions" else [sel_region]

        # Baseline context (per pair so aggregated forecasts stay model-accurate)
        hist = df[df["Category"].isin(target_cats) & df["Region"].isin(target_regs)]
        monthly_hist = hist.groupby("YearMonthStr")["Sales"].sum().sort_index()
        pair_histories = {(c, r): compute_pair_history(df, c, r) for c in target_cats for r in target_regs}
        default_prev_sales = sum(h["prev_sales"] for h in pair_histories.values())

        prev_sales_input = st.number_input(
            "💰 Prior Month Actual Sales (₹)", min_value=0.0,
            value=round(default_prev_sales, 2), step=5000.0,
            key=f"sf_prev_{sel_cat}_{sel_region}",
        )

    # ── Inference Execution ───────────────────────────────────────
    try:
        quarter = (sel_month - 1) // 3 + 1
        scale = (prev_sales_input / default_prev_sales) if default_prev_sales > 0 else 1.0
        prediction = 0.0
        for (c, r), h in pair_histories.items():
            X_input = build_input_row(
                c, r, sel_month, quarter, sel_year,
                sel_disc, h["prev_sales"] * scale, h["roll3"], h["roll6"], h["lag2"], h["lag3"], feat_cols
            )
            prediction += predict_single(model, scaler, model_name, X_input)
    except Exception as e:
        st.error(f"Prediction inference error: {e}")
        return

    growth = ((prediction - prev_sales_input) / prev_sales_input * 100) if prev_sales_input else 0

    # ── KPI Cards ─────────────────────────────────────────────────
    c1, c2, c3, c4 = st.columns([1.45, 0.85, 1, 1])
    c1.metric("📦 Category & Region", f"{sel_cat} · {sel_region}")
    c2.metric("🏷️ Planned Discount", f"{sel_disc}%")
    c3.metric("💰 Baseline Month Sales", inr(prev_sales_input))
    c4.metric(
        "📈 Predicted Sales",
        inr(prediction),
        delta=f"{growth:+.2f}% expected growth",
        delta_color="normal",
    )

    st.write("")

    # ── Historical vs Forecast Trajectory ─────────────────────────
    st.markdown("#### 📊 Historical Sales Trajectory vs Forecast")
    months_labels = list(monthly_hist.index[-18:]) if len(monthly_hist) >= 18 else list(monthly_hist.index)
    hist_values   = list(monthly_hist.values[-18:]) if len(monthly_hist) >= 18 else list(monthly_hist.values)
    forecast_label = f"{sel_year}-{sel_month:02d}"

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=months_labels, y=hist_values,
        mode="lines+markers", name="Historical Actuals",
        line=dict(color="#2563eb", width=2.5),
        marker=dict(size=6, color="#2563eb"),
        hovertemplate="<b>%{x}</b><br>Actual: ₹%{y:,.0f}<extra></extra>",
    ))
    connect_x = [months_labels[-1], forecast_label] if months_labels else [forecast_label]
    connect_y = [hist_values[-1], prediction] if hist_values else [prediction]
    fig.add_trace(go.Scatter(
        x=connect_x, y=connect_y,
        mode="lines", name="",
        line=dict(color="#f59e0b", width=1.5, dash="dot"),
        showlegend=False,
    ))
    fig.add_trace(go.Scatter(
        x=[forecast_label], y=[prediction],
        mode="markers+text", name="Predicted Horizon",
        marker=dict(color="#10b981", size=14, symbol="diamond"),
        text=[inr(prediction)],
        textposition="top center",
        textfont=dict(color="#0f172a", size=12, family="Plus Jakarta Sans"),
        hovertemplate="<b>%{x} Forecast</b><br>Predicted: ₹%{y:,.0f}<extra></extra>",
    ))
    update_plotly_theme(fig, height=380)
    fig.update_yaxes(title_text="Sales Revenue (₹)")
    st.plotly_chart(fig, use_container_width=True)

    # ── 6-Month Forward Projection Simulation ──────────────────────
    st.divider()
    c_p_title, c_p_exp = st.columns([3, 1.5])
    with c_p_title:
        st.markdown("#### 📆 6-Month Rolling Horizon Simulation")
        st.caption("Autoregressive simulation projecting dynamic monthly revenue for the next half-year.")
    
    projections = []
    pair_state = {
        k: {
            "curr": h["prev_sales"] * scale,
            "roll3": h["roll3"],
            "roll6": h["roll6"],
            "lag2": h["lag2"],
            "lag3": h["lag3"],
        }
        for k, h in pair_histories.items()
    }
    base_month = sel_month
    base_year  = sel_year
    for i in range(6):
        m = ((base_month + i - 1) % 12) + 1
        y = base_year + (base_month + i - 1) // 12
        q = (m - 1) // 3 + 1
        month_total = 0.0
        for (c, r), st_vals in pair_state.items():
            X_p = build_input_row(c, r, m, q, y, sel_disc,
                                  st_vals["curr"], st_vals["roll3"], st_vals["roll6"],
                                  st_vals["lag2"], st_vals["lag3"], feat_cols)
            p = predict_single(model, scaler, model_name, X_p)
            month_total += p
            st_vals["lag3"], st_vals["lag2"], st_vals["curr"] = st_vals["lag2"], st_vals["curr"], p
            st_vals["roll3"] = float(np.mean([st_vals["roll3"], st_vals["curr"], p]))
        projections.append({
            "Period": f"{y}-{m:02d}",
            "Projected Sales (₹)": inr(month_total),
            "Estimated Value (Float)": round(month_total, 2),
        })

    proj_df = pd.DataFrame(projections)
    
    with c_p_exp:
        safe_cat = sel_cat.lower().replace(" ", "_")
        safe_reg = sel_region.lower().replace(" ", "_")
        render_export_buttons(proj_df, filename_prefix=f"forecast_6months_{safe_cat}_{safe_reg}")

    col_sim_chart, col_sim_tbl = st.columns([2, 1.2])

    with col_sim_chart:
        fig_proj = go.Figure(go.Scatter(
            x=proj_df["Period"], y=proj_df["Estimated Value (Float)"],
            mode="lines+markers+text",
            text=proj_df["Projected Sales (₹)"],
            textposition="top center",
            textfont=dict(size=11, color="#0f172a"),
            line=dict(color="#2563eb", width=2.5, dash="dot"),
            marker=dict(size=8, color="#2563eb"),
            hovertemplate="<b>%{x}</b><br>Projected: ₹%{y:,.0f}<extra></extra>",
        ))
        update_plotly_theme(fig_proj, height=300)
        fig_proj.update_yaxes(title_text="Projected Sales (₹)")
        st.plotly_chart(fig_proj, use_container_width=True)

    with col_sim_tbl:
        st.dataframe(proj_df[["Period", "Projected Sales (₹)"]], use_container_width=True, hide_index=True)


if __name__ == "__main__":
    main()
