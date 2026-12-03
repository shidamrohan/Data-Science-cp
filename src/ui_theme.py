"""
src/ui_theme.py
─────────────────────────────────────────────────────────
Clean Minimalist FinTech Light Theme for Smart Retail Analytics.
Provides shared CSS, Plotly layouts, export buttons, and hero components.
"""

import io
from pathlib import Path
import streamlit as st
import pandas as pd
import plotly.graph_objects as go

# Modern FinTech Palette
FINTECH_PALETTE = ["#2563eb", "#10b981", "#f59e0b", "#8b5cf6", "#ec4899", "#06b6d4", "#ef4444"]
FINTECH_BG = "#ffffff"
FINTECH_GRID = "#f1f5f9"
FINTECH_TEXT = "#475569"
FINTECH_TITLE = "#0f172a"


def apply_fintech_theme():
    """Injects production-grade Clean Minimalist FinTech CSS."""
    st.markdown("""
    <style>
      @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap');

      html, body, [class*="css"], .stApp {
        font-family: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, sans-serif !important;
        background-color: #f8fafc !important;
        color: #0f172a;
      }

      .block-container {
        padding-top: 1.5rem !important;
        padding-bottom: 2rem !important;
        max-width: 1400px;
      }

      /* Metric Card Container */
      div[data-testid="stMetric"], [data-testid="metric-container"] {
        background: #ffffff !important;
        border: 1px solid #e2e8f0 !important;
        border-radius: 14px !important;
        padding: 16px 18px !important;
        box-sizing: border-box !important;
        width: 100% !important;
        min-height: 108px !important;
        overflow: hidden !important;
        box-shadow: 0 1px 3px 0 rgba(15, 23, 42, 0.05), 0 1px 2px -1px rgba(15, 23, 42, 0.05) !important;
        transition: all 0.2s ease-in-out !important;
      }

      div[data-testid="stMetric"]:hover, [data-testid="metric-container"]:hover {
        border-color: #cbd5e1 !important;
        box-shadow: 0 4px 6px -1px rgba(15, 23, 42, 0.08), 0 2px 4px -2px rgba(15, 23, 42, 0.05) !important;
        transform: translateY(-1px);
      }

      div[data-testid="stMetricLabel"] label, 
      div[data-testid="stMetricLabel"] p, 
      [data-testid="metric-container"] label {
        color: #64748b !important;
        font-size: 0.78rem !important;
        font-weight: 700 !important;
        letter-spacing: 0.03em !important;
        text-transform: uppercase !important;
        white-space: normal !important;
        line-height: 1.3 !important;
      }

      /* Full Metric Values: wrap cleanly inside card without ellipsis or card overlap */
      div[data-testid="stMetricValue"],
      div[data-testid="stMetricValue"] > div,
      div[data-testid="stMetricValue"] *,
      [data-testid="metric-container"] [data-testid="metric-value"] {
        color: #0f172a !important;
        font-size: clamp(0.95rem, 1.2vw, 1.22rem) !important;
        font-weight: 800 !important;
        white-space: normal !important;
        overflow: visible !important;
        overflow-wrap: break-word !important;
        word-break: break-word !important;
        text-overflow: unset !important;
        line-height: 1.25 !important;
        letter-spacing: -0.02em !important;
      }

      div[data-testid="stMetricDelta"], 
      [data-testid="metric-container"] [data-testid="metric-delta"] {
        font-size: 0.80rem !important;
        font-weight: 600 !important;
        white-space: normal !important;
        line-height: 1.25 !important;
      }

      /* Executive Hero Banner */
      .fintech-hero {
        background: linear-gradient(135deg, #0f172a 0%, #1e293b 100%);
        color: #ffffff;
        border-radius: 16px;
        padding: 24px 28px;
        margin-bottom: 20px;
        box-shadow: 0 10px 15px -3px rgba(15, 23, 42, 0.08), 0 4px 6px -4px rgba(15, 23, 42, 0.04);
      }

      .fintech-badge {
        display: inline-block;
        background: rgba(37, 99, 235, 0.2);
        color: #93c5fd;
        border: 1px solid rgba(147, 197, 253, 0.3);
        border-radius: 9999px;
        padding: 4px 12px;
        font-size: 0.75rem;
        font-weight: 700;
        letter-spacing: 0.05em;
        text-transform: uppercase;
        margin-bottom: 8px;
      }

      .fintech-hero h1 {
        color: #ffffff !important;
        font-size: 1.85rem !important;
        font-weight: 800 !important;
        margin: 4px 0 8px 0 !important;
        letter-spacing: -0.02em;
      }

      .fintech-hero p {
        color: #94a3b8 !important;
        font-size: 0.95rem !important;
        margin: 0 !important;
        line-height: 1.5;
      }

      .fintech-chip-container {
        display: flex;
        flex-wrap: wrap;
        gap: 10px;
        margin-top: 18px;
        padding-top: 14px;
        border-top: 1px solid rgba(255, 255, 255, 0.1);
      }

      .fintech-chip {
        background: rgba(255, 255, 255, 0.07);
        border: 1px solid rgba(255, 255, 255, 0.14);
        border-radius: 9999px;
        padding: 6px 14px;
        font-size: 0.82rem;
        font-weight: 600;
        color: #f8fafc;
        display: flex;
        align-items: center;
        gap: 6px;
      }

      /* Clean White Card for Tables/Charts */
      .fintech-card {
        background: #ffffff;
        border: 1px solid #e2e8f0;
        border-radius: 14px;
        padding: 20px;
        box-shadow: 0 1px 3px 0 rgba(15, 23, 42, 0.04);
        margin-bottom: 16px;
      }

      /* Streamlit Tab Customization */
      .stTabs [data-baseweb="tab-list"] {
        gap: 6px;
        background-color: #f1f5f9;
        padding: 5px;
        border-radius: 10px;
        border: 1px solid #e2e8f0;
      }

      .stTabs [data-baseweb="tab"] {
        border-radius: 8px !important;
        padding: 8px 18px !important;
        font-weight: 600 !important;
        font-size: 0.88rem !important;
        color: #64748b !important;
        border: none !important;
        background-color: transparent !important;
      }

      .stTabs [aria-selected="true"] {
        background-color: #ffffff !important;
        color: #0f172a !important;
        box-shadow: 0 1px 3px 0 rgba(15, 23, 42, 0.08) !important;
      }

      /* Buttons & Downloads */
      .stDownloadButton button, .stButton button {
        background: #ffffff !important;
        color: #0f172a !important;
        border: 1px solid #cbd5e1 !important;
        border-radius: 9px !important;
        padding: 6px 16px !important;
        font-weight: 600 !important;
        font-size: 0.85rem !important;
        box-shadow: 0 1px 2px 0 rgba(15, 23, 42, 0.05) !important;
        transition: all 0.15s ease !important;
      }

      .stDownloadButton button:hover, .stButton button:hover {
        border-color: #2563eb !important;
        color: #2563eb !important;
        background: #f8fafc !important;
      }

      /* Headings */
      h1, h2, h3, h4 {
        color: #0f172a !important;
        font-weight: 700 !important;
        letter-spacing: -0.02em !important;
      }
      
      /* Dataframe / Tables */
      [data-testid="stDataFrame"] {
        border: 1px solid #e2e8f0;
        border-radius: 12px;
        overflow: hidden;
      }

      /* Sidebar branding & Upper-Left Layout */
      [data-testid="stSidebar"] {
        background-color: #ffffff !important;
        border-right: 1px solid #e2e8f0 !important;
      }

      /* Upper-left branding container */
      [data-testid="stSidebarHeader"] {
        padding: 1.25rem 1.15rem 0.6rem 1.15rem !important;
        background-color: #ffffff !important;
      }

      [data-testid="stSidebarHeader"] img,
      [data-testid="stLogo"] img {
        height: 44px !important;
        max-height: 48px !important;
        width: auto !important;
        object-fit: contain !important;
      }

      /* Sidebar Navigation polish */
      [data-testid="stSidebarNav"] {
        padding-top: 0.35rem !important;
        padding-bottom: 0.85rem !important;
        border-bottom: 1px solid #e2e8f0 !important;
        margin-bottom: 0.85rem !important;
      }

      /* Rename root 'app' menu link to '🏠 Executive Overview' */
      [data-testid="stSidebarNav"] ul li:first-child a span {
        display: none !important;
      }

      [data-testid="stSidebarNav"] ul li:first-child a::after {
        content: "🏠 Executive Overview";
        font-size: 0.875rem;
        font-weight: 600;
        color: inherit;
        display: inline-block;
      }

      [data-testid="stSidebarNav"] ul li a {
        border-radius: 8px !important;
        margin: 2px 8px !important;
        padding: 6px 12px !important;
        transition: all 0.15s ease !important;
      }

      [data-testid="stSidebarNav"] ul li a:hover {
        background-color: #f1f5f9 !important;
      }

      [data-testid="stSidebarNav"] ul li a[aria-current="page"] {
        background-color: #eff6ff !important;
        color: #2563eb !important;
        font-weight: 700 !important;
      }
    </style>
    """, unsafe_allow_html=True)

    # Upper-Left Enterprise Logo Branding
    logo_path = Path(__file__).resolve().parent.parent / "assets" / "logo.svg"
    icon_path = Path(__file__).resolve().parent.parent / "assets" / "icon.svg"
    if logo_path.exists():
        try:
            st.logo(str(logo_path), icon_image=str(icon_path) if icon_path.exists() else None, size="large")
        except Exception:
            pass



def update_plotly_theme(fig: go.Figure, height: int = 350, title: str = ""):
    """Applies clean minimalist FinTech light styling to any Plotly figure."""
    fig.update_layout(
        height=height,
        title=dict(
            text=f"<b>{title}</b>" if title else "",
            font=dict(size=14, color=FINTECH_TITLE, family="Plus Jakarta Sans"),
            x=0.01,
            xanchor="left",
        ) if title else None,
        plot_bgcolor=FINTECH_BG,
        paper_bgcolor=FINTECH_BG,
        font=dict(family="Plus Jakarta Sans", color=FINTECH_TEXT, size=11),
        margin=dict(l=20, r=20, t=40 if title else 20, b=20),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1,
            font=dict(size=11, color=FINTECH_TEXT),
        ),
        xaxis=dict(
            gridcolor=FINTECH_GRID,
            zerolinecolor=FINTECH_GRID,
            tickfont=dict(size=10, color=FINTECH_TEXT),
        ),
        yaxis=dict(
            gridcolor=FINTECH_GRID,
            zerolinecolor=FINTECH_GRID,
            tickfont=dict(size=10, color=FINTECH_TEXT),
        ),
    )
    return fig


def render_export_buttons(df: pd.DataFrame, filename_prefix: str = "retail_data"):
    """Renders quick-export buttons for CSV and Excel download."""
    c_csv, c_excel, c_space = st.columns([1.2, 1.2, 3.6])
    
    # CSV export
    csv_data = df.to_csv(index=False).encode('utf-8')
    with c_csv:
        st.download_button(
            label="📥 Export CSV",
            data=csv_data,
            file_name=f"{filename_prefix}.csv",
            mime="text/csv",
            key=f"dl_csv_{filename_prefix}",
        )

    # Excel export
    excel_buffer = io.BytesIO()
    with pd.ExcelWriter(excel_buffer, engine='openpyxl') as writer:
        df.to_excel(writer, index=False, sheet_name="Data")
    excel_data = excel_buffer.getvalue()
    with c_excel:
        st.download_button(
            label="📊 Export Excel",
            data=excel_data,
            file_name=f"{filename_prefix}.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            key=f"dl_excel_{filename_prefix}",
        )


def multiselect_with_all(
    label: str,
    options: list,
    key: str,
    all_label: str = "All",
) -> list:
    """Render a Streamlit multiselect with a dedicated 'All' option.

    Defaults to `[all_label]` so all options are active without cluttering
    the sidebar with many tags. Selecting a specific item while 'All' is
    active drops 'All'; selecting 'All' collapses back to `[all_label]`.
    """
    opts = list(options)
    all_options = [all_label] + opts
    prev_key = f"{key}__prev"

    if key not in st.session_state:
        st.session_state[key] = [all_label]
    if prev_key not in st.session_state:
        st.session_state[prev_key] = list(st.session_state[key])

    # Prune stale selections if dynamic options (e.g. Sub-Category) narrowed
    had_items = len(st.session_state[key]) > 0
    valid = [x for x in st.session_state[key] if x in all_options]
    if had_items and not valid:
        valid = [all_label]
    if valid != st.session_state[key]:
        st.session_state[key] = valid
        st.session_state[prev_key] = list(valid)

    def _on_change():
        curr = list(st.session_state.get(key, []))
        prev = list(st.session_state.get(prev_key, []))
        if all_label in curr and all_label not in prev:
            st.session_state[key] = [all_label]
        elif all_label in curr and len(curr) > 1:
            st.session_state[key] = [x for x in curr if x != all_label]
        st.session_state[prev_key] = list(st.session_state[key])

    selected = st.multiselect(label, all_options, key=key, on_change=_on_change)
    if all_label in selected:
        return opts
    return list(selected)


