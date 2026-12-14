"""Shared Streamlit session, caching, and styling helpers across multipage views."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from data.schema import Columns
from src.data_loader.loader import DatasetMetadata, load_or_generate_ward_data, load_uploaded_ward_data
from src.features.heat_metrics import compute_heat_features
from src.features.recommendations import generate_green_cover_recommendations
from src.models.heat_risk_model import HeatRiskModelResult, add_ai_predictions, train_heat_risk_model
from src.models.spatial_lst_model import (
    SpatialUHIModelBundle,
    save_spatial_model,
    train_spatial_uhi_models,
)


def inject_theme() -> None:
    """Apply a cohesive, responsive climate-intelligence theme across all pages."""
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Space+Grotesk:wght@500;600;700&display=swap');

        :root {
            --uhi-bg: #08111f;
            --uhi-panel: #101d2e;
            --uhi-panel-2: #14243a;
            --uhi-border: rgba(148, 163, 184, .16);
            --uhi-text: #edf5ff;
            --uhi-muted: #91a4bb;
            --uhi-cyan: #35d3e6;
            --uhi-blue: #5597ff;
            --uhi-violet: #9b8cff;
            --uhi-green: #38d9a9;
        }
        html, body, [class*="css"] { font-family: 'DM Sans', sans-serif; }
        .stApp {
            background:
                radial-gradient(ellipse at 12% 0%, rgba(53,211,230,.09), transparent 34%),
                radial-gradient(ellipse at 92% 4%, rgba(155,140,255,.10), transparent 30%),
                var(--uhi-bg);
            color: var(--uhi-text);
        }
        [data-testid="stHeader"] { background: rgba(8,17,31,.82); }
        [data-testid="stToolbar"] { right: 1rem; }
        .block-container { max-width: 1600px; padding: 2.2rem 2.6rem 3.5rem; }
        h1, h2, h3, h4 { font-family: 'Space Grotesk', sans-serif !important; color: var(--uhi-text) !important; letter-spacing: -.025em; }
        h1 { font-size: clamp(2rem, 3vw, 2.8rem) !important; }
        h2 { font-size: 1.55rem !important; }
        h3 { font-size: 1.15rem !important; }
        p, li, label, .stMarkdown { color: #d7e3f2; }
        [data-testid="stSidebar"] {
            background: linear-gradient(180deg, #0d1a2b 0%, #0a1422 100%);
            border-right: 1px solid var(--uhi-border);
        }
        [data-testid="stSidebar"] > div { padding-top: 1.25rem; }
        [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] h3 { color: #f2f7ff !important; }
        [data-testid="stSidebarNav"] { padding-top: .6rem; }
        [data-testid="stSidebarNav"] a {
            border-radius: 10px; margin: 3px 8px; padding: .48rem .7rem;
            transition: all .18s ease; color: #b6c7da;
        }
        [data-testid="stSidebarNav"] a:hover { background: rgba(53,211,230,.10); color: white; }
        [data-testid="stSidebarNav"] a[aria-current="page"] {
            background: linear-gradient(90deg, rgba(53,211,230,.18), rgba(85,151,255,.12));
            border: 1px solid rgba(53,211,230,.25); color: #e9fcff;
        }
        .hero-card {
            position: relative; overflow: hidden;
            background: linear-gradient(120deg, rgba(17,36,57,.98), rgba(17,29,48,.94));
            border: 1px solid rgba(89,190,220,.24); border-radius: 22px;
            padding: clamp(1.4rem, 3vw, 2.4rem); margin: .2rem 0 1.2rem;
            box-shadow: 0 18px 50px rgba(0,0,0,.20);
        }
        .hero-card:after {
            content: ''; position: absolute; width: 250px; height: 250px; right: -75px; top: -130px;
            border-radius: 50%; background: rgba(53,211,230,.10); filter: blur(3px);
        }
        .hero-title {
            color: #f5fbff; font-family: 'Space Grotesk', sans-serif;
            font-size: clamp(1.55rem, 2.8vw, 2.35rem); line-height: 1.18;
            font-weight: 700; margin: 0 0 .65rem; position: relative; z-index: 1;
        }
        .hero-subtitle { color: #a9bdd2; font-size: 1rem; line-height: 1.65; margin: 0; max-width: 980px; position: relative; z-index: 1; }
        .provenance-badge {
            display: inline-flex; align-items: center; gap: .4rem;
            background: rgba(53,211,230,.10); border: 1px solid rgba(53,211,230,.26);
            color: #9cecf3; border-radius: 999px; padding: .42rem .8rem;
            font-size: .78rem; font-weight: 700; margin-top: 1rem; position: relative; z-index: 1;
        }
        .mini-card, .section-card {
            background: linear-gradient(145deg, rgba(19,35,55,.98), rgba(14,27,44,.98));
            border: 1px solid var(--uhi-border); border-radius: 17px;
            padding: 1.1rem 1.25rem; min-height: 112px; margin-bottom: .8rem;
            box-shadow: 0 10px 28px rgba(0,0,0,.13); transition: transform .18s ease, border-color .18s ease;
        }
        .mini-card:hover, .section-card:hover { transform: translateY(-2px); border-color: rgba(53,211,230,.35); }
        .metric-label { color: #91a8c0; font-size: .72rem; font-weight: 700; text-transform: uppercase; letter-spacing: .11em; margin: 0; }
        .metric-value { color: #f5fbff; font-family: 'Space Grotesk', sans-serif; font-size: 1.9rem; font-weight: 700; margin: .25rem 0 0; }
        .metric-foot { color: #7f96ae; font-size: .78rem; margin-top: .3rem; }
        [data-testid="stMetric"] {
            background: linear-gradient(145deg, #14263c, #101e31);
            border: 1px solid var(--uhi-border); border-radius: 16px;
            padding: 1rem 1.1rem; box-shadow: 0 8px 24px rgba(0,0,0,.12);
        }
        [data-testid="stMetricLabel"] { color: #9bb0c7 !important; }
        [data-testid="stMetricValue"] { color: #f3f9ff !important; font-family: 'Space Grotesk', sans-serif; }
        [data-testid="stAlert"] { border-radius: 14px; border: 1px solid var(--uhi-border); }
        [data-testid="stDataFrame"], [data-testid="stTable"] { border: 1px solid var(--uhi-border); border-radius: 13px; overflow: hidden; }
        .stButton > button, .stDownloadButton > button {
            border-radius: 10px; border: 1px solid rgba(53,211,230,.28);
            background: linear-gradient(100deg, #123b50, #18375b);
            color: #eafaff; font-weight: 700; transition: all .18s ease;
        }
        .stButton > button:hover, .stDownloadButton > button:hover {
            border-color: var(--uhi-cyan); color: white; box-shadow: 0 0 0 3px rgba(53,211,230,.10);
        }
        input, textarea, [data-baseweb="select"] > div {
            background-color: #122238 !important; border-color: rgba(148,163,184,.22) !important;
            border-radius: 10px !important;
        }
        [data-testid="stExpander"] { background: rgba(16,29,46,.72); border: 1px solid var(--uhi-border); border-radius: 13px; }
        hr { border-color: rgba(148,163,184,.16); }
        a { color: #67d9e8 !important; }
        code { color: #9cecf3 !important; background: rgba(53,211,230,.08) !important; }
        @media (max-width: 900px) {
            .block-container { padding: 1.2rem 1rem 2rem; }
            .hero-card { border-radius: 16px; }
            .mini-card { min-height: 96px; }
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


@st.cache_data(show_spinner=False)
def _load_default_raw() -> tuple[pd.DataFrame, DatasetMetadata]:
    return load_or_generate_ward_data()


@st.cache_data(show_spinner=False)
def _process_features(raw_df: pd.DataFrame) -> pd.DataFrame:
    featured = compute_heat_features(raw_df)
    return generate_green_cover_recommendations(featured)


@st.cache_resource(show_spinner=False)
def _train_model(featured_df: pd.DataFrame) -> HeatRiskModelResult:
    return train_heat_risk_model(featured_df)


@st.cache_resource(show_spinner=False)
def get_spatial_model_bundle(featured_df: pd.DataFrame, persist: bool = True) -> SpatialUHIModelBundle:
    """Train spatial-CV LST & risk models with SHAP and save bundle via joblib."""
    bundle = train_spatial_uhi_models(featured_df)
    if persist:
        save_spatial_model(bundle)
    return bundle


def get_pipeline_state() -> tuple[pd.DataFrame, pd.DataFrame, DatasetMetadata, HeatRiskModelResult]:
    """Return ``(raw_df, enriched_df, metadata, model_result)`` with session upload support."""
    with st.sidebar:
        st.markdown("### 📂 Dataset Source")
        uploaded = st.file_uploader(
            "Upload custom ward CSV (optional)",
            type=["csv"],
            key="shared_csv_uploader",
            help="Software-only analysis. Synthetic data is auto-generated if no file is uploaded.",
        )
        if uploaded is not None:
            raw_df, meta = load_uploaded_ward_data(uploaded, filename=uploaded.name)
            st.session_state["custom_raw_df"] = raw_df
            st.session_state["custom_meta"] = meta
        elif "custom_raw_df" in st.session_state and st.button("Reset to Default Dataset", width="stretch"):
            st.session_state.pop("custom_raw_df", None)
            st.session_state.pop("custom_meta", None)

    if "custom_raw_df" in st.session_state:
        raw_df = st.session_state["custom_raw_df"]
        meta = st.session_state["custom_meta"]
    else:
        raw_df, meta = _load_default_raw()

    featured_df = _process_features(raw_df)
    model_result = _train_model(featured_df)
    enriched_df = add_ai_predictions(featured_df, model_result)
    return raw_df, enriched_df, meta, model_result


def render_provenance_banner(meta: DatasetMetadata) -> None:
    """Clearly display synthetic/CSV provenance per project guidelines."""
    if meta.contains_synthetic:
        st.info(
            f"ℹ️ **Data Provenance ({meta.origin})**: Showing **{meta.row_count}** wards containing "
            "synthetic/simulated environmental values for urban heat analysis (software-only, no physical IoT sensors)."
        )
    else:
        st.caption(f"Loaded {meta.row_count} wards from `{meta.path or meta.origin}`.")


def risk_badge(category: str) -> str:
    """Format a compact emoji badge for a risk category."""
    norm = str(category).strip().lower()
    if "high" in norm:
        return "🔴 High"
    if "medium" in norm:
        return "🟡 Medium"
    if "low" in norm:
        return "🟢 Low"
    return str(category)


def render_kpi_cards(df: pd.DataFrame) -> None:
    """Render 4 top-level KPI cards for a ward DataFrame."""
    avg_temp = float(df[Columns.FINAL_TEMP].mean()) if not df.empty else 0.0
    avg_hi = float(df[Columns.HEAT_INDEX].mean()) if not df.empty else 0.0
    high_risk = int((df[Columns.RISK_LEVEL] == "High").sum()) if not df.empty else 0
    avg_green = float(df[Columns.GREEN_COVER].mean()) if not df.empty else 0.0

    c1, c2, c3, c4 = st.columns(4)
    cards = [
        (c1, "Avg Final Temp", f"{avg_temp:.1f}°C"),
        (c2, "Avg Heat Index", f"{avg_hi:.1f}"),
        (c3, "High Risk Wards", f"{high_risk}"),
        (c4, "Avg Green Cover", f"{avg_green:.1f}%"),
    ]
    for col, label, value in cards:
        col.markdown(
            f'<div class="mini-card"><p class="metric-label">{label}</p><p class="metric-value">{value}</p></div>',
            unsafe_allow_html=True,
        )
