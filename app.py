"""Main overview page for the Urban Heat Island Intelligence Platform."""

from __future__ import annotations

import streamlit as st

from data.schema import Columns
from src.features.recommendations import get_top_alerts
from src.ui_state import (
    get_pipeline_state,
    inject_theme,
    render_kpi_cards,
    render_provenance_banner,
    risk_badge,
)
from src.visualization.plotly_charts import risk_distribution_chart

st.set_page_config(
    page_title="Urban Heat Intelligence | Dashboard",
    page_icon="🌡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

inject_theme()
_, enriched_df, meta, model_result = get_pipeline_state()

st.markdown(
    """
    <div class="hero-card">
      <div style="display:flex;align-items:center;gap:10px;margin-bottom:14px;position:relative;z-index:1">
        <span style="font-size:1.8rem">◈</span>
        <span style="font-size:.76rem;font-weight:700;letter-spacing:.16em;text-transform:uppercase;color:#77dce8">Climate intelligence workspace</span>
      </div>
      <div class="hero-title">Urban Heat Island<br>Intelligence Platform</div>
      <p class="hero-subtitle">
        Hyperlocal thermal analysis, machine-learning risk insights and geospatial decision support
        to help identify heat hotspots and explore cooling priorities across urban wards.
      </p>
      <div style="display:flex;gap:9px;flex-wrap:wrap;margin-top:18px;position:relative;z-index:1">
        <span class="provenance-badge">● SOFTWARE-ONLY ANALYSIS</span>
        <span class="provenance-badge">⌖ WARD-LEVEL GIS</span>
        <span class="provenance-badge">✦ ML-POWERED INSIGHTS</span>
      </div>
    </div>
    """,
    unsafe_allow_html=True,
)

render_provenance_banner(meta)

st.markdown("## City overview")
st.caption("A consolidated snapshot of heat conditions and ward-level risk indicators in the selected dataset.")
render_kpi_cards(enriched_df)

st.markdown("---")
left, right = st.columns([1.18, 0.82], gap="large")

with left:
    st.markdown("### 🚨 Priority heat alerts")
    alerts_df = get_top_alerts(enriched_df, k=5)
    if alerts_df is not None and not alerts_df.empty:
        st.dataframe(alerts_df, width="stretch", hide_index=True)
    else:
        st.info("No priority alerts are available for the current dataset.")

    st.markdown("### 🔥 Highest heat-index wards")
    top5 = enriched_df.sort_values(Columns.HEAT_INDEX, ascending=False).head(5)
    for _, row in top5.iterrows():
        ward = str(row[Columns.WARD_NAME])
        heat = float(row[Columns.HEAT_INDEX])
        risk = str(row[Columns.RISK_LEVEL])
        st.markdown(
            f"""
            <div class="section-card" style="display:flex;align-items:center;justify-content:space-between;gap:14px;min-height:0;padding:13px 17px">
              <div>
                <div style="font-weight:700;color:#edf6ff">{ward}</div>
                <div style="font-size:.78rem;color:#8fa7bf;margin-top:3px">Priority ward · Heat index</div>
              </div>
              <div style="text-align:right;white-space:nowrap">
                <div style="font-family:'Space Grotesk';font-size:1.3rem;font-weight:700;color:#f4fbff">{heat:.1f}</div>
                <div style="font-size:.78rem;color:#a9bfd2">{risk_badge(risk)}</div>
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

with right:
    st.markdown("### Ward risk distribution")
    st.plotly_chart(risk_distribution_chart(enriched_df), width="stretch", config={"displayModeBar": False})
    cv_text = f"{model_result.cv_accuracy:.1%}" if model_result.cv_accuracy is not None else "N/A"
    st.markdown(
        f"""
        <div class="section-card">
          <div style="font-size:.75rem;color:#91a8c0;font-weight:700;letter-spacing:.1em;text-transform:uppercase">Machine learning model</div>
          <div style="font-family:'Space Grotesk';font-size:1.5rem;font-weight:700;color:#f4fbff;margin-top:8px">Random Forest</div>
          <div style="display:flex;gap:22px;margin-top:14px">
            <div><div style="font-size:.72rem;color:#91a8c0">Holdout accuracy</div><div style="font-size:1.15rem;font-weight:700;color:#58d6df">{model_result.accuracy:.1%}</div></div>
            <div><div style="font-size:.72rem;color:#91a8c0">5-fold CV</div><div style="font-size:1.15rem;font-weight:700;color:#a99aff">{cv_text}</div></div>
          </div>
          <div style="font-size:.75rem;color:#8299b1;margin-top:12px">Model metrics are based on the current project dataset and validation procedure.</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.markdown(
        """
        <div class="section-card">
          <div style="font-size:.75rem;color:#91a8c0;font-weight:700;letter-spacing:.1em;text-transform:uppercase">Platform scope</div>
          <div style="font-size:1rem;font-weight:700;color:#edf6ff;margin-top:8px">Explore · Compare · Simulate</div>
          <p style="font-size:.84rem;color:#9bb0c7;line-height:1.6;margin:.45rem 0 0">
            Use the workspace modules to inspect ward patterns, test possible cooling interventions
            and explore heat-aware routes and refuge locations.
          </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

st.markdown("---")
st.markdown("## Explore the workspace")
st.caption("Choose a module from the sidebar to open its interactive tools.")

modules = [
    ("01", "Heat Map", "Explore spatial heat patterns and inspect individual wards.", "🗺️"),
    ("02", "Ward Analytics", "Compare ward-level indicators, distributions and model insights.", "📊"),
    ("03", "What-if Simulator", "Explore potential cooling interventions and budget scenarios.", "🌳"),
    ("04", "Cool Routing", "Find routes that account for heat exposure along streets.", "🧭"),
    ("05", "AI Heat Advisor", "Ask questions about hotspots, vulnerability and priorities.", "✦"),
    ("06", "Heat Equity", "Compare exposure, vulnerability and coping gaps across wards.", "⚖️"),
    ("07", "Model Explainability", "Inspect model performance and factors behind predictions.", "🧠"),
    ("08", "Trends", "Explore historical and synthesized temperature patterns.", "📈"),
    ("09", "Refuge Finder", "Explore nearby parks and other possible cooling refuges.", "⌖"),
]
for row_start in range(0, len(modules), 3):
    cols = st.columns(3, gap="medium")
    for col, (number, title, description, symbol) in zip(cols, modules[row_start:row_start + 3]):
        with col:
            st.markdown(
                f"""
                <div class="section-card" style="min-height:155px">
                  <div style="display:flex;justify-content:space-between;align-items:center">
                    <span style="font-size:1.45rem">{symbol}</span>
                    <span style="font-size:.72rem;color:#5c7a96;font-weight:700;letter-spacing:.12em">{number}</span>
                  </div>
                  <div style="font-family:'Space Grotesk';font-weight:700;color:#eff7ff;font-size:1rem;margin-top:13px">{title}</div>
                  <div style="font-size:.8rem;line-height:1.5;color:#91a8c0;margin-top:5px">{description}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

st.caption("Urban Heat Island Intelligence Platform · Software-based decision-support prototype")
