import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from typing import Dict, Any

from core.database import get_user_predictions, get_user_stats
from core.ml_service import get_dataset_summary, get_model_metrics
from core.utils import (
    escape_html,
    format_date_short,
    format_inr,
    format_inr_compact,
    format_timestamp,
)
from ui.components import render_empty_state, render_kpi_card


def _plotly_layout(fig: go.Figure, height: int = 330, title: str = "") -> go.Figure:
    fig.update_layout(
        title=dict(text=title, font=dict(size=14, color="#0B1F3A", family="Inter")),
        height=height,
        margin=dict(l=16, r=16, t=44 if title else 20, b=16),
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#F8FAFC",
        font=dict(family="Inter", color="#334155", size=12),
        hoverlabel=dict(bgcolor="#0B1F3A", font_color="#FFFFFF", font_family="Inter"),
        xaxis=dict(gridcolor="#E2E8F0", zeroline=False),
        yaxis=dict(gridcolor="#E2E8F0", zeroline=False),
    )
    return fig


def render_dashboard_page(user: Dict[str, Any]) -> None:
    first_name = (user.get("full_name") or "User").strip().split()[0]
    stats = get_user_stats(user["id"])
    recent = get_user_predictions(user["id"], limit=50)

    hero_col, cta_col = st.columns([3.3, 1.0], gap="medium")
    with hero_col:
        st.markdown(
            f'<div class="hp-hero">'
            f'<div class="hp-hero-eyebrow">Executive Overview • Indian Real Estate AI</div>'
            f'<h1 class="hp-hero-title">Welcome back, {escape_html(first_name)} 👋</h1>'
            f'<p class="hp-hero-text">Track your saved Indian house price valuations, explore real market '
            f'rates across major Indian cities, and download executive INR (₹ Lakhs &amp; Crores) reports.</p>'
            f'</div>',
            unsafe_allow_html=True,
        )
    with cta_col:
        st.markdown("<div style='height:0.6rem;'></div>", unsafe_allow_html=True)
        if st.button("➕  New Prediction", key="dash_quick_predict", type="primary", width="stretch"):
            st.session_state["current_page"] = "Predict Price"
            st.rerun()
        st.markdown("<div style='height:0.35rem;'></div>", unsafe_allow_html=True)
        if st.button("📈  View Analytics", key="dash_quick_analytics", width="stretch"):
            st.session_state["current_page"] = "Analytics"
            st.rerun()
        if st.button("🗂️  Full History", key="dash_quick_history", width="stretch"):
            st.session_state["current_page"] = "History"
            st.rerun()

    total = stats["total_count"]
    latest = stats["latest"]
    latest_val = format_inr_compact(latest["predicted_price_inr"]) if latest else "—"
    latest_sub = (
        f"{latest['city']} • {format_date_short(latest['created_at'])}"
        if latest
        else "Run your first prediction"
    )
    avg_val = format_inr_compact(stats["avg_inr"]) if total > 0 else "—"
    avg_sub = f"Avg rate: {format_inr(stats['avg_ppsqft'])} / Sq. Ft." if total > 0 else "No predictions yet"

    metrics = get_model_metrics()
    if metrics:
        r2_display = f"{metrics['r2_score']:.3f}"
        r2_sub = f"Log-R²: {metrics['r2_log_score']:.3f} • MAE: ₹{metrics['mae_lacs']:.1f} L"
    else:
        r2_display = "N/A"
        r2_sub = "Metrics unavailable"

    c1, c2, c3, c4 = st.columns(4, gap="medium")
    with c1:
        render_kpi_card("Total Predictions", f"{total:,}", "Saved to your private account", "🏡", "navy")
    with c2:
        render_kpi_card("Latest Estimate", latest_val, latest_sub, "₹", "teal")
    with c3:
        render_kpi_card("Average Estimate", avg_val, avg_sub, "📊", "navy")
    with c4:
        render_kpi_card("Holdout R² Score", r2_display, r2_sub, "🎯", "teal")

    st.markdown("<div style='height:0.65rem;'></div>", unsafe_allow_html=True)

    chart_left, chart_right = st.columns([1.35, 1.0], gap="medium")
    with chart_left:
        if recent:
            df_hist = pd.DataFrame(recent).sort_values(["created_at", "id"])
            df_hist["step"] = range(1, len(df_hist) + 1)
            df_hist["label"] = df_hist.apply(
                lambda r: r["property_label"] or f"{r['city']} #{r['id']}", axis=1
            )
            fig = go.Figure()
            fig.add_trace(
                go.Scatter(
                    x=df_hist["step"],
                    y=df_hist["predicted_price_lacs"],
                    mode="lines+markers",
                    line=dict(color="#0D9488", width=3, shape="spline"),
                    marker=dict(size=8, color="#0B1F3A", line=dict(color="#FFFFFF", width=2)),
                    fill="tozeroy",
                    fillcolor="rgba(13, 148, 136, 0.12)",
                    customdata=list(zip(df_hist["label"], df_hist["city"], df_hist["predicted_price_inr"])),
                    hovertemplate=(
                        "<b>%{customdata[0]}</b><br>"
                        "City: %{customdata[1]}<br>"
                        "Value: ₹%{customdata[2]:,.0f} (%{y:.2f} Lakhs)<extra></extra>"
                    ),
                )
            )
            fig = _plotly_layout(fig, height=340, title="Your Prediction Trend (₹ Lakhs)")
            fig.update_layout(xaxis_title="Prediction Sequence", yaxis_title="Estimated Value (₹ Lakhs)")
            st.plotly_chart(fig, width="stretch")
        else:
            render_empty_state(
                "📈",
                "No prediction trend yet",
                "Generate your first Indian property valuation to visualize your personal price trend here.",
            )

    with chart_right:
        try:
            ds = get_dataset_summary()
            top_df = pd.DataFrame([{"City": k, "Listings": v} for k, v in list(ds["top_cities"].items())[:8]])
            fig2 = px.bar(
                top_df.sort_values("Listings", ascending=True),
                x="Listings", y="City", orientation="h",
                color="Listings",
                color_continuous_scale=[[0, "#94A3B8"], [0.5, "#1E3A5F"], [1, "#0D9488"]],
                text="Listings",
            )
            fig2.update_traces(textposition="outside")
            fig2 = _plotly_layout(fig2, height=340, title="Top Indian Cities in Dataset")
            fig2.update_layout(coloraxis_showscale=False, xaxis_title="Verified Listings", yaxis_title="")
            st.plotly_chart(fig2, width="stretch")
        except Exception as exc:
            st.warning(f"City summary chart unavailable: {exc}")

    st.markdown('<div class="hp-section-title">🕒 Recent Predictions</div>', unsafe_allow_html=True)
    if recent:
        table_rows = [
            {
                "ID": f"#{r['id']}",
                "Date & Time": format_timestamp(r["created_at"]),
                "City / Locality": f"{r['locality']}, {r['city']}",
                "Config": f"{int(r['bhk_no'])} {r['bhk_or_rk']}",
                "Area": f"{float(r['square_ft']):,.0f} Sq. Ft.",
                "Rate / Sq. Ft.": format_inr(r["price_per_sqft"]),
                "Predicted (₹)": format_inr(r["predicted_price_inr"]),
                "Lakhs / Cr": format_inr_compact(r["predicted_price_inr"]),
            }
            for r in recent[:6]
        ]
        st.dataframe(pd.DataFrame(table_rows), width="stretch", hide_index=True)
    else:
        col_e1, col_e2 = st.columns([3, 1])
        with col_e1:
            st.info("No saved valuations yet. Click **New Prediction** to estimate your first Indian home price.")
        with col_e2:
            if st.button("Predict Now →", key="dash_empty_cta", type="primary", width="stretch"):
                st.session_state["current_page"] = "Predict Price"
                st.rerun()
