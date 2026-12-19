import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from typing import Dict, Any

from config.settings import TARGET_COL
from core.database import get_user_predictions
from core.ml_service import get_dataset_summary, get_model_metrics, load_dataset
from core.utils import format_inr, format_inr_compact
from ui.components import render_empty_state, render_kpi_card, render_page_header


def _style_fig(fig: go.Figure, title: str, height: int = 380) -> go.Figure:
    fig.update_layout(
        title=dict(text=title, font=dict(size=14, color="#0B1F3A", family="Inter")),
        height=height,
        margin=dict(l=18, r=18, t=46, b=20),
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#F8FAFC",
        font=dict(family="Inter", color="#334155", size=12),
        hoverlabel=dict(bgcolor="#0B1F3A", font_color="#FFFFFF", font_family="Inter"),
        xaxis=dict(gridcolor="#E2E8F0", zeroline=False),
        yaxis=dict(gridcolor="#E2E8F0", zeroline=False),
    )
    return fig


def render_analytics_page(user: Dict[str, Any]) -> None:
    render_page_header(
        eyebrow="Indian Market & Model Intelligence",
        title="Analytics & Visualizations",
        subtitle="Explore real Indian property price distributions, city comparisons, geo map, and ML benchmark metrics.",
        badge_text="INR (₹) Analytics",
    )

    try:
        df = load_dataset().copy()
        ds = get_dataset_summary()
        metrics = get_model_metrics()
    except Exception as exc:
        st.error(f"Could not load Indian analytics data: {exc}")
        return

    k1, k2, k3, k4 = st.columns(4, gap="medium")
    with k1:
        render_kpi_card("Cleaned Listings", f"{ds['rows']:,}", f"{ds['cities']} cities • {ds['localities']:,} localities", "🗄️", "navy")
    with k2:
        render_kpi_card("Median Property Price", format_inr_compact(ds["median_inr"]), f"Median rate: {format_inr(ds['median_ppsqft'])}/Sq.Ft.", "₹", "teal")
    with k3:
        if metrics:
            gain = (metrics["r2_score"] - metrics["baseline_r2"]) * 100
            render_kpi_card("Holdout R² Score", f"{metrics['r2_score']:.4f}", f"vs {metrics['baseline_r2']:.4f} baseline (+{gain:.2f} pts)", "🎯", "navy")
        else:
            render_kpi_card("Holdout R² Score", "N/A", "Run training script", "🎯", "navy")
    with k4:
        if metrics:
            render_kpi_card("Test MAE / RMSE", f"₹{metrics['mae_lacs']:.1f} L", f"RMSE: ₹{metrics['rmse_lacs']:.1f} L • Log-R²: {metrics['r2_log_score']:.3f}", "📐", "teal")
        else:
            render_kpi_card("Test Error", "N/A", "Run training script", "📐", "teal")

    st.markdown("<div style='height:0.7rem;'></div>", unsafe_allow_html=True)

    tab_dist, tab_geo, tab_model, tab_user = st.tabs([
        "📊  Price Distribution (₹)",
        "🗺️  Indian Cities & Map",
        "🤖  Model Insights & Audit",
        "📈  Your Prediction Trends",
    ])

    # ---------- TAB 1: Price Distribution ----------
    with tab_dist:
        c_left, c_right = st.columns(2, gap="medium")
        with c_left:
            # Cap chart display at ₹4 Cr (400 L) so distribution bulk reads crisply
            dist_sub = df[df[TARGET_COL] <= 400]
            fig_hist = px.histogram(dist_sub, x=TARGET_COL, nbins=45, color_discrete_sequence=["#0D9488"], opacity=0.88)
            med_l = ds["median_lacs"]
            fig_hist.add_vline(
                x=med_l, line_dash="dash", line_color="#0B1F3A", line_width=2,
                annotation_text=f"Median: ₹{med_l:.1f} L", annotation_position="top right",
            )
            fig_hist = _style_fig(fig_hist, "Indian Property Price Distribution (₹0 – ₹4 Cr)")
            fig_hist.update_layout(xaxis_title="Listing Price (₹ Lakhs)", yaxis_title="Number of Properties")
            st.plotly_chart(fig_hist, width="stretch")

        with c_right:
            bhk_sub = df[(df["BHK_NO."] <= 5) & (df[TARGET_COL] <= 500)].copy()
            bhk_sub["BHK"] = bhk_sub["BHK_NO."].astype(int).astype(str) + " BHK"
            fig_box = px.box(
                bhk_sub, x="BHK", y=TARGET_COL, color="BHK",
                category_orders={"BHK": ["1 BHK", "2 BHK", "3 BHK", "4 BHK", "5 BHK"]},
                color_discrete_sequence=["#0B1F3A", "#0D9488", "#1E3A5F", "#14B8A6", "#64748B"],
            )
            fig_box = _style_fig(fig_box, "Price Distribution by BHK Configuration (₹ Lakhs)")
            fig_box.update_layout(xaxis_title="", yaxis_title="Price (₹ Lakhs)", showlegend=False)
            st.plotly_chart(fig_box, width="stretch")

        # RERA & Possession & Posted By comparison
        r1, r2, r3 = st.columns(3, gap="medium")
        with r1:
            rera_df = df.groupby("RERA", as_index=False)["price_per_sqft"].median()
            rera_df["Status"] = rera_df["RERA"].map({0: "Non-RERA", 1: "RERA Approved"})
            fig_rera = px.bar(rera_df, x="Status", y="price_per_sqft", color="Status",
                              text=[f"₹{v:,.0f}" for v in rera_df["price_per_sqft"]],
                              color_discrete_sequence=["#1E3A5F", "#0D9488"])
            fig_rera.update_traces(textposition="outside")
            fig_rera = _style_fig(fig_rera, "Median Rate by RERA (₹/Sq.Ft.)", height=310)
            fig_rera.update_layout(showlegend=False, xaxis_title="", yaxis_title="₹ / Sq. Ft.")
            st.plotly_chart(fig_rera, width="stretch")
        with r2:
            pos_df = df.groupby("READY_TO_MOVE", as_index=False)["price_per_sqft"].median()
            pos_df["Possession"] = pos_df["READY_TO_MOVE"].map({0: "Under Construction", 1: "Ready to Move"})
            fig_pos = px.bar(pos_df, x="Possession", y="price_per_sqft", color="Possession",
                             text=[f"₹{v:,.0f}" for v in pos_df["price_per_sqft"]],
                             color_discrete_sequence=["#64748B", "#0D9488"])
            fig_pos.update_traces(textposition="outside")
            fig_pos = _style_fig(fig_pos, "Median Rate by Possession (₹/Sq.Ft.)", height=310)
            fig_pos.update_layout(showlegend=False, xaxis_title="", yaxis_title="₹ / Sq. Ft.")
            st.plotly_chart(fig_pos, width="stretch")
        with r3:
            pb_df = df.groupby("POSTED_BY", as_index=False)[TARGET_COL].median()
            fig_pb = px.bar(pb_df, x="POSTED_BY", y=TARGET_COL, color="POSTED_BY",
                            text=[f"₹{v:.0f}L" for v in pb_df[TARGET_COL]],
                            color_discrete_sequence=["#0B1F3A", "#0D9488", "#1E3A5F"])
            fig_pb.update_traces(textposition="outside")
            fig_pb = _style_fig(fig_pb, "Median Price by Lister (₹ Lakhs)", height=310)
            fig_pb.update_layout(showlegend=False, xaxis_title="", yaxis_title="Median ₹ Lakhs")
            st.plotly_chart(fig_pb, width="stretch")

    # ---------- TAB 2: Top Indian Cities & Geographic Map ----------
    with tab_geo:
        top15_names = df["city"].value_counts().head(15).index.tolist()
        city_stats = (
            df[df["city"].isin(top15_names)]
            .groupby("city", as_index=False)
            .agg(median_lacs=(TARGET_COL, "median"), median_ppsqft=("price_per_sqft", "median"), count=("city", "size"))
            .sort_values("median_ppsqft", ascending=True)
        )

        g1, g2 = st.columns([1.15, 1.0], gap="medium")
        with g1:
            fig_city = px.bar(
                city_stats, x="median_ppsqft", y="city", orientation="h",
                color="median_ppsqft",
                text=[f"₹{v:,.0f}/sqft" for v in city_stats["median_ppsqft"]],
                color_continuous_scale=[[0, "#94A3B8"], [0.5, "#1E3A5F"], [1, "#0D9488"]],
            )
            fig_city.update_traces(textposition="outside")
            fig_city = _style_fig(fig_city, "Top 15 Indian Cities — Median Rate (₹ / Sq. Ft.)", height=440)
            fig_city.update_layout(xaxis_title="Median ₹ / Sq. Ft.", yaxis_title="", coloraxis_showscale=False)
            st.plotly_chart(fig_city, width="stretch")

        with g2:
            geo_sample = df.sample(min(3000, len(df)), random_state=42)
            fig_map = px.scatter(
                geo_sample, x="lon", y="lat",
                color="price_per_sqft",
                range_color=[2000, 22000],
                hover_data={"city": True, "locality": True, TARGET_COL: ":.1f", "BHK_NO.": True},
                color_continuous_scale="Tealgrn",
                opacity=0.65,
            )
            fig_map = _style_fig(fig_map, "India Property Rate Map (Corrected Coordinates)", height=440)
            fig_map.update_layout(xaxis_title="Longitude (°E)", yaxis_title="Latitude (°N)", coloraxis_colorbar_title="₹/Sq.Ft.")
            st.plotly_chart(fig_map, width="stretch")

        # City median total price bar
        city_price = city_stats.sort_values("median_lacs", ascending=False)
        fig_cp = px.bar(
            city_price, x="city", y="median_lacs",
            color="median_lacs",
            text=[f"₹{v:.1f}L" for v in city_price["median_lacs"]],
            color_continuous_scale=[[0, "#1E3A5F"], [1, "#0D9488"]],
        )
        fig_cp.update_traces(textposition="outside")
        fig_cp = _style_fig(fig_cp, "Median Total Property Price Across Top 15 Indian Cities (₹ Lakhs)", height=350)
        fig_cp.update_layout(xaxis_title="", yaxis_title="Median Price (₹ Lakhs)", coloraxis_showscale=False)
        st.plotly_chart(fig_cp, width="stretch")

    # ---------- TAB 3: Model Comparison & Data Audit ----------
    with tab_model:
        if not metrics:
            st.warning("Model comparison report not found. Run `python train_indian_model.py`.")
        else:
            audit = metrics["data_audit"]
            st.markdown("#### 1. Data Quality Audit (`dataset/train.csv`)")
            st.dataframe(pd.DataFrame([{
                "Raw Listings": f"{audit['raw_rows']:,}",
                "Exact Duplicates Removed": f"{audit['exact_duplicates_removed']:,}",
                "Impossible Area Typos": f"{audit['invalid_sqft_removed']:,}",
                "Extreme Price Typos": f"{audit['extreme_price_removed']:,}",
                "Extreme BHK Typos": f"{audit['extreme_bhk_removed']:,}",
                "Swapped/Bad Coords Fixed": f"{audit['geocodes_repaired']:,}",
                "Clean Rows Retained": f"{audit['clean_rows']:,} ({audit['retained_pct']}%)",
            }]), width="stretch", hide_index=True)

            st.markdown("#### 2. Baseline vs. Optimized Model Comparison (Untouched 20% Test Set)")
            st.caption("R² is explained variance in regression (not classification accuracy). Both Rupee-space R² and Log-Price R² are reported transparently.")
            cmp_rows = []
            for m in metrics["all_models"]:
                is_best = m["name"] == metrics["model_name"]
                cmp_rows.append({
                    "Model": f"🏆 {m['name']}" if is_best else m["name"],
                    "5-Fold CV R²": f"{m['cv_r2_mean']:.4f}" if m.get("cv_r2_mean") is not None else "—",
                    "Test R² (₹)": f"{m['test_r2']:.4f}",
                    "Test Log-R²": f"{m['test_r2_log']:.4f}",
                    "Test RMSE (₹ L)": f"₹{m['test_rmse_lacs']:.2f} L",
                    "Test MAE (₹ L)": f"₹{m['test_mae_lacs']:.2f} L",
                    "MAPE": f"{m['test_mape_pct']:.1f}%",
                })
            st.dataframe(pd.DataFrame(cmp_rows), width="stretch", hide_index=True)

            cmp_df = pd.DataFrame(metrics["all_models"]).sort_values("test_r2_log", ascending=True)
            fig_cmp = px.bar(
                cmp_df, x="test_r2_log", y="name", orientation="h",
                text=[f"{v:.4f}" for v in cmp_df["test_r2_log"]],
                color="test_r2_log",
                color_continuous_scale=[[0, "#94A3B8"], [0.5, "#1E3A5F"], [1, "#0D9488"]],
            )
            fig_cmp.update_traces(textposition="outside")
            fig_cmp = _style_fig(fig_cmp, "Log-Price Test R² Comparison Across Algorithms", height=320)
            fig_cmp.update_layout(xaxis_title="Untouched Test Log-R²", yaxis_title="", coloraxis_showscale=False,
                                  xaxis_range=[max(0.7, float(cmp_df["test_r2_log"].min()) - 0.05), 1.0])
            st.plotly_chart(fig_cmp, width="stretch")

            if metrics.get("honest_note"):
                st.warning(f"**Honest Accuracy Note:** {metrics['honest_note']}")

            m_left, m_right = st.columns([1.15, 1.0], gap="medium")
            with m_left:
                if not metrics["feature_importance"].empty:
                    imp_df = metrics["feature_importance"].sort_values("importance", ascending=True)
                    fig_imp = px.bar(
                        imp_df, x="importance", y="feature", orientation="h",
                        text=[f"{v * 100:.1f}%" for v in imp_df["importance"]],
                        color="importance",
                        color_continuous_scale=[[0, "#94A3B8"], [0.5, "#1E3A5F"], [1, "#0D9488"]],
                    )
                    fig_imp.update_traces(textposition="outside")
                    fig_imp = _style_fig(fig_imp, "Top Feature Importances", height=440)
                    fig_imp.update_layout(xaxis_title="Relative Importance", yaxis_title="", coloraxis_showscale=False)
                    st.plotly_chart(fig_imp, width="stretch")
            with m_right:
                act = np.array(metrics["sample_actual_lacs"])
                prd = np.array(metrics["sample_pred_lacs"])
                cap_mask = (act <= 450) & (prd <= 450)
                act, prd = act[cap_mask], prd[cap_mask]
                max_ax = float(max(np.max(act), np.max(prd))) * 1.03 if len(act) else 100
                fig_ap = go.Figure()
                fig_ap.add_trace(go.Scatter(
                    x=act, y=prd, mode="markers", name="Holdout Listings",
                    marker=dict(color="#0D9488", size=6, opacity=0.55),
                    hovertemplate="Actual: ₹%{x:.1f}L<br>Predicted: ₹%{y:.1f}L<extra></extra>",
                ))
                fig_ap.add_trace(go.Scatter(
                    x=[0, max_ax], y=[0, max_ax], mode="lines", name="Perfect Fit",
                    line=dict(color="#0B1F3A", dash="dash", width=2),
                ))
                fig_ap = _style_fig(fig_ap, "Actual vs. Predicted (Holdout, ≤₹4.5 Cr)", height=440)
                fig_ap.update_layout(xaxis_title="Actual Price (₹ Lakhs)", yaxis_title="Predicted Price (₹ Lakhs)",
                                     legend=dict(orientation="h", y=1.06, x=0))
                st.plotly_chart(fig_ap, width="stretch")

    # ---------- TAB 4: User Trends ----------
    with tab_user:
        user_records = get_user_predictions(user["id"])
        if not user_records:
            render_empty_state(
                "📈",
                "No personal prediction trends yet",
                "Save a few Indian property estimates on the Predict Price page to visualize your trend and city breakdown here.",
            )
        else:
            udf = pd.DataFrame(user_records).sort_values(["created_at", "id"])
            udf["seq"] = range(1, len(udf) + 1)
            u1, u2 = st.columns([1.4, 1.0], gap="medium")
            with u1:
                fig_t = go.Figure()
                fig_t.add_trace(go.Scatter(
                    x=udf["seq"], y=udf["predicted_price_lacs"],
                    mode="lines+markers", name="Your Estimate",
                    line=dict(color="#0D9488", width=3),
                    marker=dict(size=9, color="#0B1F3A", line=dict(color="#FFFFFF", width=2)),
                    fill="tozeroy", fillcolor="rgba(13, 148, 136, 0.12)",
                ))
                fig_t.add_hline(y=ds["median_lacs"], line_dash="dot", line_color="#1E3A5F",
                                annotation_text=f"India Median (₹{ds['median_lacs']:.1f} L)")
                fig_t = _style_fig(fig_t, "Your Saved Estimates vs. Market Median (₹ Lakhs)", height=360)
                fig_t.update_layout(xaxis_title="Prediction #", yaxis_title="Price (₹ Lakhs)")
                st.plotly_chart(fig_t, width="stretch")
            with u2:
                cg = udf.groupby("city", as_index=False)["predicted_price_lacs"].agg(avg_l="mean", count="count")
                fig_uc = px.bar(
                    cg, x="city", y="avg_l", color="city",
                    text=[f"₹{v:.1f}L (n={c})" for v, c in zip(cg["avg_l"], cg["count"])],
                    color_discrete_sequence=["#0B1F3A", "#0D9488", "#1E3A5F", "#14B8A6", "#64748B"],
                )
                fig_uc.update_traces(textposition="outside")
                fig_uc = _style_fig(fig_uc, "Your Avg. Estimate by Indian City", height=360)
                fig_uc.update_layout(showlegend=False, xaxis_title="", yaxis_title="Avg ₹ Lakhs")
                st.plotly_chart(fig_uc, width="stretch")
