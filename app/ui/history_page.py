import pandas as pd
import streamlit as st
from typing import Dict, Any

from core.database import delete_user_prediction, get_user_predictions
from core.pdf_service import generate_prediction_pdf
from core.utils import (
    escape_html,
    format_inr,
    format_inr_compact,
    format_timestamp,
    predictions_to_csv_bytes,
)
from ui.components import render_empty_state, render_kpi_card, render_page_header


def render_history_page(user: Dict[str, Any]) -> None:
    render_page_header(
        eyebrow="Personal Records",
        title="Prediction History",
        subtitle="Inspect, filter, export, or delete Indian property predictions saved exclusively to your account.",
        badge_text="Private & Isolated",
    )

    records = get_user_predictions(user["id"])

    if not records:
        render_empty_state(
            "🗂️",
            "No saved predictions yet",
            "Your Indian property valuations will be saved here with INR pricing, Lakhs/Crores summaries, and PDF/CSV downloads.",
        )
        col_a, col_b, col_c = st.columns([1.3, 1, 1.3])
        with col_b:
            if st.button("🏡  Make Your First Prediction", key="hist_empty_btn", type="primary", width="stretch"):
                st.session_state["current_page"] = "Predict Price"
                st.rerun()
        return

    prices = [float(r["predicted_price_inr"]) for r in records]
    c1, c2, c3, c4 = st.columns(4, gap="medium")
    with c1:
        render_kpi_card("Saved Records", f"{len(records):,}", "Owned by your account", "🗂️", "navy")
    with c2:
        render_kpi_card("Highest Estimate", format_inr_compact(max(prices)), format_inr(max(prices)), "⬆️", "teal")
    with c3:
        render_kpi_card("Lowest Estimate", format_inr_compact(min(prices)), format_inr(min(prices)), "⬇️", "navy")
    with c4:
        render_kpi_card("Average Estimate", format_inr_compact(sum(prices) / len(prices)), f"Across {len(records)} records", "📊", "teal")

    st.markdown("<div style='height:0.7rem;'></div>", unsafe_allow_html=True)

    all_cities = sorted({r["city"] for r in records})
    f1, f2, f3, f4 = st.columns([1.6, 1.2, 1.0, 1.0], gap="small")
    with f1:
        search = st.text_input("Search by locality, city, or ID", placeholder="e.g., Whitefield, #5, 3 BHK...", key="hist_search")
    with f2:
        city_filter = st.selectbox("Filter City", options=["All Cities"] + all_cities, key="hist_city_filter")
    with f3:
        sort_by = st.selectbox("Sort Order", options=["Newest First", "Oldest First", "Price: High → Low", "Price: Low → High"], key="hist_sort")
    with f4:
        st.markdown("<div style='height:1.68rem;'></div>", unsafe_allow_html=True)
        st.download_button(
            "⬇️  Export CSV",
            data=predictions_to_csv_bytes(records),
            file_name="HomePriceAI_India_History.csv",
            mime="text/csv",
            width="stretch",
            key="hist_export_csv",
        )

    filtered = list(records)
    if city_filter != "All Cities":
        filtered = [r for r in filtered if r["city"] == city_filter]
    if search.strip():
        q = search.strip().lower().lstrip("#")
        filtered = [
            r for r in filtered
            if q in str(r["id"]).lower()
            or q in (r.get("property_label") or "").lower()
            or q in (r.get("city") or "").lower()
            or q in (r.get("locality") or "").lower()
            or q in (r.get("state") or "").lower()
        ]

    if sort_by == "Oldest First":
        filtered.sort(key=lambda r: (r["created_at"], r["id"]))
    elif sort_by == "Price: High → Low":
        filtered.sort(key=lambda r: r["predicted_price_inr"], reverse=True)
    elif sort_by == "Price: Low → High":
        filtered.sort(key=lambda r: r["predicted_price_inr"])
    else:
        filtered.sort(key=lambda r: (r["created_at"], r["id"]), reverse=True)

    st.caption(f"Showing **{len(filtered)}** of **{len(records)}** prediction records.")

    if filtered:
        table_df = pd.DataFrame([
            {
                "ID": f"#{r['id']}",
                "Date & Time": format_timestamp(r["created_at"]),
                "City": r["city"],
                "Locality": r["locality"],
                "Config": f"{int(r['bhk_no'])} {r['bhk_or_rk']}",
                "Area (Sq. Ft.)": f"{float(r['square_ft']):,.0f}",
                "Predicted (₹)": format_inr(r["predicted_price_inr"]),
                "Lakhs / Cr": format_inr_compact(r["predicted_price_inr"]),
                "Rate / Sq. Ft.": format_inr(r["price_per_sqft"]),
                "Status": "Ready" if int(r["ready_to_move"]) == 1 else "Under Const.",
                "RERA": "Yes" if int(r["rera"]) == 1 else "No",
            }
            for r in filtered
        ])
        st.dataframe(table_df, width="stretch", hide_index=True)

        st.markdown('<div class="hp-section-title">🔎 Detailed Property Cards &amp; Management</div>', unsafe_allow_html=True)
        pending_del = st.session_state.get("pending_delete_id")

        for r in filtered:
            rid = r["id"]
            label_display = r["property_label"] or f"{r['bhk_no']} {r['bhk_or_rk']} • {r['locality']}, {r['city']}"
            header = (
                f"#{rid}  •  {label_display}  —  {format_inr(r['predicted_price_inr'])} "
                f"({format_inr_compact(r['predicted_price_inr'])})  |  {format_timestamp(r['created_at'])}"
            )
            with st.expander(header, expanded=(pending_del == rid)):
                d_left, d_right = st.columns([2.2, 1.0], gap="medium")
                with d_left:
                    pos_txt = "Ready to Move" if int(r["ready_to_move"]) == 1 else "Under Construction"
                    rera_txt = "RERA Approved" if int(r["rera"]) == 1 else "Non-RERA"
                    txn_txt = "Resale" if int(r["resale"]) == 1 else "New Booking"
                    st.markdown(
                        f'<div style="display:flex;flex-wrap:wrap;gap:0.45rem;margin-bottom:0.75rem;">'
                        f'<span class="hp-history-row-badge ocean">{escape_html(r["city"])}, {escape_html(r["state"])}</span>'
                        f'<span class="hp-history-row-badge">{escape_html(pos_txt)}</span>'
                        f'<span class="hp-history-row-badge">{escape_html(rera_txt)}</span>'
                        f'<span class="hp-history-row-badge">{escape_html(txn_txt)}</span>'
                        f'</div>',
                        unsafe_allow_html=True,
                    )
                    spec_df = pd.DataFrame([
                        {"Property Detail": "Locality", "Value": r["locality"], "Property Detail ": "Configuration", "Value ": f"{int(r['bhk_no'])} {r['bhk_or_rk']}"},
                        {"Property Detail": "Built-up Area", "Value": f"{float(r['square_ft']):,.0f} Sq. Ft.", "Property Detail ": "Rate / Sq. Ft.", "Value ": format_inr(r["price_per_sqft"])},
                        {"Property Detail": "Price (₹)", "Value": format_inr(r["predicted_price_inr"]), "Property Detail ": "Lakhs / Crores", "Value ": format_inr_compact(r["predicted_price_inr"])},
                        {"Property Detail": "Posted By", "Value": r["posted_by"], "Property Detail ": "Model Used", "Value ": r.get("model_name") or "Indian ML Ensemble"},
                    ])
                    st.dataframe(spec_df, width="stretch", hide_index=True)

                with d_right:
                    pdf_data = generate_prediction_pdf(
                        prediction=r,
                        user_name=user.get("full_name", "User"),
                        user_email=user.get("email", ""),
                        property_label=label_display,
                        prediction_id=rid,
                    )
                    st.download_button(
                        "📄  Download PDF",
                        data=pdf_data,
                        file_name=f"HomePriceAI_India_Report_{rid}.pdf",
                        mime="application/pdf",
                        key=f"hist_pdf_{rid}",
                        width="stretch",
                    )

                    if pending_del == rid:
                        st.warning("Delete this record permanently?")
                        yc, nc = st.columns(2)
                        with yc:
                            if st.button("Yes, Delete", key=f"confirm_del_{rid}", type="primary", width="stretch"):
                                deleted = delete_user_prediction(rid, user["id"])
                                st.session_state["pending_delete_id"] = None
                                if (st.session_state.get("last_prediction") or {}).get("id") == rid:
                                    st.session_state["last_prediction"] = None
                                if deleted:
                                    st.success(f"Deleted record #{rid}.")
                                    st.rerun()
                                else:
                                    st.error("Unable to delete record.")
                        with nc:
                            if st.button("Cancel", key=f"cancel_del_{rid}", width="stretch"):
                                st.session_state["pending_delete_id"] = None
                                st.rerun()
                    else:
                        if st.button("🗑️  Delete Record", key=f"del_btn_{rid}", width="stretch"):
                            st.session_state["pending_delete_id"] = rid
                            st.rerun()
    else:
        st.info("No records match your current search or filter.")
