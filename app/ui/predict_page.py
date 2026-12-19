import plotly.graph_objects as go
import streamlit as st
from typing import Dict, Any

from config.settings import (
    CONFIG_TYPE_LABELS,
    CONFIG_TYPE_OPTIONS,
    DEFAULT_INDIAN_PROPERTY,
    POSSESSION_LABELS,
    POSSESSION_OPTIONS,
    POSTED_BY_LABELS,
    POSTED_BY_OPTIONS,
    TRANSACTION_LABELS,
    TRANSACTION_OPTIONS,
)
from core.database import DatabaseError, save_prediction
from core.ml_service import (
    ModelLoadError,
    get_cities_for_state,
    get_location_catalog,
    get_states_list,
    predict_indian_house_price,
)
from core.pdf_service import generate_prediction_pdf
from core.utils import (
    escape_html,
    format_inr,
    format_inr_compact,
    validate_indian_property_inputs,
)
from ui.components import render_page_header


def _render_result_section(result: Dict[str, Any], user: Dict[str, Any], is_preview: bool = False) -> None:
    pred_inr = result["predicted_price_inr"]
    pred_lacs = result["predicted_price_lacs"]
    lower_inr = result["lower_inr"]
    upper_inr = result["upper_inr"]
    ppsqft = result["price_per_sqft"]
    inputs = result["inputs"]
    prop_label = result.get("property_label") or f"{inputs['bhk_no']} {inputs['bhk_or_rk']} in {inputs['locality']}, {inputs['city']}"
    pred_id = result.get("id")
    model_name = result.get("model_name", "Indian ML Ensemble")

    status_tag = (
        f"Saved as Record #{pred_id}" if pred_id else "Instant Default Estimate (click Predict to save)"
    )

    st.markdown(
        f'<div class="hp-result-card">'
        f'<div class="hp-result-label">Estimated Market Value • {escape_html(prop_label)}</div>'
        f'<div class="hp-result-price">{escape_html(format_inr(pred_inr))}</div>'
        f'<div style="display:flex;flex-wrap:wrap;gap:0.45rem;margin:0.45rem 0;">'
        f'<span class="hp-result-compact">{escape_html(format_inr_compact(pred_inr))}</span>'
        f'<span class="hp-result-compact">₹{pred_lacs:,.2f} Lakhs</span>'
        f'<span class="hp-result-compact">{escape_html(format_inr(ppsqft))} / Sq. Ft.</span>'
        f'</div>'
        f'<div class="hp-result-meta">'
        f'Estimated Market Range: '
        f'<b style="color:#FFFFFF;">{escape_html(format_inr_compact(lower_inr))}</b> – '
        f'<b style="color:#FFFFFF;">{escape_html(format_inr_compact(upper_inr))}</b><br/>'
        f'Engine: <b style="color:#CCFBF1;">{escape_html(model_name)}</b> • '
        f'<b style="color:#5EEAD4;">{escape_html(status_tag)}</b>'
        f'</div>'
        f'</div>',
        unsafe_allow_html=True,
    )

    st.caption(
        "ℹ️ **Disclaimer:** This is an **estimated market value in INR** trained on Indian property listings "
        "(`dataset/train.csv`), **not a guaranteed selling price**, circle rate, or legal appraisal."
    )

    possession_lbl = "Ready to Move" if inputs["ready_to_move"] == 1 else "Under Construction"
    rera_lbl = "RERA Approved" if inputs["rera"] == 1 else "Non-RERA"
    txn_lbl = "Resale" if inputs["resale"] == 1 else "New Booking"

    m1, m2, m3, m4 = st.columns(4, gap="small")
    cards = [
        ("Location", f"{inputs['locality']}, {inputs['city']}"),
        ("Configuration", f"{inputs['bhk_no']} {inputs['bhk_or_rk']} • {inputs['square_ft']:,.0f} Sq. Ft."),
        ("Status & RERA", f"{possession_lbl} • {rera_lbl}"),
        ("Transaction", f"{txn_lbl} • {inputs['posted_by']}"),
    ]
    for col, (lbl, val) in zip([m1, m2, m3, m4], cards):
        with col:
            st.markdown(
                f'<div class="hp-metric-strip">'
                f'<div class="hp-metric-strip-label">{escape_html(lbl)}</div>'
                f'<div class="hp-metric-strip-val" style="font-size:0.9rem;">{escape_html(val)}</div>'
                f'</div>',
                unsafe_allow_html=True,
            )

    st.markdown("<div style='height:0.65rem;'></div>", unsafe_allow_html=True)

    col_chart, col_actions = st.columns([1.45, 1.0], gap="medium")
    with col_chart:
        city_med = result.get("city_median_lacs") or 62.0
        gauge_max = max(float(city_med) * 3.0, float(pred_lacs) * 1.35, 100.0)
        fig = go.Figure(
            go.Indicator(
                mode="gauge+number+delta",
                value=pred_lacs,
                delta={
                    "reference": float(city_med),
                    "valueformat": ".1f",
                    "suffix": f" L vs {inputs['city']} median",
                    "increasing": {"color": "#0D9488"},
                    "decreasing": {"color": "#1E3A5F"},
                },
                number={"prefix": "₹", "suffix": " L", "valueformat": ".2f", "font": {"size": 25, "color": "#0B1F3A"}},
                title={"text": f"Benchmark vs. {inputs['city']} Median (₹{city_med:.1f} Lakhs)", "font": {"size": 13, "color": "#475569"}},
                gauge={
                    "axis": {"range": [0, gauge_max], "tickcolor": "#64748B"},
                    "bar": {"color": "#0D9488"},
                    "bgcolor": "#F1F5F9",
                    "steps": [
                        {"range": [0, float(city_med)], "color": "#E2E8F0"},
                        {"range": [float(city_med), gauge_max], "color": "#CCFBF1"},
                    ],
                    "threshold": {
                        "line": {"color": "#0B1F3A", "width": 3},
                        "thickness": 0.75,
                        "value": float(city_med),
                    },
                },
            )
        )
        fig.update_layout(
            height=255,
            margin=dict(l=22, r=22, t=42, b=14),
            paper_bgcolor="#FFFFFF",
            font=dict(family="Inter"),
        )
        st.plotly_chart(fig, width="stretch")

    with col_actions:
        with st.container(border=True):
            st.markdown("#### Valuation Report & Actions")
            st.caption(
                "Download a professional Indian property valuation PDF with INR price, "
                "Lakhs/Crores summary, rate per Sq. Ft., and RERA/possession specs."
            )
            if not is_preview:
                pdf_bytes = generate_prediction_pdf(
                    prediction=result,
                    user_name=user.get("full_name", "User"),
                    user_email=user.get("email", ""),
                    property_label=prop_label,
                    prediction_id=pred_id,
                )
                st.download_button(
                    label="📄  Download Valuation PDF",
                    data=pdf_bytes,
                    file_name=f"HomePriceAI_India_Report_{pred_id or 'estimate'}.pdf",
                    mime="application/pdf",
                    width="stretch",
                    key=f"dl_pdf_{pred_id or 'preview'}",
                )
            else:
                st.info("Click **Predict House Price** above to save this estimate to your history and download its PDF report.")
            if st.button("🗂️  View Prediction History", key="goto_hist_from_pred", width="stretch"):
                st.session_state["current_page"] = "History"
                st.rerun()


def render_predict_page(user: Dict[str, Any]) -> None:
    """Render the clean Indian Real Estate House Price Prediction page."""
    render_page_header(
        eyebrow="Indian Valuation Engine",
        title="Predict House Price",
        subtitle="Select your Indian State, City, Locality, and flat/house details for an instant INR (₹) valuation.",
        badge_text="Genuine Indian Dataset",
    )

    try:
        catalog = get_location_catalog()
        states = get_states_list()
    except ModelLoadError as exc:
        st.error(f"Model Error: {exc}")
        return

    if not catalog or not states:
        st.error("Indian city catalog is unavailable. Please run 'python train_indian_model.py'.")
        return

    # Cascading State -> City -> Locality selectors (outside form so dependent options update instantly)
    default_city = DEFAULT_INDIAN_PROPERTY["city"]
    default_state = catalog.get(default_city, {}).get("state", states[0])
    default_state_idx = states.index(default_state) if default_state in states else 0

    loc_c1, loc_c2, loc_c3 = st.columns(3, gap="medium")
    with loc_c1:
        selected_state = st.selectbox(
            "🗺️ State / UT",
            options=states,
            index=default_state_idx,
            key="in_state",
            help="Indian states supported by the trained dataset.",
        )
    cities_in_state = get_cities_for_state(selected_state)
    default_city_idx = cities_in_state.index(default_city) if default_city in cities_in_state else 0
    with loc_c2:
        selected_city = st.selectbox(
            "🏙️ City",
            options=cities_in_state,
            index=default_city_idx,
            key=f"in_city_{selected_state}",
            help="Cities with at least 25 verified listings in the training dataset.",
        )
    city_info = catalog[selected_city]
    city_localities = list(city_info["localities"].keys()) + ["Other / Custom Locality"]
    with loc_c3:
        selected_loc_choice = st.selectbox(
            "📍 Locality / Area",
            options=city_localities,
            index=0,
            key=f"in_loc_{selected_city}",
            help="Top localities from the real Indian housing dataset (or choose Other to type a locality).",
        )

    if selected_loc_choice == "Other / Custom Locality":
        locality = st.text_input(
            "Enter Locality / Area Name",
            value=city_localities[0] if len(city_localities) > 1 else selected_city,
            max_chars=80,
            key="in_custom_loc",
        ).strip() or selected_city
    else:
        locality = selected_loc_choice

    st.caption(
        f"**{selected_city}, {selected_state}** market snapshot: **{city_info['count']:,}** listings • "
        f"Median price **{format_inr_compact(city_info['median_price_lacs'] * 1e5)}** • "
        f"Median rate **{format_inr(city_info['median_ppsqft'])} / Sq. Ft.**"
    )

    # Property Details Form (ONLY features genuinely supported by dataset/train.csv!)
    with st.form("indian_prediction_form"):
        c1, c2 = st.columns(2, gap="large")
        with c1:
            bhk_no = st.slider(
                "🛏️ BHK (Bedrooms)",
                min_value=1,
                max_value=6,
                value=int(DEFAULT_INDIAN_PROPERTY["bhk_no"]),
                step=1,
                help="Number of bedrooms (dataset median: 2 BHK).",
            )
            default_sqft = int(min(max(city_info.get("median_sqft", 1175), 350), 5000))
            square_ft = st.number_input(
                "📐 Built-up Area (Sq. Ft.)",
                min_value=200,
                max_value=15000,
                value=default_sqft,
                step=50,
                help="Total built-up / super built-up area in square feet.",
            )
            bhk_or_rk = st.selectbox(
                "🏠 Configuration Type",
                options=CONFIG_TYPE_OPTIONS,
                index=0,
                format_func=lambda x: CONFIG_TYPE_LABELS[x],
            )

        with c2:
            ready_to_move = st.selectbox(
                "🏗️ Possession Status",
                options=POSSESSION_OPTIONS,
                index=0,
                format_func=lambda x: POSSESSION_LABELS[x],
            )
            rera = st.selectbox(
                "✅ RERA Approved Project?",
                options=[1, 0],
                index=1,
                format_func=lambda x: "Yes — RERA Registered" if x == 1 else "No / Not Specified",
                help="Whether the project is registered under India's Real Estate Regulatory Authority (RERA).",
            )
            resale = st.selectbox(
                "🔁 Transaction Type",
                options=TRANSACTION_OPTIONS,
                index=0,
                format_func=lambda x: TRANSACTION_LABELS[x],
            )

        f1, f2 = st.columns([1.0, 1.3], gap="medium")
        with f1:
            posted_by = st.selectbox(
                "👤 Listed / Posted By",
                options=POSTED_BY_OPTIONS,
                index=0,
                format_func=lambda x: POSTED_BY_LABELS[x],
            )
        with f2:
            property_label = st.text_input(
                "🏷️ Property Name / Note (Optional)",
                placeholder=f"e.g., {bhk_no} {bhk_or_rk} in {locality}",
                max_chars=120,
            )

        st.caption(
            "Note: Only fields present in the genuine Indian dataset (`dataset/train.csv`) are used — "
            "unrecorded attributes like bathrooms, furnishing status, or building age are intentionally not fabricated."
        )

        submitted = st.form_submit_button(
            "🔮  Predict House Price (₹)",
            type="primary",
            width="stretch",
        )

    inputs = {
        "state": selected_state,
        "city": selected_city,
        "locality": locality,
        "bhk_no": bhk_no,
        "bhk_or_rk": bhk_or_rk,
        "square_ft": square_ft,
        "posted_by": posted_by,
        "rera": rera,
        "ready_to_move": ready_to_move,
        "resale": resale,
    }

    if submitted:
        ok, errors = validate_indian_property_inputs(inputs)
        if not ok:
            for err in errors:
                st.error(err)
            return
        try:
            with st.spinner("Running optimized Indian real estate ensemble..."):
                result = predict_indian_house_price(inputs)
                label_clean = (
                    (property_label or "").strip()
                    or f"{bhk_no} {bhk_or_rk} • {locality}, {selected_city}"
                )
                pred_id = save_prediction(
                    user_id=user["id"],
                    inputs=result["inputs"],
                    predicted_price_lacs=result["predicted_price_lacs"],
                    predicted_price_inr=result["predicted_price_inr"],
                    price_per_sqft=result["price_per_sqft"],
                    property_label=label_clean,
                    model_name=result["model_name"],
                )
                result["id"] = pred_id
                result["property_label"] = label_clean
                result["created_at"] = None
                st.session_state["last_prediction"] = result
            st.success(f"Estimate calculated and saved to your history as Record #{pred_id}.")
        except ModelLoadError as exc:
            st.error(f"Model Error: {exc}")
        except DatabaseError as exc:
            st.error(f"Storage Error: {exc}")
        except ValueError as exc:
            st.error(f"Validation Error: {exc}")
        except Exception as exc:
            st.error(f"Unexpected error: {exc}")

    last_pred = st.session_state.get("last_prediction")
    if last_pred:
        _render_result_section(last_pred, user, is_preview=False)
    else:
        try:
            preview = predict_indian_house_price(inputs)
            preview["property_label"] = f"{bhk_no} {bhk_or_rk} • {locality}, {selected_city}"
            _render_result_section(preview, user, is_preview=True)
        except Exception as exc:
            st.warning(f"Default preview unavailable: {exc}")
