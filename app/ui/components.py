import streamlit as st
from typing import Dict, Any

from config.settings import APP_NAME, APP_TAGLINE
from core.auth import logout_session
from core.ml_service import load_ml_artifacts
from core.utils import escape_html


BRAND_LOGO_SVG = (
    '<svg width="22" height="22" viewBox="0 0 24 24" fill="none" '
    'xmlns="http://www.w3.org/2000/svg">'
    '<path d="M3 10.5L12 3L21 10.5V20C21 20.5523 20.5523 21 20 21H4C3.44772 21 3 20.5523 3 20V10.5Z" '
    'stroke="#FFFFFF" stroke-width="2" stroke-linejoin="round"/>'
    '<path d="M8 16.5L11 13.5L13.5 15.5L16.5 11.5" '
    'stroke="#CCFBF1" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"/>'
    '</svg>'
)

NAV_ITEMS = [
    ("Dashboard", "📊  Dashboard"),
    ("Predict Price", "🏡  Predict Price"),
    ("History", "🗂️  Prediction History"),
    ("Analytics", "📈  Analytics & Insights"),
]


def render_page_header(eyebrow: str, title: str, subtitle: str, badge_text: str = "") -> None:
    badge_html = f'<div class="hp-badge">{escape_html(badge_text)}</div>' if badge_text else ""
    st.markdown(
        f'<div class="hp-page-header">'
        f'<div>'
        f'<div class="hp-eyebrow">{escape_html(eyebrow)}</div>'
        f'<h1 class="hp-page-title">{escape_html(title)}</h1>'
        f'<div class="hp-page-subtitle">{escape_html(subtitle)}</div>'
        f'</div>'
        f'{badge_html}'
        f'</div>',
        unsafe_allow_html=True,
    )


def render_kpi_card(label: str, value: str, subtitle: str, icon: str, accent: str = "teal") -> None:
    card_cls = "hp-kpi-card navy-accent" if accent == "navy" else "hp-kpi-card"
    icon_cls = "hp-kpi-icon navy" if accent == "navy" else "hp-kpi-icon"
    st.markdown(
        f'<div class="{card_cls}">'
        f'<div class="hp-kpi-top">'
        f'<span class="hp-kpi-label">{escape_html(label)}</span>'
        f'<span class="{icon_cls}">{escape_html(icon)}</span>'
        f'</div>'
        f'<div class="hp-kpi-value">{escape_html(value)}</div>'
        f'<div class="hp-kpi-sub">{escape_html(subtitle)}</div>'
        f'</div>',
        unsafe_allow_html=True,
    )


def render_empty_state(icon: str, title: str, description: str) -> None:
    st.markdown(
        f'<div class="hp-empty-state">'
        f'<div class="hp-empty-icon">{escape_html(icon)}</div>'
        f'<div class="hp-empty-title">{escape_html(title)}</div>'
        f'<div class="hp-empty-text">{escape_html(description)}</div>'
        f'</div>',
        unsafe_allow_html=True,
    )


def _initials(name: str) -> str:
    parts = [p for p in (name or "U").strip().split() if p]
    if len(parts) >= 2:
        return (parts[0][0] + parts[-1][0]).upper()
    return (parts[0][:2]).upper()


def render_sidebar(user: Dict[str, Any]) -> str:
    with st.sidebar:
        st.markdown(
            f'<div class="hp-brand-box">'
            f'<div class="hp-brand-icon">{BRAND_LOGO_SVG}</div>'
            f'<div>'
            f'<div class="hp-brand-title">{escape_html(APP_NAME)}</div>'
            f'<div class="hp-brand-sub">Indian Real Estate AI</div>'
            f'</div>'
            f'</div>',
            unsafe_allow_html=True,
        )

        st.markdown(
            '<div style="font-size:0.68rem;font-weight:700;letter-spacing:0.1em;'
            'text-transform:uppercase;color:#64748B;margin:0.2rem 0 0.45rem 0.25rem;">'
            'Workspace</div>',
            unsafe_allow_html=True,
        )

        current_page = st.session_state.get("current_page", "Dashboard")
        for page_key, label in NAV_ITEMS:
            is_active = current_page == page_key
            if st.button(
                label,
                key=f"nav_{page_key}",
                type="primary" if is_active else "secondary",
                width="stretch",
            ):
                st.session_state["current_page"] = page_key
                st.session_state["pending_delete_id"] = None
                st.rerun()

        st.markdown("<hr/>", unsafe_allow_html=True)

        try:
            active_bundle = load_ml_artifacts()
            engine_lbl = active_bundle.get("name", "Indian ML Ensemble")
        except Exception:
            engine_lbl = "Indian ML Pipeline"

        st.markdown(
            f'<div class="hp-sidebar-meta">'
            f'<b style="color:#CCFBF1;">Active Model</b><br/>'
            f'{escape_html(engine_lbl)}<br/>'
            f'Currency: INR (₹ Lakhs / Cr)'
            f'</div>',
            unsafe_allow_html=True,
        )

        initials = _initials(user.get("full_name", "User"))
        st.markdown(
            f'<div class="hp-user-card">'
            f'<div class="hp-avatar">{escape_html(initials)}</div>'
            f'<div style="min-width:0;flex:1;">'
            f'<div class="hp-user-name">{escape_html(user.get("full_name", "User"))}</div>'
            f'<div class="hp-user-email">{escape_html(user.get("email", ""))}</div>'
            f'</div>'
            f'</div>',
            unsafe_allow_html=True,
        )

        if st.button("🚪  Sign Out", key="btn_sidebar_logout", width="stretch"):
            logout_session(st.session_state)
            st.rerun()

        st.markdown(
            f'<div style="font-size:0.68rem;color:#64748B;text-align:center;margin-top:0.6rem;">'
            f'{escape_html(APP_TAGLINE)}</div>',
            unsafe_allow_html=True,
        )

    return st.session_state.get("current_page", "Dashboard")
