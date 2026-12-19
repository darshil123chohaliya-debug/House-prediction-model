import streamlit as st

from config.settings import APP_NAME, APP_TAGLINE
from core.auth import init_session_state, is_session_active
from core.database import DatabaseError, init_db
from ui.analytics_page import render_analytics_page
from ui.auth_pages import render_auth_page
from ui.components import render_sidebar
from ui.dashboard_page import render_dashboard_page
from ui.history_page import render_history_page
from ui.predict_page import render_predict_page
from ui.styles import inject_custom_css


st.set_page_config(
    page_title=f"{APP_NAME} – {APP_TAGLINE}",
    page_icon="🏡",
    layout="wide",
    initial_sidebar_state="expanded",
)


def main() -> None:
    """Application entry point for HomePrice AI."""
    inject_custom_css()
    init_session_state(st.session_state)

    try:
        init_db()
    except DatabaseError as exc:
        st.error(f"Database initialization failed: {exc}")
        st.stop()

    if not is_session_active(st.session_state):
        render_auth_page()
        return

    user = st.session_state["user"]
    active_page = render_sidebar(user)

    if active_page == "Dashboard":
        render_dashboard_page(user)
    elif active_page == "Predict Price":
        render_predict_page(user)
    elif active_page == "History":
        render_history_page(user)
    elif active_page == "Analytics":
        render_analytics_page(user)
    else:
        render_dashboard_page(user)


if __name__ == "__main__":
    main()
