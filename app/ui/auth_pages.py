import streamlit as st

from config.settings import APP_NAME, APP_TAGLINE
from core.auth import authenticate_user, login_session, register_user
from core.utils import escape_html, password_strength_score
from ui.components import BRAND_LOGO_SVG


def _render_branding_panel() -> None:
    st.markdown(
        f'<div class="hp-auth-hero">'
        f'<div>'
        f'<div style="display:flex;align-items:center;gap:0.75rem;">'
        f'<div class="hp-brand-icon">{BRAND_LOGO_SVG}</div>'
        f'<div>'
        f'<div style="font-size:1.15rem;font-weight:800;color:#FFFFFF;line-height:1.15;">{escape_html(APP_NAME)}</div>'
        f'<div style="font-size:0.73rem;color:#99F6E4;font-weight:500;">{escape_html(APP_TAGLINE)}</div>'
        f'</div>'
        f'</div>'
        f'<h1 class="hp-auth-title">Smart Valuations for Indian Homes, Built on Real Data.</h1>'
        f'<p class="hp-auth-lead">Predict residential flat &amp; house prices across Indian cities and localities '
        f'in real time using machine learning trained directly on Indian real estate listings — with native '
        f'Indian Rupee (₹ Lakhs &amp; Crores) pricing, downloadable PDF reports, and private prediction history.</p>'
        f'<div class="hp-feature-item"><div class="hp-feature-dot">✓</div>'
        f'<div><b>Genuine Indian Dataset:</b> Trained on 28,759 cleaned listings across Bengaluru, Mumbai, Pune, Noida, Chennai, Surat, Ahmedabad &amp; more.</div></div>'
        f'<div class="hp-feature-item"><div class="hp-feature-dot">✓</div>'
        f'<div><b>Indian Real Estate Features:</b> State, City, Locality, BHK/RK, Built-up Area (Sq. Ft.), RERA, Possession &amp; Resale status.</div></div>'
        f'<div class="hp-feature-item"><div class="hp-feature-dot">✓</div>'
        f'<div><b>Executive PDF &amp; CSV Reports:</b> Export valuation reports formatted strictly in ₹ Lakhs &amp; Crores.</div></div>'
        f'<div class="hp-feature-item"><div class="hp-feature-dot">✓</div>'
        f'<div><b>Private Workspace:</b> Bcrypt password hashing &amp; strict per-user SQLite isolation.</div></div>'
        f'</div>'
        f'<div class="hp-auth-stats">'
        f'<div><div class="hp-auth-stat-val">28,759</div><div class="hp-auth-stat-lbl">Indian Listings</div></div>'
        f'<div><div class="hp-auth-stat-val">250+</div><div class="hp-auth-stat-lbl">Cities &amp; Towns</div></div>'
        f'<div><div class="hp-auth-stat-val">₹ INR</div><div class="hp-auth-stat-lbl">Native Pricing</div></div>'
        f'</div>'
        f'</div>',
        unsafe_allow_html=True,
    )


def _render_login_form() -> None:
    st.markdown(
        '<div class="hp-auth-panel-header">'
        '<h2 class="hp-auth-panel-title">Sign in to your account</h2>'
        '<div class="hp-auth-panel-sub">Access your Indian property valuation dashboard and saved history.</div>'
        '</div>',
        unsafe_allow_html=True,
    )

    if st.session_state.get("flash_success"):
        st.success(st.session_state.pop("flash_success"))

    show_pwd = st.checkbox("Show password", key="login_show_pwd", value=False)

    with st.form("login_form", clear_on_submit=False):
        email = st.text_input("Email Address", placeholder="you@example.com", key="login_email")
        password = st.text_input(
            "Password",
            type="default" if show_pwd else "password",
            placeholder="Enter your password",
            key="login_password",
        )
        submitted = st.form_submit_button("Sign In", type="primary", width="stretch")

        if submitted:
            ok, msg, user = authenticate_user(email, password)
            if ok and user:
                login_session(st.session_state, user)
                st.rerun()
            else:
                st.error(msg)

    st.markdown(
        '<div style="text-align:center;font-size:0.86rem;color:#64748B;margin-top:0.85rem;">'
        'New to HomePrice AI?</div>',
        unsafe_allow_html=True,
    )
    if st.button("Create a free account", key="switch_to_register", width="stretch"):
        st.session_state["auth_mode"] = "register"
        st.rerun()


def _render_register_form() -> None:
    st.markdown(
        '<div class="hp-auth-panel-header">'
        '<h2 class="hp-auth-panel-title">Create your account</h2>'
        '<div class="hp-auth-panel-sub">Start saving Indian property estimates, trends &amp; PDF reports.</div>'
        '</div>',
        unsafe_allow_html=True,
    )

    show_pwd = st.checkbox("Show passwords", key="reg_show_pwd", value=False)

    with st.form("register_form", clear_on_submit=False):
        full_name = st.text_input("Full Name", placeholder="e.g., Aarav Patel", key="reg_name")
        email = st.text_input("Email Address", placeholder="you@example.com", key="reg_email")
        password = st.text_input(
            "Password",
            type="default" if show_pwd else "password",
            placeholder="Min 8 chars, upper, lower & number",
            key="reg_password",
        )
        confirm_password = st.text_input(
            "Confirm Password",
            type="default" if show_pwd else "password",
            placeholder="Re-enter your password",
            key="reg_confirm",
        )

        if password:
            score, label, color = password_strength_score(password)
            width = score * 25
            st.markdown(
                f'<div class="hp-pwd-meter-wrap">'
                f'<div class="hp-pwd-meter-track">'
                f'<div class="hp-pwd-meter-fill" style="width:{width}%;background:{color};"></div>'
                f'</div>'
                f'<div class="hp-pwd-meter-label" style="color:{color};">Password strength: {label}</div>'
                f'</div>',
                unsafe_allow_html=True,
            )

        submitted = st.form_submit_button("Create Account", type="primary", width="stretch")

        if submitted:
            ok, msg, _ = register_user(full_name, email, password, confirm_password)
            if ok:
                st.session_state["flash_success"] = msg
                st.session_state["auth_mode"] = "login"
                st.rerun()
            else:
                st.error(msg)

    st.markdown(
        '<div style="text-align:center;font-size:0.86rem;color:#64748B;margin-top:0.85rem;">'
        'Already have an account?</div>',
        unsafe_allow_html=True,
    )
    if st.button("Back to Sign In", key="switch_to_login", width="stretch"):
        st.session_state["auth_mode"] = "login"
        st.rerun()


def render_auth_page() -> None:
    st.markdown("<div style='height:0.6rem;'></div>", unsafe_allow_html=True)
    left, spacer, right = st.columns([1.15, 0.08, 0.95], gap="medium")

    with left:
        _render_branding_panel()

    with right:
        st.markdown("<div style='height:0.4rem;'></div>", unsafe_allow_html=True)
        with st.container(border=True):
            mode = st.session_state.get("auth_mode", "login")
            col_a, col_b = st.columns(2)
            with col_a:
                if st.button(
                    "Sign In", key="tab_login",
                    type="primary" if mode == "login" else "secondary",
                    width="stretch",
                ):
                    st.session_state["auth_mode"] = "login"
                    st.rerun()
            with col_b:
                if st.button(
                    "Register", key="tab_register",
                    type="primary" if mode == "register" else "secondary",
                    width="stretch",
                ):
                    st.session_state["auth_mode"] = "register"
                    st.rerun()

            st.markdown("<div style='height:0.5rem;'></div>", unsafe_allow_html=True)
            if st.session_state.get("auth_mode", "login") == "register":
                _render_register_form()
            else:
                _render_login_form()

    st.markdown(
        '<div style="text-align:center;font-size:0.78rem;color:#64748B;margin-top:1.75rem;">'
        '© HomePrice AI • Indian Real Estate Valuation System • Secure bcrypt auth &amp; local SQLite storage'
        '</div>',
        unsafe_allow_html=True,
    )
