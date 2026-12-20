import streamlit as st


CUSTOM_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

:root {
    --navy-dark: #0B1F3A;
    --navy: #102A43;
    --navy-mid: #1E3A5F;
    --teal: #0D9488;
    --teal-hover: #0F766E;
    --teal-light: #14B8A6;
    --teal-soft: #CCFBF1;
    --teal-bg: #F0FDFA;
    --bg-canvas: #F4F7FB;
    --card-bg: #FFFFFF;
    --text-main: #0F172A;
    --text-secondary: #475569;
    --text-muted: #64748B;
    --border: #E2E8F0;
    --border-strong: #CBD5E1;
    --shadow-sm: 0 1px 3px rgba(15, 23, 42, 0.05), 0 1px 2px rgba(15, 23, 42, 0.03);
    --shadow-md: 0 10px 25px -5px rgba(11, 31, 58, 0.08), 0 4px 10px -4px rgba(11, 31, 58, 0.04);
    --shadow-lg: 0 20px 40px -12px rgba(11, 31, 58, 0.14);
    --radius: 14px;
    --radius-sm: 10px;
}

html, body, [class*="css"] {
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
}

.stApp {
    background-color: var(--bg-canvas);
    color: var(--text-main);
}

/* Hide default Streamlit footer & deploy clutter, keep sidebar collapse button */
#MainMenu { visibility: hidden; }
footer { visibility: hidden; }
.stDeployButton { display: none; }
header[data-testid="stHeader"] {
    background: transparent !important;
    height: 2.5rem;
}

/* Main content spacing */
.block-container {
    padding-top: 1.5rem !important;
    padding-bottom: 2.5rem !important;
    padding-left: 2rem !important;
    padding-right: 2rem !important;
    max-width: 1380px !important;
}

@media (max-width: 768px) {
    .block-container {
        padding-left: 1rem !important;
        padding-right: 1rem !important;
        padding-top: 1rem !important;
    }
}

/* ============== SIDEBAR ============== */
section[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #0B1F3A 0%, #0F294A 55%, #102A43 100%) !important;
    border-right: 1px solid rgba(255, 255, 255, 0.07);
}

section[data-testid="stSidebar"] * {
    color: #E2E8F0;
}

section[data-testid="stSidebar"] .stButton > button {
    background: transparent !important;
    color: #CBD5E1 !important;
    border: 1px solid transparent !important;
    border-radius: 10px !important;
    padding: 0.6rem 0.9rem !important;
    text-align: left !important;
    justify-content: flex-start !important;
    font-weight: 500 !important;
    font-size: 0.92rem !important;
    transition: all 0.2s ease !important;
    box-shadow: none !important;
}

section[data-testid="stSidebar"] .stButton > button:hover {
    background: rgba(255, 255, 255, 0.08) !important;
    color: #FFFFFF !important;
    transform: translateX(3px);
}

section[data-testid="stSidebar"] .stButton > button[kind="primary"] {
    background: linear-gradient(90deg, #0D9488 0%, #0F766E 100%) !important;
    color: #FFFFFF !important;
    border: 1px solid rgba(20, 184, 166, 0.45) !important;
    font-weight: 600 !important;
    box-shadow: 0 4px 12px rgba(13, 148, 136, 0.35) !important;
}

section[data-testid="stSidebar"] .stButton > button[kind="primary"]:hover {
    transform: none;
    background: linear-gradient(90deg, #14B8A6 0%, #0D9488 100%) !important;
}

section[data-testid="stSidebar"] hr {
    border-color: rgba(255, 255, 255, 0.1) !important;
    margin: 0.85rem 0 !important;
}

section[data-testid="stSidebar"] div[data-testid="stSpinner"] * {
    color: #0F172A !important;
}

.hp-brand-box {
    display: flex;
    align-items: center;
    gap: 0.75rem;
    padding: 0.4rem 0.25rem 0.9rem 0.25rem;
    border-bottom: 1px solid rgba(255, 255, 255, 0.1);
    margin-bottom: 1rem;
}

.hp-brand-icon {
    width: 40px;
    height: 40px;
    border-radius: 10px;
    background: linear-gradient(135deg, #14B8A6 0%, #0D9488 100%);
    display: flex;
    align-items: center;
    justify-content: center;
    flex-shrink: 0;
    box-shadow: 0 4px 12px rgba(20, 184, 166, 0.35);
}

.hp-brand-title {
    font-size: 1.08rem;
    font-weight: 700;
    color: #FFFFFF !important;
    letter-spacing: -0.02em;
    line-height: 1.2;
}

.hp-brand-sub {
    font-size: 0.7rem;
    color: #99F6E4 !important;
    font-weight: 500;
    letter-spacing: 0.02em;
}

.hp-user-card {
    background: rgba(255, 255, 255, 0.06);
    border: 1px solid rgba(255, 255, 255, 0.1);
    border-radius: 12px;
    padding: 0.75rem 0.85rem;
    display: flex;
    align-items: center;
    gap: 0.7rem;
    margin-top: 0.5rem;
    margin-bottom: 0.75rem;
}

.hp-avatar {
    width: 36px;
    height: 36px;
    border-radius: 50%;
    background: linear-gradient(135deg, #14B8A6 0%, #0E7490 100%);
    color: #FFFFFF !important;
    font-weight: 700;
    font-size: 0.85rem;
    display: flex;
    align-items: center;
    justify-content: center;
    flex-shrink: 0;
}

.hp-user-name {
    font-size: 0.86rem;
    font-weight: 600;
    color: #FFFFFF !important;
    line-height: 1.25;
    overflow: hidden;
    text-overflow: ellipsis;
    white-space: nowrap;
}

.hp-user-email {
    font-size: 0.72rem;
    color: #94A3B8 !important;
    overflow: hidden;
    text-overflow: ellipsis;
    white-space: nowrap;
}

.hp-sidebar-meta {
    font-size: 0.72rem;
    color: #94A3B8 !important;
    background: rgba(13, 148, 136, 0.12);
    border: 1px solid rgba(20, 184, 166, 0.25);
    border-radius: 8px;
    padding: 0.5rem 0.7rem;
    margin-top: 0.75rem;
    line-height: 1.45;
}

/* ============== PAGE HEADERS ============== */
.hp-page-header {
    display: flex;
    justify-content: space-between;
    align-items: flex-end;
    flex-wrap: wrap;
    gap: 0.75rem;
    margin-bottom: 1.35rem;
    padding-bottom: 1rem;
    border-bottom: 1px solid var(--border);
}

.hp-eyebrow {
    font-size: 0.72rem;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.08em;
    color: var(--teal);
    margin-bottom: 0.2rem;
}

.hp-page-title {
    font-size: 1.75rem;
    font-weight: 800;
    color: var(--navy-dark);
    letter-spacing: -0.025em;
    margin: 0;
    line-height: 1.2;
}

.hp-page-subtitle {
    font-size: 0.92rem;
    color: var(--text-muted);
    margin-top: 0.25rem;
}

.hp-badge {
    display: inline-flex;
    align-items: center;
    gap: 0.4rem;
    padding: 0.35rem 0.75rem;
    background: var(--teal-bg);
    color: var(--teal-hover);
    border: 1px solid #99F6E4;
    border-radius: 999px;
    font-size: 0.76rem;
    font-weight: 600;
}

.hp-badge-navy {
    background: #EFF6FF;
    color: #1E3A5F;
    border: 1px solid #BFDBFE;
}

/* ============== WELCOME HERO ============== */
.hp-hero {
    background: linear-gradient(135deg, #0B1F3A 0%, #102A43 60%, #134E4A 100%);
    border-radius: 18px;
    padding: 1.75rem 2rem;
    color: #FFFFFF;
    box-shadow: var(--shadow-md);
    margin-bottom: 1.5rem;
    position: relative;
    overflow: hidden;
    border: 1px solid rgba(255, 255, 255, 0.08);
}

.hp-hero::after {
    content: "";
    position: absolute;
    right: -60px;
    top: -60px;
    width: 240px;
    height: 240px;
    background: radial-gradient(circle, rgba(20, 184, 166, 0.26) 0%, rgba(20, 184, 166, 0) 70%);
    pointer-events: none;
}

.hp-hero-eyebrow {
    font-size: 0.73rem;
    font-weight: 700;
    letter-spacing: 0.1em;
    text-transform: uppercase;
    color: #5EEAD4;
    margin-bottom: 0.4rem;
}

.hp-hero-title {
    font-size: 1.65rem;
    font-weight: 800;
    color: #FFFFFF;
    margin: 0 0 0.35rem 0;
    letter-spacing: -0.02em;
}

.hp-hero-text {
    font-size: 0.94rem;
    color: #CBD5E1;
    max-width: 680px;
    margin: 0;
    line-height: 1.55;
}

/* ============== KPI CARDS ============== */
.hp-kpi-card {
    background: var(--card-bg);
    border: 1px solid var(--border);
    border-radius: var(--radius);
    padding: 1.2rem 1.25rem;
    box-shadow: var(--shadow-sm);
    transition: transform 0.2s ease, box-shadow 0.2s ease, border-color 0.2s ease;
    height: 100%;
    position: relative;
    overflow: hidden;
}

.hp-kpi-card::before {
    content: "";
    position: absolute;
    top: 0;
    left: 0;
    width: 100%;
    height: 3px;
    background: linear-gradient(90deg, #0D9488 0%, #14B8A6 100%);
    opacity: 0.85;
}

.hp-kpi-card.navy-accent::before {
    background: linear-gradient(90deg, #0B1F3A 0%, #1E3A5F 100%);
}

.hp-kpi-card:hover {
    transform: translateY(-2px);
    box-shadow: var(--shadow-md);
    border-color: #CBD5E1;
}

.hp-kpi-top {
    display: flex;
    justify-content: space-between;
    align-items: center;
    margin-bottom: 0.65rem;
}

.hp-kpi-label {
    font-size: 0.78rem;
    font-weight: 600;
    color: var(--text-muted);
    text-transform: uppercase;
    letter-spacing: 0.04em;
}

.hp-kpi-icon {
    width: 34px;
    height: 34px;
    border-radius: 9px;
    background: var(--teal-bg);
    color: var(--teal);
    display: flex;
    align-items: center;
    justify-content: center;
    font-size: 1rem;
}

.hp-kpi-icon.navy {
    background: #EFF6FF;
    color: var(--navy-mid);
}

.hp-kpi-value {
    font-size: 1.55rem;
    font-weight: 800;
    color: var(--navy-dark);
    letter-spacing: -0.025em;
    font-variant-numeric: tabular-nums;
    line-height: 1.15;
    margin-bottom: 0.3rem;
}

.hp-kpi-sub {
    font-size: 0.78rem;
    color: var(--text-muted);
    line-height: 1.3;
}

/* ============== CONTENT CARDS ============== */
.hp-card {
    background: var(--card-bg);
    border: 1px solid var(--border);
    border-radius: var(--radius);
    padding: 1.25rem 1.4rem;
    box-shadow: var(--shadow-sm);
    margin-bottom: 1rem;
}

.hp-card-title {
    font-size: 1rem;
    font-weight: 700;
    color: var(--navy-dark);
    margin: 0 0 0.25rem 0;
}

.hp-card-desc {
    font-size: 0.83rem;
    color: var(--text-muted);
    margin-bottom: 0.85rem;
}

/* ============== PREDICTION RESULT HERO ============== */
.hp-result-card {
    background: linear-gradient(135deg, #0B1F3A 0%, #102A43 65%, #0F4C5C 100%);
    border-radius: 18px;
    padding: 1.75rem 2rem;
    color: #FFFFFF;
    box-shadow: var(--shadow-lg);
    margin: 1rem 0 1.25rem 0;
    border: 1px solid rgba(20, 184, 166, 0.35);
    animation: hpFadeUp 0.35s ease-out;
}

@keyframes hpFadeUp {
    from { opacity: 0; transform: translateY(10px); }
    to { opacity: 1; transform: translateY(0); }
}

.hp-result-label {
    font-size: 0.76rem;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.09em;
    color: #5EEAD4;
    margin-bottom: 0.4rem;
}

.hp-result-price {
    font-size: 2.6rem;
    font-weight: 800;
    letter-spacing: -0.03em;
    color: #FFFFFF;
    font-variant-numeric: tabular-nums;
    line-height: 1.1;
    margin-bottom: 0.35rem;
}

.hp-result-compact {
    display: inline-block;
    background: rgba(20, 184, 166, 0.22);
    border: 1px solid rgba(94, 234, 212, 0.4);
    color: #CCFBF1;
    padding: 0.28rem 0.7rem;
    border-radius: 999px;
    font-size: 0.82rem;
    font-weight: 600;
    margin-right: 0.5rem;
}

.hp-result-meta {
    font-size: 0.85rem;
    color: #CBD5E1;
    margin-top: 0.75rem;
    line-height: 1.5;
}

.hp-metric-strip {
    background: var(--card-bg);
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 0.85rem 1rem;
    text-align: center;
    box-shadow: var(--shadow-sm);
}

.hp-metric-strip-label {
    font-size: 0.72rem;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.04em;
    color: var(--text-muted);
    margin-bottom: 0.25rem;
}

.hp-metric-strip-val {
    font-size: 1.08rem;
    font-weight: 700;
    color: var(--navy-dark);
    font-variant-numeric: tabular-nums;
}

/* ============== AUTH SCREEN ============== */
.hp-auth-hero {
    background: linear-gradient(155deg, #0B1F3A 0%, #102A43 52%, #0F4C5C 100%);
    border-radius: 20px;
    padding: 2.6rem 2.4rem;
    color: #FFFFFF;
    box-shadow: var(--shadow-lg);
    min-height: 540px;
    display: flex;
    flex-direction: column;
    justify-content: space-between;
    position: relative;
    overflow: hidden;
}

.hp-auth-hero::after {
    content: "";
    position: absolute;
    bottom: -90px;
    right: -70px;
    width: 300px;
    height: 300px;
    background: radial-gradient(circle, rgba(20, 184, 166, 0.25) 0%, rgba(20, 184, 166, 0) 70%);
    pointer-events: none;
}

.hp-auth-title {
    font-size: 2.15rem;
    font-weight: 800;
    color: #FFFFFF;
    letter-spacing: -0.03em;
    line-height: 1.15;
    margin: 1.4rem 0 0.75rem 0;
}

.hp-auth-lead {
    font-size: 0.96rem;
    color: #CBD5E1;
    line-height: 1.6;
    margin-bottom: 1.6rem;
}

.hp-feature-item {
    display: flex;
    align-items: flex-start;
    gap: 0.75rem;
    margin-bottom: 0.9rem;
    font-size: 0.88rem;
    color: #E2E8F0;
}

.hp-feature-dot {
    width: 24px;
    height: 24px;
    border-radius: 7px;
    background: rgba(20, 184, 166, 0.22);
    border: 1px solid rgba(94, 234, 212, 0.35);
    color: #5EEAD4;
    display: flex;
    align-items: center;
    justify-content: center;
    font-size: 0.75rem;
    font-weight: 700;
    flex-shrink: 0;
    margin-top: 1px;
}

.hp-auth-stats {
    display: grid;
    grid-template-columns: repeat(3, 1fr);
    gap: 0.75rem;
    margin-top: 1.5rem;
    padding-top: 1.25rem;
    border-top: 1px solid rgba(255, 255, 255, 0.12);
}

.hp-auth-stat-val {
    font-size: 1.25rem;
    font-weight: 800;
    color: #5EEAD4;
    line-height: 1.2;
}

.hp-auth-stat-lbl {
    font-size: 0.72rem;
    color: #94A3B8;
}

.hp-auth-panel-header {
    margin-bottom: 1.15rem;
}

.hp-auth-panel-title {
    font-size: 1.55rem;
    font-weight: 800;
    color: var(--navy-dark);
    letter-spacing: -0.02em;
    margin: 0;
}

.hp-auth-panel-sub {
    font-size: 0.88rem;
    color: var(--text-muted);
    margin-top: 0.25rem;
}

/* Form container card polish */
div[data-testid="stForm"] {
    background: #FFFFFF;
    border: 1px solid var(--border);
    border-radius: var(--radius);
    padding: 1.4rem 1.5rem !important;
    box-shadow: var(--shadow-sm);
}

/* Primary & Secondary Buttons */
.stButton > button[kind="primary"],
.stFormSubmitButton > button,
.stDownloadButton > button {
    background: linear-gradient(90deg, #0D9488 0%, #0F766E 100%) !important;
    color: #FFFFFF !important;
    border: none !important;
    border-radius: 10px !important;
    padding: 0.58rem 1.15rem !important;
    font-weight: 600 !important;
    font-size: 0.9rem !important;
    box-shadow: 0 4px 12px rgba(13, 148, 136, 0.22) !important;
    transition: all 0.2s ease !important;
}

.stButton > button[kind="primary"]:hover,
.stFormSubmitButton > button:hover,
.stDownloadButton > button:hover {
    background: linear-gradient(90deg, #0F766E 0%, #115E59 100%) !important;
    transform: translateY(-1px);
    box-shadow: 0 6px 16px rgba(13, 148, 136, 0.3) !important;
}

.stButton > button[kind="secondary"] {
    background: #FFFFFF !important;
    color: var(--navy) !important;
    border: 1px solid var(--border-strong) !important;
    border-radius: 10px !important;
    font-weight: 600 !important;
    font-size: 0.88rem !important;
    transition: all 0.2s ease !important;
}

.stButton > button[kind="secondary"]:hover {
    border-color: var(--teal) !important;
    color: var(--teal-hover) !important;
    background: var(--teal-bg) !important;
}

/* Inputs */
div[data-baseweb="input"] > div,
div[data-baseweb="select"] > div {
    border-radius: 9px !important;
    border-color: var(--border-strong) !important;
    background: #FFFFFF !important;
}

div[data-baseweb="input"] > div:focus-within,
div[data-baseweb="select"] > div:focus-within {
    border-color: var(--teal) !important;
    box-shadow: 0 0 0 3px rgba(13, 148, 136, 0.14) !important;
}

/* Tabs */
button[data-baseweb="tab"] {
    font-weight: 600 !important;
    color: var(--text-muted) !important;
    padding: 0.55rem 1.1rem !important;
}

button[data-baseweb="tab"][aria-selected="true"] {
    color: var(--teal-hover) !important;
}

/* Empty state card */
.hp-empty-state {
    background: #FFFFFF;
    border: 1.5px dashed var(--border-strong);
    border-radius: var(--radius);
    padding: 2.5rem 1.5rem;
    text-align: center;
    margin: 1rem 0;
}

.hp-empty-icon {
    font-size: 2.2rem;
    margin-bottom: 0.5rem;
}

.hp-empty-title {
    font-size: 1.08rem;
    font-weight: 700;
    color: var(--navy-dark);
    margin-bottom: 0.3rem;
}

.hp-empty-text {
    font-size: 0.88rem;
    color: var(--text-muted);
    max-width: 440px;
    margin: 0 auto;
}

/* Password strength bar */
.hp-pwd-meter-wrap {
    margin-top: -0.25rem;
    margin-bottom: 0.65rem;
}

.hp-pwd-meter-track {
    height: 5px;
    width: 100%;
    background: #E2E8F0;
    border-radius: 999px;
    overflow: hidden;
}

.hp-pwd-meter-fill {
    height: 100%;
    border-radius: 999px;
    transition: width 0.25s ease;
}

.hp-pwd-meter-label {
    font-size: 0.74rem;
    font-weight: 600;
    margin-top: 0.2rem;
}

/* Chart wrapper */
div[data-testid="stPlotlyChart"] {
    background: #FFFFFF;
    border: 1px solid var(--border);
    border-radius: var(--radius);
    padding: 0.65rem 0.65rem 0.25rem 0.65rem;
    box-shadow: var(--shadow-sm);
}

/* Section header divider */
.hp-section-title {
    font-size: 1.05rem;
    font-weight: 700;
    color: var(--navy-dark);
    margin: 1.25rem 0 0.6rem 0;
    display: flex;
    align-items: center;
    gap: 0.45rem;
}

/* Container border styling override */
div[data-testid="stVerticalBlockBorderWrapper"] {
    background: #FFFFFF !important;
    border: 1px solid var(--border) !important;
    border-radius: var(--radius) !important;
    box-shadow: var(--shadow-sm) !important;
}

.hp-history-row-badge {
    display: inline-block;
    padding: 0.18rem 0.55rem;
    border-radius: 6px;
    font-size: 0.73rem;
    font-weight: 600;
    background: #F1F5F9;
    color: #1E3A5F;
}

.hp-history-row-badge.ocean {
    background: var(--teal-bg);
    color: var(--teal-hover);
    border: 1px solid #99F6E4;
}

@media (max-width: 768px) {
    .hp-result-price { font-size: 1.9rem; }
    .hp-hero { padding: 1.3rem; }
    .hp-auth-hero { min-height: auto; padding: 1.8rem; }
    .hp-auth-title { font-size: 1.65rem; }
}
</style>
"""


def inject_custom_css() -> None:
    """Inject the global HomePrice AI SaaS stylesheet."""
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)
