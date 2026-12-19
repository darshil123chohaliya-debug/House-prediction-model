import os
from pathlib import Path
from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent.parent

# Load environment variables from .env if present (never hardcode secrets)
load_dotenv(BASE_DIR / ".env")

APP_NAME = "HomePrice AI"
APP_TAGLINE = "Intelligent Indian House Price Prediction System"
APP_VERSION = "3.0.0"

# Genuine Indian House Price dataset & trained artifacts
RAW_DATASET_PATH = BASE_DIR / "dataset" / "train.csv"
CLEAN_DATASET_PATH = BASE_DIR / "dataset" / "indian_housing_clean.csv"
MODEL_PATH = BASE_DIR / "indian_model.pkl"
MODEL_COMPARISON_PATH = BASE_DIR / "model_comparison.json"

# SQLite database configuration
_db_env = os.getenv("DB_PATH", "data/homeprice_india.db")
DB_PATH = Path(_db_env) if os.path.isabs(_db_env) else (BASE_DIR / _db_env)

def _parse_int_env(name: str, default: int) -> int:
    raw = os.getenv(name, str(default)).strip()
    try:
        value = int(raw)
        return value if value > 0 else default
    except ValueError:
        return default

SESSION_TIMEOUT_MINUTES = _parse_int_env("SESSION_TIMEOUT_MINUTES", 120)

# Exact Indian dataset schema
TARGET_COL = "TARGET(PRICE_IN_LACS)"

POSTED_BY_OPTIONS = ["Dealer", "Owner", "Builder"]
POSTED_BY_LABELS = {
    "Dealer": "Real Estate Agent / Broker",
    "Owner": "Direct Owner Listing",
    "Builder": "Builder / Developer",
}

CONFIG_TYPE_OPTIONS = ["BHK", "RK"]
CONFIG_TYPE_LABELS = {
    "BHK": "BHK (Bedroom, Hall, Kitchen)",
    "RK": "RK (Room, Kitchen / Studio)",
}

POSSESSION_OPTIONS = [1, 0]
POSSESSION_LABELS = {
    1: "Ready to Move",
    0: "Under Construction",
}

TRANSACTION_OPTIONS = [1, 0]
TRANSACTION_LABELS = {
    1: "Resale Property",
    0: "New / Primary Booking",
}

# Dataset-derived sensible defaults (median Indian listing from dataset/train.csv)
DEFAULT_INDIAN_PROPERTY = {
    "city": "Bengaluru",
    "bhk_no": 2,
    "bhk_or_rk": "BHK",
    "square_ft": 1175,
    "posted_by": "Dealer",
    "ready_to_move": 1,
    "rera": 0,
    "resale": 1,
}

# Color palette — Navy / White / Subtle Teal
COLORS = {
    "navy_dark": "#0B1F3A",
    "navy": "#102A43",
    "navy_mid": "#1E3A5F",
    "teal": "#0D9488",
    "teal_light": "#14B8A6",
    "teal_soft": "#CCFBF1",
    "teal_bg": "#F0FDFA",
    "slate_900": "#0F172A",
    "slate_700": "#334155",
    "slate_500": "#64748B",
    "slate_300": "#CBD5E1",
    "slate_200": "#E2E8F0",
    "bg": "#F4F7FB",
    "white": "#FFFFFF",
    "danger": "#DC2626",
    "danger_soft": "#FEE2E2",
    "warning": "#D97706",
    "warning_soft": "#FEF3C7",
    "success": "#059669",
    "success_soft": "#D1FAE5",
}
