import io
import json
import sys
import tempfile
from pathlib import Path

import pandas as pd
import pytest
from pypdf import PdfReader

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config.settings import CLEAN_DATASET_PATH, MODEL_COMPARISON_PATH, MODEL_PATH
from core.auth import (
    authenticate_user,
    init_session_state,
    is_session_active,
    login_session,
    logout_session,
    register_user,
    verify_password,
)
from core.database import (
    delete_user_prediction,
    get_user_by_email,
    get_user_prediction_by_id,
    get_user_predictions,
    get_user_stats,
    init_db,
    save_prediction,
)
from core.ml_service import _raw_load_model, predict_indian_house_price
from core.pdf_service import generate_prediction_pdf
from core.utils import (
    format_inr,
    format_inr_compact,
    predictions_to_csv_bytes,
    validate_indian_property_inputs,
)


SAMPLE_BENGALURU = {
    "state": "Karnataka",
    "city": "Bengaluru",
    "locality": "Whitefield",
    "bhk_no": 3,
    "bhk_or_rk": "BHK",
    "square_ft": 1550,
    "posted_by": "Dealer",
    "rera": 1,
    "ready_to_move": 1,
    "resale": 1,
}

SAMPLE_MUMBAI = {
    "state": "Maharashtra",
    "city": "Mumbai",
    "locality": "Andheri (West)",
    "bhk_no": 2,
    "bhk_or_rk": "BHK",
    "square_ft": 1000,
    "posted_by": "Dealer",
    "rera": 1,
    "ready_to_move": 1,
    "resale": 1,
}

SAMPLE_JAIPUR = {
    "state": "Rajasthan",
    "city": "Jaipur",
    "locality": "Vaishali Nagar",
    "bhk_no": 2,
    "bhk_or_rk": "BHK",
    "square_ft": 1000,
    "posted_by": "Owner",
    "rera": 0,
    "ready_to_move": 1,
    "resale": 1,
}


@pytest.fixture()
def temp_db():
    with tempfile.TemporaryDirectory() as tmpdir:
        db_file = Path(tmpdir) / "test_india.db"
        init_db(db_file)
        yield db_file


def test_indian_model_and_clean_dataset_exist_and_beat_baseline():
    assert MODEL_PATH.exists(), "indian_model.pkl must exist"
    assert CLEAN_DATASET_PATH.exists(), "indian_housing_clean.csv must exist"
    assert MODEL_COMPARISON_PATH.exists(), "model_comparison.json must exist"

    report = json.loads(MODEL_COMPARISON_PATH.read_text(encoding="utf-8"))
    assert report["data_audit"]["clean_rows"] > 25000
    assert report["best_model"]["test_r2"] > report["baseline_metrics"]["test_r2"]
    assert report["best_model"]["test_r2_log"] > report["baseline_metrics"]["test_r2_log"]

    df_clean = pd.read_csv(CLEAN_DATASET_PATH)
    assert df_clean["lat"].between(6.0, 37.5).all(), "All latitudes must be inside India"
    assert df_clean["lon"].between(68.0, 98.0).all(), "All longitudes must be inside India"


def test_indian_predictions_realistic_and_ordered():
    bundle = _raw_load_model(MODEL_PATH)
    p_blr = predict_indian_house_price(SAMPLE_BENGALURU, artifact=bundle)
    p_mum = predict_indian_house_price(SAMPLE_MUMBAI, artifact=bundle)
    p_jai = predict_indian_house_price(SAMPLE_JAIPUR, artifact=bundle)

    for p in (p_blr, p_mum, p_jai):
        assert 5.0 <= p["predicted_price_lacs"] <= 2500.0
        assert p["predicted_price_inr"] == pytest.approx(p["predicted_price_lacs"] * 1e5, rel=1e-9)
        assert p["lower_inr"] <= p["predicted_price_inr"] <= p["upper_inr"]

    # Mumbai (2BHK 1000 sqft) must realistically cost more than Jaipur (2BHK 1000 sqft)
    assert p_mum["predicted_price_inr"] > p_jai["predicted_price_inr"]


def test_indian_input_validation():
    ok, errs = validate_indian_property_inputs(SAMPLE_BENGALURU)
    assert ok is True and errs == []

    bad_sqft = dict(SAMPLE_BENGALURU, square_ft=50)
    ok, errs = validate_indian_property_inputs(bad_sqft)
    assert ok is False and any("Area" in e for e in errs)

    bad_bhk = dict(SAMPLE_BENGALURU, bhk_no=15)
    ok, errs = validate_indian_property_inputs(bad_bhk)
    assert ok is False and any("BHK" in e for e in errs)


def test_auth_registration_duplicate_and_hashing(temp_db):
    ok, _, user1 = register_user(
        "Aarav Patel", "Aarav@Example.in", "StrongPass1", "StrongPass1", db_path=temp_db
    )
    assert ok is True and user1["email"] == "aarav@example.in"
    raw = get_user_by_email("aarav@example.in", db_path=temp_db)
    assert raw["password_hash"].startswith("$2")
    assert verify_password("StrongPass1", raw["password_hash"]) is True

    ok_dup, msg_dup, _ = register_user("Other", "aarav@example.in", "StrongPass2", "StrongPass2", db_path=temp_db)
    assert ok_dup is False and "already exists" in msg_dup.lower()

    auth_ok, _, safe = authenticate_user("aarav@example.in", "StrongPass1", db_path=temp_db)
    assert auth_ok is True and "password_hash" not in safe
    auth_bad, _, _ = authenticate_user("aarav@example.in", "Wrong123", db_path=temp_db)
    assert auth_bad is False


def test_indian_history_and_strict_user_isolation(temp_db):
    _, _, u1 = register_user("User One", "u1@example.in", "PassWord1", "PassWord1", db_path=temp_db)
    _, _, u2 = register_user("User Two", "u2@example.in", "PassWord2", "PassWord2", db_path=temp_db)

    bundle = _raw_load_model(MODEL_PATH)
    r_blr = predict_indian_house_price(SAMPLE_BENGALURU, artifact=bundle)
    r_jai = predict_indian_house_price(SAMPLE_JAIPUR, artifact=bundle)

    p1 = save_prediction(u1["id"], r_blr["inputs"], r_blr["predicted_price_lacs"], r_blr["predicted_price_inr"], r_blr["price_per_sqft"], "Whitefield 3BHK", r_blr["model_name"], db_path=temp_db)
    p2 = save_prediction(u2["id"], r_jai["inputs"], r_jai["predicted_price_lacs"], r_jai["predicted_price_inr"], r_jai["price_per_sqft"], "Jaipur 2BHK", r_jai["model_name"], db_path=temp_db)

    assert get_user_prediction_by_id(p1, u2["id"], db_path=temp_db) is None
    assert delete_user_prediction(p1, u2["id"], db_path=temp_db) is False
    assert len(get_user_predictions(u1["id"], db_path=temp_db)) == 1
    assert get_user_stats(u2["id"], db_path=temp_db)["latest"]["id"] == p2
    assert delete_user_prediction(p1, u1["id"], db_path=temp_db) is True


def test_inr_formatting_pdf_and_csv_exports(temp_db):
    assert format_inr(2500000) == "₹25,00,000"
    assert format_inr(4550000) == "₹45,50,000"
    assert format_inr(12500000) == "₹1,25,00,000"
    assert format_inr_compact(25000000) == "₹2.50 Cr"
    assert format_inr_compact(4550000) == "₹45.50 Lakhs"

    bundle = _raw_load_model(MODEL_PATH)
    res = predict_indian_house_price(SAMPLE_BENGALURU, artifact=bundle)
    pdf = generate_prediction_pdf(res, "Aarav Patel", "aarav@example.in", "3 BHK Whitefield", 101)
    assert pdf.startswith(b"%PDF")
    txt = PdfReader(io.BytesIO(pdf)).pages[0].extract_text()
    assert "HomePrice AI" in txt
    assert "IN-00101" in txt
    assert "Bengaluru" in txt
    assert "not a guaranteed" in txt.lower()
    assert "USD" not in txt and "$" not in txt

    _, _, u = register_user("CSV User", "csv@example.in", "PassWord1", "PassWord1", db_path=temp_db)
    save_prediction(u["id"], res["inputs"], res["predicted_price_lacs"], res["predicted_price_inr"], res["price_per_sqft"], "CSV Home", res["model_name"], db_path=temp_db)
    csv_bytes = predictions_to_csv_bytes(get_user_predictions(u["id"], db_path=temp_db))
    df_csv = pd.read_csv(io.BytesIO(csv_bytes))
    assert "Predicted Price (INR)" in df_csv.columns
    assert "Predicted Price (Lakhs)" in df_csv.columns
    assert not any("USD" in c for c in df_csv.columns)


def test_session_lifecycle():
    state = {}
    init_session_state(state)
    assert is_session_active(state) is False
    login_session(state, {"id": 1, "full_name": "Priya", "email": "priya@example.in"})
    assert is_session_active(state) is True
    logout_session(state)
    assert is_session_active(state) is False
