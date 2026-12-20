import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional

import joblib
import numpy as np
import pandas as pd
import streamlit as st

from config.settings import (
    CLEAN_DATASET_PATH,
    MODEL_COMPARISON_PATH,
    MODEL_PATH,
    RAW_DATASET_PATH,
    TARGET_COL,
)
from core.utils import validate_indian_property_inputs

logger = logging.getLogger(__name__)


class ModelLoadError(Exception):
    """Raised when the trained Indian housing ML model cannot be loaded."""


def _build_catalog_from_df(clean_df: pd.DataFrame) -> Dict[str, Any]:
    """Build genuine Indian city -> state/localities/coords catalog from cleaned listings."""
    city_counts = clean_df["city"].value_counts()
    supported_cities = city_counts[city_counts >= 25].index.tolist()
    catalog: Dict[str, Any] = {}
    for city in sorted(supported_cities):
        sub = clean_df[clean_df["city"] == city]
        state = str(sub["state"].mode().iat[0])
        top_locs = sub["locality"].value_counts().head(40).index.tolist()
        loc_coords = {}
        for loc in top_locs:
            lsub = sub[sub["locality"] == loc]
            loc_coords[loc] = [
                round(float(lsub["lat"].median()), 5),
                round(float(lsub["lon"].median()), 5),
            ]
        catalog[city] = {
            "state": state,
            "count": int(len(sub)),
            "median_price_lacs": round(float(sub[TARGET_COL].median()), 2),
            "median_ppsqft": round(float(sub["price_per_sqft"].median()), 0),
            "median_sqft": int(round(float(sub["SQUARE_FT"].median()))),
            "lat": round(float(sub["lat"].median()), 5),
            "lon": round(float(sub["lon"].median()), 5),
            "localities": loc_coords,
        }
    return catalog


def _train_runtime_bundle(save_path: Optional[Path] = MODEL_PATH) -> Dict[str, Any]:
    """
    Self-healing fallback trainer for cloud deployments (e.g., cross-OS or
    cross-version pickle mismatch on Linux). Trains strictly on the cleaned
    Indian dataset using leak-free feature engineering.
    """
    from core.indian_features import IndianHousingFeatureEngineer, clean_indian_training_data

    if CLEAN_DATASET_PATH.exists():
        clean_df = pd.read_csv(CLEAN_DATASET_PATH)
    elif RAW_DATASET_PATH.exists():
        clean_df, _ = clean_indian_training_data(pd.read_csv(RAW_DATASET_PATH))
    else:
        raise FileNotFoundError("Indian housing dataset not found in dataset/ folder.")
    raw_feature_cols = [
        "POSTED_BY", "UNDER_CONSTRUCTION", "RERA", "BHK_NO.", "BHK_OR_RK",
        "SQUARE_FT", "READY_TO_MOVE", "RESALE", "ADDRESS", "LONGITUDE", "LATITUDE",
    ]
    X = clean_df[raw_feature_cols].copy()
    y = clean_df[TARGET_COL].values.astype(float)
    y_log = np.log1p(y)

    fe = IndianHousingFeatureEngineer(n_neighbors=12, city_smooth=15.0, loc_smooth=10.0, te_folds=5)
    X_fe = fe.fit_transform(X, y)

    models = []
    try:
        from xgboost import XGBRegressor
        xgb = XGBRegressor(
            n_estimators=550, learning_rate=0.04, max_depth=6,
            subsample=0.8, colsample_bytree=0.65, min_child_weight=6,
            reg_alpha=0.8, reg_lambda=3.0, random_state=42, n_jobs=-1,
            tree_method="hist",
        )
        xgb.fit(X_fe, y_log)
        models.append(("XGBoost", 0.56, xgb))
    except Exception as exc:
        logger.warning("XGBoost unavailable in runtime fallback: %s", exc)

    try:
        from lightgbm import LGBMRegressor
        lgb = LGBMRegressor(
            n_estimators=550, learning_rate=0.04, num_leaves=48,
            subsample=0.8, subsample_freq=1, colsample_bytree=0.65,
            min_child_samples=22, reg_alpha=0.8, reg_lambda=3.0,
            random_state=42, n_jobs=-1, verbose=-1,
        )
        lgb.fit(X_fe, y_log)
        models.append(("LightGBM", 0.44, lgb))
    except Exception as exc:
        logger.warning("LightGBM unavailable in runtime fallback: %s", exc)

    if not models:
        from sklearn.ensemble import HistGradientBoostingRegressor
        hgb = HistGradientBoostingRegressor(
            max_iter=500, learning_rate=0.04, max_leaf_nodes=48,
            min_samples_leaf=20, l2_regularization=2.0, random_state=42,
        )
        hgb.fit(X_fe, y_log)
        models.append(("HistGradientBoosting", 1.0, hgb))

    total_w = sum(w for _, w, _ in models)
    models = [(n, w / total_w, m) for n, w, m in models]
    model_label = (
        f"Weighted Ensemble ({' + '.join(n for n, _, _ in models)})"
        if len(models) > 1
        else models[0][0]
    )

    bundle = {
        "type": "ensemble" if len(models) > 1 else "single",
        "name": model_label,
        "feature_engineer": fe,
        "models": models if len(models) > 1 else None,
        "model": models[0][2] if len(models) == 1 else None,
        "feature_names": fe.get_feature_names_out().tolist(),
        "catalog": _build_catalog_from_df(clean_df),
        "clip_min_lacs": 5.0,
        "clip_max_lacs": 2500.0,
    }
    if bundle["type"] == "ensemble":
        bundle.pop("model", None)
    else:
        bundle.pop("models", None)

    if save_path is not None:
        try:
            joblib.dump(bundle, save_path, compress=3)
        except Exception as exc:
            logger.warning("Could not cache rebuilt model to disk: %s", exc)
    return bundle


def _raw_load_model(model_path: Path = MODEL_PATH, allow_rebuild: bool = True) -> Dict[str, Any]:
    load_err: Optional[Exception] = None
    if model_path.exists():
        try:
            bundle = joblib.load(model_path)
            if isinstance(bundle, dict) and "feature_engineer" in bundle and "catalog" in bundle:
                return bundle
            load_err = ModelLoadError("Invalid model artifact format.")
        except Exception as exc:
            load_err = exc
            logger.warning("Failed loading '%s' (%s: %s). Will attempt self-healing rebuild.", model_path.name, type(exc).__name__, exc)
    else:
        load_err = FileNotFoundError(f"Model file '{model_path.name}' not found.")

    if allow_rebuild:
        try:
            return _train_runtime_bundle(save_path=model_path)
        except Exception as rebuild_exc:
            logger.exception("Fallback model rebuild failed: %s", rebuild_exc)
            raise ModelLoadError(
                f"Unable to load or rebuild the trained Indian housing model. "
                f"Load error: {type(load_err).__name__}: {load_err} | "
                f"Rebuild error: {type(rebuild_exc).__name__}: {rebuild_exc}"
            ) from rebuild_exc

    raise ModelLoadError(
        f"Unable to load the trained Indian housing model ({type(load_err).__name__}: {load_err})."
    ) from load_err


@st.cache_resource(show_spinner="Loading Indian real estate ML model...")
def load_ml_artifacts() -> Dict[str, Any]:
    return _raw_load_model(MODEL_PATH, allow_rebuild=True)


@st.cache_data(show_spinner=False)
def load_dataset(dataset_path: str = str(CLEAN_DATASET_PATH)) -> pd.DataFrame:
    path = Path(dataset_path)
    if path.exists():
        return pd.read_csv(path)
    if RAW_DATASET_PATH.exists():
        from core.indian_features import clean_indian_training_data
        clean_df, _ = clean_indian_training_data(pd.read_csv(RAW_DATASET_PATH))
        return clean_df
    raise FileNotFoundError("Indian housing dataset not found in dataset/ folder.")


@st.cache_data(show_spinner=False)
def load_model_comparison(comparison_path: str = str(MODEL_COMPARISON_PATH)) -> Optional[Dict[str, Any]]:
    path = Path(comparison_path)
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:
        logger.warning("Could not read model_comparison.json: %s", exc)
        return None


def get_location_catalog() -> Dict[str, Any]:
    """Return genuine Indian city -> state/localities/coords lookup from trained bundle."""
    bundle = load_ml_artifacts()
    return bundle.get("catalog", {})


def get_states_list() -> List[str]:
    catalog = get_location_catalog()
    states = sorted({info["state"] for info in catalog.values()})
    return states


def get_cities_for_state(state: str) -> List[str]:
    catalog = get_location_catalog()
    cities = [city for city, info in catalog.items() if info["state"] == state]
    # Sort by listing count descending so top cities appear first
    cities.sort(key=lambda c: catalog[c]["count"], reverse=True)
    return cities


def predict_indian_house_price(
    inputs: Dict[str, Any],
    artifact: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Predict Indian residential property price directly in ₹ Lakhs & ₹."""
    is_valid, errors = validate_indian_property_inputs(inputs)
    if not is_valid:
        raise ValueError(" ".join(errors))

    bundle = artifact if artifact is not None else load_ml_artifacts()
    catalog = bundle.get("catalog", {})

    city = str(inputs["city"]).strip()
    locality = str(inputs["locality"]).strip()
    city_info = catalog.get(city, {})
    state = str(inputs.get("state") or city_info.get("state", "India"))

    # Resolve real coordinates from locality -> city median (repaired inside feature engineer if unseen)
    loc_coords = city_info.get("localities", {}).get(locality)
    if loc_coords:
        lat, lon = float(loc_coords[0]), float(loc_coords[1])
    elif "lat" in city_info and "lon" in city_info:
        lat, lon = float(city_info["lat"]), float(city_info["lon"])
    else:
        lat, lon = float(inputs.get("latitude", 19.076)), float(inputs.get("longitude", 72.877))

    # Build exact raw DataFrame expected by IndianHousingFeatureEngineer
    # Note: raw dataset stores latitude in 'LONGITUDE' and longitude in 'LATITUDE',
    # so pass explicit 'lat' & 'lon' columns directly (handled cleanly by fix_india_lat_lon!)
    row_df = pd.DataFrame([{
        "POSTED_BY": str(inputs["posted_by"]),
        "UNDER_CONSTRUCTION": 1 - int(inputs["ready_to_move"]),
        "RERA": int(inputs["rera"]),
        "BHK_NO.": int(inputs["bhk_no"]),
        "BHK_OR_RK": str(inputs["bhk_or_rk"]),
        "SQUARE_FT": float(inputs["square_ft"]),
        "READY_TO_MOVE": int(inputs["ready_to_move"]),
        "RESALE": int(inputs["resale"]),
        "ADDRESS": f"{locality},{city}",
        "LONGITUDE": lat,
        "LATITUDE": lon,
        "locality": locality,
        "city": city,
        "state": state,
        "lat": lat,
        "lon": lon,
    }])

    fe = bundle["feature_engineer"]
    X_fe = fe.transform(row_df)

    clip_min = float(bundle.get("clip_min_lacs", 5.0))
    clip_max = float(bundle.get("clip_max_lacs", 2500.0))
    model_name = bundle.get("name", "Indian ML Ensemble")

    if bundle.get("type") == "ensemble":
        member_lacs = []
        weighted_log = 0.0
        total_w = 0.0
        for _, weight, m in bundle["models"]:
            p_log = float(m.predict(X_fe)[0])
            p_lacs = float(np.clip(np.expm1(p_log), clip_min, clip_max))
            member_lacs.append(p_lacs)
            weighted_log += weight * p_log
            total_w += weight
        pred_lacs = float(np.clip(np.expm1(weighted_log / max(total_w, 1e-9)), clip_min, clip_max))
        # Honest estimated range using ensemble spread & typical ±12% band
        lower_lacs = max(clip_min, min(min(member_lacs), pred_lacs * 0.88))
        upper_lacs = min(clip_max, max(max(member_lacs), pred_lacs * 1.12))
    else:
        m = bundle["model"]
        p_log = float(m.predict(X_fe)[0])
        pred_lacs = float(np.clip(np.expm1(p_log), clip_min, clip_max))
        lower_lacs = max(clip_min, pred_lacs * 0.86)
        upper_lacs = min(clip_max, pred_lacs * 1.14)

    pred_inr = pred_lacs * 1e5
    sqft = max(float(inputs["square_ft"]), 1.0)
    price_per_sqft = pred_inr / sqft

    clean_inputs = {
        "state": state,
        "city": city,
        "locality": locality,
        "bhk_no": int(inputs["bhk_no"]),
        "bhk_or_rk": str(inputs["bhk_or_rk"]),
        "square_ft": float(inputs["square_ft"]),
        "posted_by": str(inputs["posted_by"]),
        "rera": int(inputs["rera"]),
        "ready_to_move": int(inputs["ready_to_move"]),
        "resale": int(inputs["resale"]),
        "latitude": lat,
        "longitude": lon,
    }

    return {
        "inputs": clean_inputs,
        "model_name": model_name,
        "predicted_price_lacs": pred_lacs,
        "predicted_price_inr": pred_inr,
        "lower_lacs": lower_lacs,
        "upper_lacs": upper_lacs,
        "lower_inr": lower_lacs * 1e5,
        "upper_inr": upper_lacs * 1e5,
        "price_per_sqft": price_per_sqft,
        "city_median_lacs": city_info.get("median_price_lacs"),
        "city_median_ppsqft": city_info.get("median_ppsqft"),
    }


@st.cache_data(show_spinner=False)
def get_model_metrics() -> Optional[Dict[str, Any]]:
    comp = load_model_comparison()
    if comp is None:
        return None
    best = comp["best_model"]
    fi_df = pd.DataFrame(comp.get("feature_importance", []))
    return {
        "model_name": best["name"],
        "n_train": int(comp["n_train"]),
        "n_test": int(comp["n_test"]),
        "n_cities_total": int(comp["n_cities_total"]),
        "n_cities_ui": int(comp["n_cities_ui"]),
        "n_localities_total": int(comp["n_localities_total"]),
        "data_audit": comp["data_audit"],
        "cv_r2_mean": best.get("cv_r2_mean"),
        "cv_r2_log_mean": best.get("cv_r2_log_mean"),
        "r2_score": float(best["test_r2"]),
        "r2_log_score": float(best["test_r2_log"]),
        "rmse_lacs": float(best["test_rmse_lacs"]),
        "mae_lacs": float(best["test_mae_lacs"]),
        "mape_pct": float(best["test_mape_pct"]),
        "baseline_r2": float(comp["baseline_metrics"]["test_r2"]),
        "baseline_r2_log": float(comp["baseline_metrics"]["test_r2_log"]),
        "baseline_rmse_lacs": float(comp["baseline_metrics"]["test_rmse_lacs"]),
        "baseline_mae_lacs": float(comp["baseline_metrics"]["test_mae_lacs"]),
        "all_models": comp.get("all_models", []),
        "feature_importance": fi_df,
        "sample_actual_lacs": np.array(comp.get("sample_test_actual_lacs", [])),
        "sample_pred_lacs": np.array(comp.get("sample_test_pred_lacs", [])),
        "honest_note": comp.get("honest_accuracy_note", ""),
    }


def get_dataset_summary() -> Dict[str, Any]:
    df = load_dataset()
    prices_lacs = df[TARGET_COL].dropna()
    return {
        "rows": int(len(df)),
        "cities": int(df["city"].nunique()),
        "localities": int(df["locality"].nunique()),
        "states": int(df["state"].nunique()),
        "median_lacs": float(prices_lacs.median()),
        "mean_lacs": float(prices_lacs.mean()),
        "median_inr": float(prices_lacs.median() * 1e5),
        "median_ppsqft": float(df["price_per_sqft"].median()),
        "median_sqft": float(df["SQUARE_FT"].median()),
        "top_cities": df["city"].value_counts().head(12).to_dict(),
    }
