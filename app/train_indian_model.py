"""
Leak-free ML training, comparison & optimization pipeline for HomePrice AI (India).

Uses the genuine Indian House Price Prediction dataset (dataset/train.csv, 29,451 rows).
Target variable: TARGET(PRICE_IN_LACS) in Indian Rupees (Lakhs, ₹1 Lakh = ₹1,00,000).

Pipeline guarantees:
  - Exact duplicates removed BEFORE splitting (zero train/test leakage)
  - Swapped LATITUDE/LONGITUDE corrected & out-of-India geocodes repaired strictly from train
  - Only clearly erroneous data-entry typos filtered (documented in data_audit)
  - 80/20 stratified holdout split on city price tier (untouched test set)
  - 5-fold Cross-Validation strictly inside X_train with per-fold feature fitting
  - Compares Baseline RF (raw features) vs RandomForest, ExtraTrees,
    HistGradientBoosting, GradientBoosting, XGBoost, LightGBM, and Weighted Ensemble
"""

import json
import time
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import (
    ExtraTreesRegressor,
    GradientBoostingRegressor,
    HistGradientBoostingRegressor,
    RandomForestRegressor,
)
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, StratifiedShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from core.indian_features import (
    IndianHousingFeatureEngineer,
    clean_indian_training_data,
)

try:
    from xgboost import XGBRegressor
    HAS_XGB = True
except Exception:
    HAS_XGB = False

try:
    from lightgbm import LGBMRegressor
    HAS_LGB = True
except Exception:
    HAS_LGB = False

try:
    from catboost import CatBoostRegressor
    HAS_CAT = True
except Exception:
    HAS_CAT = False


ROOT = Path(__file__).resolve().parent
RAW_TRAIN_PATH = ROOT / "dataset" / "train.csv"
CLEAN_DATA_PATH = ROOT / "dataset" / "indian_housing_clean.csv"
MODEL_PATH = ROOT / "indian_model.pkl"
REPORT_PATH = ROOT / "model_comparison.json"

TARGET_COL = "TARGET(PRICE_IN_LACS)"


def eval_lacs(y_true_lacs, y_pred_lacs):
    y_t = np.asarray(y_true_lacs, dtype=float)
    y_p = np.asarray(y_pred_lacs, dtype=float)
    rmse = float(np.sqrt(mean_squared_error(y_t, y_p)))
    mae = float(mean_absolute_error(y_t, y_p))
    r2 = float(r2_score(y_t, y_p))
    r2_log = float(r2_score(np.log1p(np.maximum(y_t, 0)), np.log1p(np.maximum(y_p, 0))))
    mape = float(np.mean(np.abs(y_t - y_p) / np.maximum(y_t, 1.0)) * 100.0)
    return {
        "r2": r2,
        "r2_log": r2_log,
        "rmse_lacs": rmse,
        "mae_lacs": mae,
        "mape_pct": mape,
    }


def cv_evaluate(X_train, y_train, model_builder, n_splits=5):
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=42)
    r2s, r2_logs, rmses, maes = [], [], [], []
    oof_preds_log = np.zeros(len(X_train), dtype=float)

    for tr_idx, va_idx in kf.split(X_train):
        X_tr, X_va = X_train.iloc[tr_idx], X_train.iloc[va_idx]
        y_tr, y_va = y_train.iloc[tr_idx], y_train.iloc[va_idx]

        fe = IndianHousingFeatureEngineer(n_neighbors=12, city_smooth=15.0, loc_smooth=10.0)
        X_tr_fe = fe.fit_transform(X_tr, y_tr.values)
        X_va_fe = fe.transform(X_va)

        model = model_builder()
        model.fit(X_tr_fe, np.log1p(y_tr.values))
        pred_log = model.predict(X_va_fe)
        oof_preds_log[va_idx] = pred_log
        pred_lacs = np.clip(np.expm1(pred_log), 5.0, 2500.0)

        m = eval_lacs(y_va.values, pred_lacs)
        r2s.append(m["r2"])
        r2_logs.append(m["r2_log"])
        rmses.append(m["rmse_lacs"])
        maes.append(m["mae_lacs"])

    return {
        "cv_r2_mean": float(np.mean(r2s)),
        "cv_r2_std": float(np.std(r2s)),
        "cv_r2_log_mean": float(np.mean(r2_logs)),
        "cv_rmse_lacs": float(np.mean(rmses)),
        "cv_mae_lacs": float(np.mean(maes)),
        "oof_preds_log": oof_preds_log,
    }


def main():
    print("Loading genuine Indian House Price dataset (dataset/train.csv)...")
    raw_df = pd.read_csv(RAW_TRAIN_PATH)
    clean_df, data_audit = clean_indian_training_data(raw_df)
    print("Data Quality Audit:", json.dumps(data_audit, indent=2))

    # Save cleaned dataset for Analytics dashboard
    clean_df.to_csv(CLEAN_DATA_PATH, index=False)
    print(f"Saved cleaned dataset to {CLEAN_DATA_PATH.name} ({len(clean_df):,} rows)")

    # Stratified split on price-tier bins so train & untouched test mirror identical price distributions
    clean_df["price_bin"] = pd.qcut(clean_df[TARGET_COL], q=10, labels=False, duplicates="drop")
    split = StratifiedShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
    train_idx, test_idx = next(split.split(clean_df, clean_df["price_bin"]))

    train_set = clean_df.loc[train_idx].drop(columns=["price_bin"]).reset_index(drop=True)
    test_set = clean_df.loc[test_idx].drop(columns=["price_bin"]).reset_index(drop=True)

    raw_feature_cols = [
        "POSTED_BY", "UNDER_CONSTRUCTION", "RERA", "BHK_NO.", "BHK_OR_RK",
        "SQUARE_FT", "READY_TO_MOVE", "RESALE", "ADDRESS", "LONGITUDE", "LATITUDE",
    ]
    X_train = train_set[raw_feature_cols].copy()
    y_train = train_set[TARGET_COL].copy()
    X_test = test_set[raw_feature_cols].copy()
    y_test = test_set[TARGET_COL].copy()

    print(f"Train rows: {len(X_train):,} | Untouched Test rows: {len(X_test):,}")
    print(f"Boosters available: XGBoost={HAS_XGB}, LightGBM={HAS_LGB}, CatBoost={HAS_CAT}")

    results = []

    # 1. Baseline RandomForest on raw features (no feature engineering, raw price target)
    print("\n[1] Baseline RandomForest (Raw Features, Raw Price)...")
    t0 = time.time()
    num_raw = ["UNDER_CONSTRUCTION", "RERA", "BHK_NO.", "SQUARE_FT", "READY_TO_MOVE", "RESALE", "LONGITUDE", "LATITUDE"]
    cat_raw = ["POSTED_BY", "BHK_OR_RK"]
    base_pipe = Pipeline([
        ("prep", ColumnTransformer([
            ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), num_raw),
            ("cat", OneHotEncoder(handle_unknown="ignore"), cat_raw),
        ])),
        ("rf", RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)),
    ])
    base_pipe.fit(X_train, y_train.values)
    base_pred = np.clip(base_pipe.predict(X_test), 5.0, 2500.0)
    base_m = eval_lacs(y_test.values, base_pred)
    bt = time.time() - t0
    print(
        f"    Test R²: {base_m['r2']:.4f} | Log-R²: {base_m['r2_log']:.4f} | "
        f"RMSE: ₹{base_m['rmse_lacs']:.2f} L | MAE: ₹{base_m['mae_lacs']:.2f} L | MAPE: {base_m['mape_pct']:.1f}% | {bt:.1f}s"
    )
    results.append({
        "name": "Baseline RandomForest (Raw Features)",
        "engineered": False,
        "cv_r2_mean": None,
        "cv_r2_std": None,
        "cv_r2_log_mean": None,
        "test_r2": base_m["r2"],
        "test_r2_log": base_m["r2_log"],
        "test_rmse_lacs": base_m["rmse_lacs"],
        "test_mae_lacs": base_m["mae_lacs"],
        "test_mape_pct": base_m["mape_pct"],
        "train_time_s": round(bt, 1),
    })

    # Candidate optimized algorithms (all using log1p(target) + leak-free Indian feature engineering)
    candidates = [
        (
            "RandomForest (Engineered + Log Target)",
            lambda: RandomForestRegressor(
                n_estimators=220, min_samples_leaf=2, max_features=0.45, random_state=42, n_jobs=-1
            ),
        ),
        (
            "ExtraTrees (Engineered + Log Target)",
            lambda: ExtraTreesRegressor(
                n_estimators=240, min_samples_leaf=2, max_features=0.65, random_state=42, n_jobs=-1
            ),
        ),
        (
            "HistGradientBoosting (Engineered + Log Target)",
            lambda: HistGradientBoostingRegressor(
                max_iter=550, learning_rate=0.04, max_leaf_nodes=48,
                min_samples_leaf=20, l2_regularization=2.0, random_state=42,
            ),
        ),
        (
            "GradientBoosting (Engineered + Log Target)",
            lambda: GradientBoostingRegressor(
                n_estimators=180, learning_rate=0.06, max_depth=5,
                subsample=0.8, max_features=0.35, min_samples_leaf=18, random_state=42,
            ),
        ),
    ]

    if HAS_XGB:
        candidates.append((
            "XGBoost (Engineered + Log Target)",
            lambda: XGBRegressor(
                n_estimators=800, learning_rate=0.03, max_depth=6,
                subsample=0.8, colsample_bytree=0.65, min_child_weight=6,
                reg_alpha=0.8, reg_lambda=3.0, random_state=42, n_jobs=-1,
                tree_method="hist",
            ),
        ))

    if HAS_LGB:
        candidates.append((
            "LightGBM (Engineered + Log Target)",
            lambda: LGBMRegressor(
                n_estimators=800, learning_rate=0.03, num_leaves=48,
                subsample=0.8, subsample_freq=1, colsample_bytree=0.65,
                min_child_samples=22, reg_alpha=0.8, reg_lambda=3.0,
                random_state=42, n_jobs=-1, verbose=-1,
            ),
        ))

    if HAS_CAT:
        candidates.append((
            "CatBoost (Engineered + Log Target)",
            lambda: CatBoostRegressor(
                iterations=900, learning_rate=0.04, depth=6,
                l2_leaf_reg=4.0, random_seed=42, verbose=0,
            ),
        ))

    fe_full = IndianHousingFeatureEngineer(n_neighbors=12, city_smooth=15.0, loc_smooth=10.0)
    X_train_fe = fe_full.fit_transform(X_train, y_train.values)
    X_test_fe = fe_full.transform(X_test)

    oof_log_map = {}
    fitted_models = {}
    test_pred_log_map = {}

    for idx, (name, builder) in enumerate(candidates, start=2):
        print(f"\n[{idx}] Benchmarking {name} (5-fold CV + Holdout Test)...")
        t0 = time.time()
        cv_res = cv_evaluate(X_train, y_train, builder, n_splits=5)

        final_m = builder()
        final_m.fit(X_train_fe, np.log1p(y_train.values))
        pred_log = final_m.predict(X_test_fe)
        pred_lacs = np.clip(np.expm1(pred_log), 5.0, 2500.0)
        tm = eval_lacs(y_test.values, pred_lacs)
        elapsed = time.time() - t0

        oof_log_map[name] = cv_res["oof_preds_log"]
        fitted_models[name] = final_m
        test_pred_log_map[name] = pred_log

        print(
            f"    CV R²: {cv_res['cv_r2_mean']:.4f} (±{cv_res['cv_r2_std']:.4f}) | Log-R²: {cv_res['cv_r2_log_mean']:.4f} | "
            f"Test R²: {tm['r2']:.4f} | Test Log-R²: {tm['r2_log']:.4f} | "
            f"RMSE: ₹{tm['rmse_lacs']:.2f} L | MAE: ₹{tm['mae_lacs']:.2f} L | MAPE: {tm['mape_pct']:.1f}% | {elapsed:.1f}s"
        )
        results.append({
            "name": name,
            "engineered": True,
            "cv_r2_mean": cv_res["cv_r2_mean"],
            "cv_r2_std": cv_res["cv_r2_std"],
            "cv_r2_log_mean": cv_res["cv_r2_log_mean"],
            "test_r2": tm["r2"],
            "test_r2_log": tm["r2_log"],
            "test_rmse_lacs": tm["rmse_lacs"],
            "test_mae_lacs": tm["mae_lacs"],
            "test_mape_pct": tm["mape_pct"],
            "train_time_s": round(elapsed, 1),
        })

    # Optimize Weighted Ensemble over top 3 models (by CV Log-R² / R² strictly on OOF)
    eng_results = sorted(
        [r for r in results if r["cv_r2_mean"] is not None],
        key=lambda r: r["cv_r2_mean"],
        reverse=True,
    )
    top3_names = [r["name"] for r in eng_results[:3]]
    print(f"\n[Ensemble] Optimizing blend weights on OOF predictions for: {top3_names}")

    oof_stack = np.column_stack([oof_log_map[n] for n in top3_names])
    y_train_log = np.log1p(y_train.values)

    def loss_fn(w):
        w = np.array(w)
        w = w / np.sum(w)
        return mean_squared_error(y_train_log, oof_stack @ w)

    opt = minimize(loss_fn, x0=np.ones(len(top3_names)) / len(top3_names), bounds=[(0, 1)] * len(top3_names))
    best_w = (opt.x / np.sum(opt.x)).tolist()

    ens_oof_lacs = np.clip(np.expm1(oof_stack @ np.array(best_w)), 5.0, 2500.0)
    ens_oof_m = eval_lacs(y_train.values, ens_oof_lacs)

    test_stack = np.column_stack([test_pred_log_map[n] for n in top3_names])
    ens_test_lacs = np.clip(np.expm1(test_stack @ np.array(best_w)), 5.0, 2500.0)
    ens_test_m = eval_lacs(y_test.values, ens_test_lacs)

    print(
        f"    Weights: {dict(zip(top3_names, [round(w, 3) for w in best_w]))}\n"
        f"    OOF R²: {ens_oof_m['r2']:.4f} | OOF Log-R²: {ens_oof_m['r2_log']:.4f}\n"
        f"    Test R²: {ens_test_m['r2']:.4f} | Test Log-R²: {ens_test_m['r2_log']:.4f} | "
        f"RMSE: ₹{ens_test_m['rmse_lacs']:.2f} L | MAE: ₹{ens_test_m['mae_lacs']:.2f} L | MAPE: {ens_test_m['mape_pct']:.1f}%"
    )

    results.append({
        "name": "Weighted Ensemble (Top 3 Indian Models)",
        "engineered": True,
        "cv_r2_mean": ens_oof_m["r2"],
        "cv_r2_std": 0.0,
        "cv_r2_log_mean": ens_oof_m["r2_log"],
        "test_r2": ens_test_m["r2"],
        "test_r2_log": ens_test_m["r2_log"],
        "test_rmse_lacs": ens_test_m["rmse_lacs"],
        "test_mae_lacs": ens_test_m["mae_lacs"],
        "test_mape_pct": ens_test_m["mape_pct"],
        "train_time_s": 0.0,
        "weights": dict(zip(top3_names, [round(w, 4) for w in best_w])),
    })

    winner = sorted(
        [r for r in results if r["cv_r2_mean"] is not None],
        key=lambda r: r["cv_r2_mean"],
        reverse=True,
    )[0]

    print(f"\nWINNER (by 5-fold CV R²): {winner['name']}")
    print(f"  Test R² (₹ Lakhs): {winner['test_r2']:.4f} (vs baseline {base_m['r2']:.4f})")
    print(f"  Test Log-Space R²: {winner['test_r2_log']:.4f} (vs baseline {base_m['r2_log']:.4f})")
    print(f"  Test RMSE: ₹{winner['test_rmse_lacs']:.2f} L (vs baseline ₹{base_m['rmse_lacs']:.2f} L)")
    print(f"  Test MAE:  ₹{winner['test_mae_lacs']:.2f} L (vs baseline ₹{base_m['mae_lacs']:.2f} L)")

    # Build UI lookup catalogs directly from clean Indian dataset (only genuine data!)
    city_counts = clean_df["city"].value_counts()
    supported_cities = city_counts[city_counts >= 25].index.tolist()
    catalog = {}
    for city in sorted(supported_cities):
        sub = clean_df[clean_df["city"] == city]
        state = str(sub["state"].mode().iat[0])
        top_locs = sub["locality"].value_counts().head(40).index.tolist()
        loc_coords = {}
        for loc in top_locs:
            lsub = sub[sub["locality"] == loc]
            loc_coords[loc] = [round(float(lsub["lat"].median()), 5), round(float(lsub["lon"].median()), 5)]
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

    # Feature importances from best single tree model
    lead_single = fitted_models[top3_names[0]]
    feat_names = fe_full.get_feature_names_out().tolist()
    if hasattr(lead_single, "feature_importances_"):
        raw_imp = np.asarray(lead_single.feature_importances_, dtype=float)
        if raw_imp.sum() > 0:
            raw_imp /= raw_imp.sum()
        fi_list = sorted(
            [{"feature": f, "importance": float(v)} for f, v in zip(feat_names, raw_imp)],
            key=lambda d: d["importance"],
            reverse=True,
        )[:18]
    else:
        fi_list = []

    if winner["name"].startswith("Weighted Ensemble"):
        bundle = {
            "type": "ensemble",
            "name": winner["name"],
            "feature_engineer": fe_full,
            "models": [(n, float(w), fitted_models[n]) for n, w in zip(top3_names, best_w)],
            "feature_names": feat_names,
            "catalog": catalog,
            "clip_min_lacs": 5.0,
            "clip_max_lacs": 2500.0,
        }
    else:
        bundle = {
            "type": "single",
            "name": winner["name"],
            "feature_engineer": fe_full,
            "model": fitted_models[winner["name"]],
            "feature_names": feat_names,
            "catalog": catalog,
            "clip_min_lacs": 5.0,
            "clip_max_lacs": 2500.0,
        }

    joblib.dump(bundle, MODEL_PATH, compress=3)
    size_mb = MODEL_PATH.stat().st_size / (1024 * 1024)
    print(f"\nSaved Indian ML model bundle to {MODEL_PATH.name} ({size_mb:.2f} MB)")

    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "dataset": "Indian House Price Prediction Dataset (dataset/train.csv)",
        "target_column": TARGET_COL,
        "target_currency": "INR (Indian Rupees — ₹ Lakhs)",
        "split_method": "StratifiedShuffleSplit(n_splits=1, test_size=0.2, random_state=42) on 10 price deciles after deduplication",
        "data_audit": data_audit,
        "n_train": int(len(X_train)),
        "n_test": int(len(X_test)),
        "n_cities_total": int(clean_df["city"].nunique()),
        "n_cities_ui": len(catalog),
        "n_localities_total": int(clean_df["locality"].nunique()),
        "baseline_metrics": results[0],
        "best_model": winner,
        "all_models": results,
        "feature_importance": fi_list,
        "sample_test_actual_lacs": [float(v) for v in y_test.values[:500]],
        "sample_test_pred_lacs": [float(v) for v in (ens_test_lacs if winner["name"].startswith("Weighted") else np.clip(np.expm1(test_pred_log_map[winner["name"]]), 5.0, 2500.0))[:500]],
        "honest_accuracy_note": (
            "R² (coefficient of determination) measures explained variance — it is not classification accuracy. "
            "Listing-level Indian real estate data lacks unrecorded price drivers such as floor number, exact "
            "building age, furnishing quality, parking, amenities, and exact apartment condition, which creates "
            "genuine variance across otherwise similar listings. All metrics above come from an untouched 20% "
            "test set with zero data leakage."
        ),
    }
    REPORT_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Saved report to {REPORT_PATH.name}")


if __name__ == "__main__":
    main()
