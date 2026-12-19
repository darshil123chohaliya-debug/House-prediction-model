# HomePrice AI – Intelligent Indian House Price Prediction System

A full-stack **Indian Real Estate Valuation SaaS Web Application** built with **Streamlit**, **XGBoost**, **LightGBM**, **scikit-learn**, **Plotly**, **SQLite**, **bcrypt**, and **ReportLab** — trained **exclusively** on genuine Indian residential property listings (`dataset/train.csv`).

---

## Dataset Source & Details

- **Source**: Uploaded Indian House Price Prediction dataset (`dataset/train.csv`, `dataset/test.csv`, `dataset/sample_submission.csv`).
- **Raw Records**: `29,451` Indian property listings (`0` missing values).
- **Cleaned Residential Dataset** (`dataset/indian_housing_clean.csv`): **`28,759` listings** (`97.65%` retained) across **250+ Indian cities & towns** and **5,800+ localities**.
- **Data Quality Fixes Applied** (strictly before train/test splitting):
  - Removed **`401` exact duplicate listings** (prevents train/test leakage).
  - Removed clearly erroneous typos (`188` impossible `SQUARE_FT`, `171` extreme price, `21` extreme BHK, `48` extreme ₹/Sq. Ft. entries).
  - Corrected swapped `LATITUDE` / `LONGITUDE` columns in the raw CSV and repaired **`255` out-of-India geocodes** using city medians.
  - Normalized mis-geocoded Mumbai suburb labels (`Lalitpur` / `Maharashtra` → `Mumbai MMR`, `Bangalore` → `Bengaluru`, `Gurgaon` → `Gurugram`, `Secunderabad` → `Hyderabad`).
- **Target Variable**: `TARGET(PRICE_IN_LACS)` — native **Indian Rupees (₹ Lakhs)**. Zero currency conversion.

---

## Model Optimization & Verified Results

Evaluated using an **80/20 stratified holdout split** (`23,007` train / `5,752` untouched test rows across 10 price deciles), **strict inner 5-fold OOF Bayesian target encoding**, and **5-fold Cross-Validation** inside `X_train` with zero data leakage (`train_indian_model.py`):

| Model | 5-Fold CV R² | Test R² (₹) | Test Log-R² | RMSE (₹ L) | MAE (₹ L) | MAPE |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Baseline RandomForest (Raw Features) | — | `0.7903` | `0.8152` | `₹65.96 L` | `₹25.60 L` | `29.2%` |
| RandomForest (Engineered + Log Target) | `0.8524` | `0.8435` | `0.8983` | `₹56.97 L` | `₹19.72 L` | `19.8%` |
| ExtraTrees (Engineered + Log Target) | `0.8537` | `0.8511` | `0.9000` | `₹55.58 L` | `₹19.24 L` | `19.5%` |
| HistGradientBoosting (Engineered + Log) | `0.8574` | `0.8503` | `0.9025` | `₹55.73 L` | `₹19.79 L` | `19.5%` |
| GradientBoosting (Engineered + Log) | `0.8591` | `0.8514` | `0.8960` | `₹55.51 L` | `₹20.40 L` | `20.4%` |
| LightGBM (Engineered + Log Target) | `0.8669` | `0.8610` | `0.9057` | `₹53.69 L` | `₹19.09 L` | `19.2%` |
| XGBoost (Engineered + Log Target) | `0.8686` | `0.8650` | `0.9052` | `₹52.91 L` | `₹19.19 L` | `19.2%` |
| **🏆 Weighted Ensemble (55.9% XGB + 44.1% LGB)** | **`0.8686`** | **`0.8642`** | **`0.9060`** | **`₹53.07 L`** | **`₹19.06 L`** | **`19.1%`** |

- **Artifact Size**: `indian_model.pkl` is **`3.41 MB`** (compact & ready for GitHub / Streamlit Community Cloud).
- **Honest Note on R²**: `R²` measures explained variance (not classification accuracy). Listing-level Indian real estate data does not record floor number, building age, furnishing quality, parking, or society amenities, which introduces genuine variance across similar listings.

---

## Features

- **Indian Property Prediction Form**:
  - Cascading **State → City → Locality** dropdowns built straight from real Indian listings.
  - **BHK / RK**, **Built-up Area (Sq. Ft.)**, **Possession Status** (`Ready to Move` / `Under Construction`), **RERA Approved**, **Transaction Type** (`Resale` / `New Booking`), and **Posted By** (`Dealer` / `Owner` / `Builder`).
  - Instant realistic default estimate on page load with city-median benchmark gauge.
  - Native **Indian Rupee (`₹`) formatting** (`₹25,00,000`, `₹45.50 Lakhs`, `₹1.25 Cr`) and rate per Sq. Ft.
- **Secure Authentication**: Bcrypt password hashing (12 rounds), email validation, duplicate registration prevention, password strength meter, show/hide toggle, session timeout, and logout.
- **Executive Dashboard**: Personalized greeting, Total Predictions, Latest Estimate, Average Estimate, Holdout R², personal valuation trend chart, top Indian cities chart, and recent history table.
- **User-Isolated Prediction History**: SQLite storage strictly scoped by authenticated `user_id`, search/city filter/sort, expandable detail cards, PDF download, confirmed deletion, and CSV export.
- **Interactive Analytics**: Price distribution in ₹, BHK comparison, RERA & Possession rate impact, Top 15 Indian Cities chart, India geographic scatter map (corrected lat/lon), Data Quality Audit, Model Comparison table, feature importances, and personal trend charts.
- **PDF Valuation Reports**: Executive ReportLab PDF reports strictly in Indian Rupees (`Rs.`), Lakhs, Crores, and Sq. Ft. with valuation disclaimer.

---

## Project Structure

```text
├── app.py                        # Streamlit entry point (auth gate + routing)
├── train_indian_model.py         # Leak-free Indian ML benchmark & training script
├── indian_model.pkl              # Active optimized ensemble (3.41 MB)
├── model_comparison.json         # Verified benchmark & data audit report
├── dataset/
│   ├── train.csv                 # Original Indian housing listings (29,451 rows)
│   ├── test.csv                  # Original test file (68,720 rows)
│   ├── sample_submission.csv     # Sample submission file
│   └── indian_housing_clean.csv  # Cleaned dataset for analytics (28,759 rows)
├── config/
│   └── settings.py               # App config, Indian defaults & theme palette
├── core/
│   ├── auth.py                   # bcrypt auth & session management
│   ├── database.py               # SQLite schema & user-isolated CRUD
│   ├── indian_features.py        # Leak-free Indian feature engineering & OOF encoding
│   ├── ml_service.py             # Model loading, catalog & INR prediction service
│   ├── pdf_service.py            # Indian PDF valuation report builder
│   └── utils.py                  # INR/Lakhs/Cr formatters, validators, CSV export
├── ui/
│   ├── styles.py                 # Navy / White / Teal SaaS CSS theme
│   ├── components.py             # Sidebar, SVG logo, headers, KPI & empty states
│   ├── auth_pages.py             # Split-screen Login & Registration UI
│   ├── dashboard_page.py         # Executive Dashboard
│   ├── predict_page.py           # State/City/Locality Prediction Engine
│   ├── history_page.py           # Private History, Delete, PDF & CSV Export
│   └── analytics_page.py         # Indian Market & Model Analytics
├── tests/
│   └── test_app.py               # Automated verification suite
├── requirements.txt
├── .env.example
└── .gitignore
```

---

## Installation & Running Locally

```powershell
# 1. Install dependencies
python -m pip install -r requirements.txt

# 2. (Optional) Configure local environment
copy .env.example .env

# 3. (Optional) Re-train & benchmark Indian ML models
python train_indian_model.py

# 4. Run the web application
streamlit run app.py

# 5. Run automated tests
python -m pytest tests/test_app.py -v
```

## Deploying on Streamlit Community Cloud

1. Push this repository to GitHub (`.env`, `.streamlit/secrets.toml`, and `data/*.db` are ignored via `.gitignore`).
2. `indian_model.pkl` is only **3.41 MB**, so it deploys directly without Git LFS.
3. On [share.streamlit.io](https://share.streamlit.io/), choose your repository/branch and set **Main file path** to `app.py`.
