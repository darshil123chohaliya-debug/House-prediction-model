import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.model_selection import KFold
from sklearn.neighbors import NearestNeighbors


# Real Indian metropolitan coordinates (lat, lon) — public geography, zero target data
INDIA_METROS = {
    "mumbai": (19.0760, 72.8777),
    "delhi": (28.6139, 77.2090),
    "bengaluru": (12.9716, 77.5946),
    "hyderabad": (17.3850, 78.4867),
    "chennai": (13.0827, 80.2707),
    "kolkata": (22.5726, 88.3639),
    "pune": (18.5204, 73.8567),
    "ahmedabad": (23.0225, 72.5714),
    "surat": (21.1702, 72.8311),
    "jaipur": (26.9124, 75.7873),
}

# Known city name normalization inside the Kaggle Indian House Price dataset
CITY_NORMALIZATION = {
    "Lalitpur": "Mumbai MMR",
    "Maharashtra": "Mumbai MMR",
    "Bangalore": "Bengaluru",
    "Gurgaon": "Gurugram",
    "Secunderabad": "Hyderabad",
}

CITY_TO_STATE = {
    "Mumbai": "Maharashtra",
    "Mumbai MMR": "Maharashtra",
    "Pune": "Maharashtra",
    "Nagpur": "Maharashtra",
    "Palghar": "Maharashtra",
    "Nashik": "Maharashtra",
    "Aurangabad": "Maharashtra",
    "Thane": "Maharashtra",
    "Navi Mumbai": "Maharashtra",
    "Bengaluru": "Karnataka",
    "Mangalore": "Karnataka",
    "Mysore": "Karnataka",
    "Hubli": "Karnataka",
    "Noida": "Uttar Pradesh",
    "Ghaziabad": "Uttar Pradesh",
    "Lucknow": "Uttar Pradesh",
    "Kanpur": "Uttar Pradesh",
    "Agra": "Uttar Pradesh",
    "Varanasi": "Uttar Pradesh",
    "Meerut": "Uttar Pradesh",
    "Allahabad": "Uttar Pradesh",
    "Gurugram": "Haryana",
    "Faridabad": "Haryana",
    "Sonipat": "Haryana",
    "Panchkula": "Haryana",
    "Panipat": "Haryana",
    "Bahadurgarh": "Haryana",
    "Rohtak": "Haryana",
    "Karnal": "Haryana",
    "Kolkata": "West Bengal",
    "Siliguri": "West Bengal",
    "Durgapur": "West Bengal",
    "Chennai": "Tamil Nadu",
    "Coimbatore": "Tamil Nadu",
    "Madurai": "Tamil Nadu",
    "Trichy": "Tamil Nadu",
    "Jaipur": "Rajasthan",
    "Bhiwadi": "Rajasthan",
    "Jodhpur": "Rajasthan",
    "Udaipur": "Rajasthan",
    "Kota": "Rajasthan",
    "Ajmer": "Rajasthan",
    "Chandigarh": "Chandigarh",
    "Mohali": "Punjab",
    "Ludhiana": "Punjab",
    "Jalandhar": "Punjab",
    "Amritsar": "Punjab",
    "Zirakpur": "Punjab",
    "Vadodara": "Gujarat",
    "Surat": "Gujarat",
    "Ahmedabad": "Gujarat",
    "Gandhinagar": "Gujarat",
    "Rajkot": "Gujarat",
    "Vapi": "Gujarat",
    "Indore": "Madhya Pradesh",
    "Bhopal": "Madhya Pradesh",
    "Gwalior": "Madhya Pradesh",
    "Jabalpur": "Madhya Pradesh",
    "Bhubaneswar": "Odisha",
    "Cuttack": "Odisha",
    "Kochi": "Kerala",
    "Thrissur": "Kerala",
    "Thiruvananthapuram": "Kerala",
    "Kozhikode": "Kerala",
    "Visakhapatnam": "Andhra Pradesh",
    "Vijayawada": "Andhra Pradesh",
    "Guntur": "Andhra Pradesh",
    "Hyderabad": "Telangana",
    "Goa": "Goa",
    "Dehradun": "Uttarakhand",
    "Haridwar": "Uttarakhand",
    "Rishikesh": "Uttarakhand",
    "Ranchi": "Jharkhand",
    "Jamshedpur": "Jharkhand",
    "Dhanbad": "Jharkhand",
    "Patna": "Bihar",
    "Guwahati": "Assam",
    "Raipur": "Chhattisgarh",
    "Bilaspur": "Chhattisgarh",
    "Baddi": "Himachal Pradesh",
    "Shimla": "Himachal Pradesh",
    "New Delhi": "Delhi",
    "Delhi": "Delhi",
}


def haversine_km(lat1, lon1, lat2, lon2):
    r = 6371.0
    lat1_r, lon1_r = np.radians(lat1), np.radians(lon1)
    lat2_r, lon2_r = np.radians(lat2), np.radians(lon2)
    dlat = lat2_r - lat1_r
    dlon = lon2_r - lon1_r
    a = np.sin(dlat / 2.0) ** 2 + np.cos(lat1_r) * np.cos(lat2_r) * np.sin(dlon / 2.0) ** 2
    return 2.0 * r * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))


def parse_address(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    if "locality" in out.columns and "city" in out.columns:
        out["locality"] = out["locality"].astype(str).str.strip()
        out["city"] = out["city"].astype(str).str.strip().replace(CITY_NORMALIZATION)
    else:
        parts = out["ADDRESS"].astype(str).str.rsplit(",", n=1, expand=True)
        out["locality"] = parts[0].str.strip()
        raw_city = parts[1].str.strip() if parts.shape[1] > 1 else pd.Series("Unknown", index=out.index)
        out["city"] = raw_city.replace(CITY_NORMALIZATION)
    out["state"] = out["city"].map(CITY_TO_STATE).fillna("Other Indian Regions")
    return out


def fix_india_lat_lon(df: pd.DataFrame) -> pd.DataFrame:
    """Fix swapped LATITUDE/LONGITUDE in raw Kaggle Indian housing CSV."""
    out = df.copy()
    if "lat" in out.columns and "lon" in out.columns:
        return out
    raw_a = pd.to_numeric(out["LONGITUDE"], errors="coerce").values
    raw_b = pd.to_numeric(out["LATITUDE"], errors="coerce").values
    is_swapped = (np.nanmedian(raw_a) < 40.0) and (np.nanmedian(raw_b) > 60.0)
    if is_swapped:
        out["lat"] = raw_a
        out["lon"] = raw_b
    else:
        out["lat"] = raw_b
        out["lon"] = raw_a
    return out


def clean_indian_training_data(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Remove exact duplicates & impossible data-entry typos (transparently audited)."""
    audit = {"raw_rows": int(len(df))}
    clean = df.copy()

    before_dup = len(clean)
    clean = clean.drop_duplicates().reset_index(drop=True)
    audit["exact_duplicates_removed"] = int(before_dup - len(clean))

    clean = parse_address(clean)
    clean = fix_india_lat_lon(clean)

    valid_sqft = (clean["SQUARE_FT"] >= 150.0) & (clean["SQUARE_FT"] <= 15000.0)
    valid_price = (clean["TARGET(PRICE_IN_LACS)"] >= 5.0) & (clean["TARGET(PRICE_IN_LACS)"] <= 2500.0)
    valid_bhk = (clean["BHK_NO."] >= 1) & (clean["BHK_NO."] <= 8)
    ppsqft = (clean["TARGET(PRICE_IN_LACS)"] * 1e5) / np.maximum(clean["SQUARE_FT"], 1.0)
    valid_ppsqft = (ppsqft >= 700.0) & (ppsqft <= 80000.0)

    mask = valid_sqft & valid_price & valid_bhk & valid_ppsqft
    audit["invalid_sqft_removed"] = int((~valid_sqft).sum())
    audit["extreme_price_removed"] = int((~valid_price).sum())
    audit["extreme_bhk_removed"] = int((~valid_bhk).sum())
    audit["extreme_ppsqft_removed"] = int((valid_sqft & valid_price & valid_bhk & ~valid_ppsqft).sum())

    clean = clean.loc[mask].reset_index(drop=True)

    in_india = (clean["lat"].between(6.0, 37.5)) & (clean["lon"].between(68.0, 98.0))
    audit["geocodes_repaired"] = int((~in_india).sum())
    city_lat = clean.loc[in_india].groupby("city")["lat"].median()
    city_lon = clean.loc[in_india].groupby("city")["lon"].median()
    global_lat = float(clean.loc[in_india, "lat"].median())
    global_lon = float(clean.loc[in_india, "lon"].median())
    clean.loc[~in_india, "lat"] = clean.loc[~in_india, "city"].map(city_lat).fillna(global_lat)
    clean.loc[~in_india, "lon"] = clean.loc[~in_india, "city"].map(city_lon).fillna(global_lon)

    clean["price_per_sqft"] = (clean["TARGET(PRICE_IN_LACS)"] * 1e5) / clean["SQUARE_FT"]
    clean["price_in_inr"] = clean["TARGET(PRICE_IN_LACS)"] * 1e5
    audit["clean_rows"] = int(len(clean))
    audit["retained_pct"] = round(len(clean) / max(audit["raw_rows"], 1) * 100, 2)
    return clean, audit


class IndianHousingFeatureEngineer(BaseEstimator, TransformerMixin):
    """
    Leak-free feature engineer for Indian real estate listings using STRICT
    inner 5-fold out-of-fold (OOF) Bayesian target encoding inside fit_transform()
    (avoids leave-one-out negative correlation on small localities) and full
    training statistics at validation/test/inference time.
    """

    def __init__(self, n_neighbors: int = 12, city_smooth: float = 15.0, loc_smooth: float = 10.0, te_folds: int = 5):
        self.n_neighbors = n_neighbors
        self.city_smooth = city_smooth
        self.loc_smooth = loc_smooth
        self.te_folds = te_folds

    def _prepare_df(self, X: pd.DataFrame) -> pd.DataFrame:
        df = X.copy()
        df = parse_address(df)
        df = fix_india_lat_lon(df)
        return df.reset_index(drop=True)

    @staticmethod
    def _coords_to_km(lat_lon: np.ndarray) -> np.ndarray:
        lat_km = lat_lon[:, 0] * 111.0
        lon_km = lat_lon[:, 1] * 111.0 * np.cos(np.radians(21.5))
        return np.column_stack([lat_km, lon_km])

    def _repair_coords(self, df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        cities = df["city"].astype(str).values
        lat = pd.to_numeric(df["lat"], errors="coerce").values.astype(float).copy()
        lon = pd.to_numeric(df["lon"], errors="coerce").values.astype(float).copy()
        for i in range(len(df)):
            if not (6.0 <= lat[i] <= 37.5 and 68.0 <= lon[i] <= 98.0):
                clat, clon = self.city_coords_.get(cities[i], (self.global_lat_, self.global_lon_))
                lat[i], lon[i] = clat, clon
        return lat, lon

    def _base_features(self, df: pd.DataFrame) -> pd.DataFrame:
        out = pd.DataFrame(index=df.index)
        sqft = np.maximum(pd.to_numeric(df["SQUARE_FT"], errors="coerce").fillna(1175.0).values, 100.0)
        bhk = np.clip(pd.to_numeric(df["BHK_NO."], errors="coerce").fillna(2.0).values, 1.0, 8.0)

        out["sqft"] = sqft
        out["log_sqft"] = np.log1p(sqft)
        out["sqrt_sqft"] = np.sqrt(sqft)
        out["bhk"] = bhk
        out["sqft_per_bhk"] = sqft / bhk
        out["log_sqft_per_bhk"] = np.log1p(sqft / bhk)
        out["bhk_x_log_sqft"] = bhk * np.log1p(sqft)
        out["is_rk"] = (df["BHK_OR_RK"].astype(str).str.upper() == "RK").astype(float).values
        out["is_1bhk"] = (bhk == 1).astype(float)
        out["is_luxury_bhk"] = (bhk >= 4).astype(float)

        rera = pd.to_numeric(df["RERA"], errors="coerce").fillna(0).values.astype(float)
        ready = pd.to_numeric(df["READY_TO_MOVE"], errors="coerce").fillna(1).values.astype(float)
        resale = pd.to_numeric(df["RESALE"], errors="coerce").fillna(1).values.astype(float)
        posted = df["POSTED_BY"].astype(str).str.strip().str.title().values

        out["rera"] = rera
        out["ready_to_move"] = ready
        out["resale"] = resale
        out["posted_dealer"] = (posted == "Dealer").astype(float)
        out["posted_owner"] = (posted == "Owner").astype(float)
        out["posted_builder"] = (posted == "Builder").astype(float)
        out["rera_x_uc"] = rera * (1.0 - ready)
        out["owner_x_resale"] = (posted == "Owner").astype(float) * resale
        out["rera_x_log_sqft"] = rera * np.log1p(sqft)

        lat, lon = self._repair_coords(df)
        out["lat"] = lat
        out["lon"] = lon
        for deg in (30, 45, 60):
            rad = np.radians(deg)
            out[f"rot_lat_{deg}"] = lat * np.cos(rad) + lon * np.sin(rad)
            out[f"rot_lon_{deg}"] = -lat * np.sin(rad) + lon * np.cos(rad)

        metro_dists = []
        for mname, (mlat, mlon) in INDIA_METROS.items():
            d = haversine_km(lat, lon, mlat, mlon)
            out[f"dist_{mname}_km"] = d
            metro_dists.append(d)
        out["dist_nearest_metro_km"] = np.min(np.vstack(metro_dists), axis=0)
        out["log_dist_nearest_metro"] = np.log1p(out["dist_nearest_metro_km"].values)
        return out

    def _fit_target_encoder_maps(self, df: pd.DataFrame, y_log: np.ndarray, y_ppsqft_log: np.ndarray) -> dict:
        g_p = float(np.mean(y_log))
        g_r = float(np.mean(y_ppsqft_log))

        tmp = pd.DataFrame({
            "city": df["city"].astype(str).values,
            "loc_key": (df["city"].astype(str) + "||" + df["locality"].astype(str)).values,
            "city_bhk": (df["city"].astype(str) + "||" + pd.to_numeric(df["BHK_NO."], errors="coerce").fillna(2).astype(int).astype(str)).values,
            "city_posted": (df["city"].astype(str) + "||" + df["POSTED_BY"].astype(str)).values,
            "y_log": y_log,
            "y_ppsqft_log": y_ppsqft_log,
        })

        # City smoothed stats
        c_agg = tmp.groupby("city").agg(cnt=("y_log", "count"), sp=("y_log", "sum"), sr=("y_ppsqft_log", "sum"))
        c_p = (c_agg["sp"] + self.city_smooth * g_p) / (c_agg["cnt"] + self.city_smooth)
        c_r = (c_agg["sr"] + self.city_smooth * g_r) / (c_agg["cnt"] + self.city_smooth)
        city_cnt = c_agg["cnt"].to_dict()
        city_p_map = c_p.to_dict()
        city_r_map = c_r.to_dict()

        # Locality smoothed toward parent city
        l_agg = tmp.groupby("loc_key").agg(
            city=("city", "first"), cnt=("y_log", "count"), sp=("y_log", "sum"), sr=("y_ppsqft_log", "sum")
        )
        parent_p = l_agg["city"].map(city_p_map).fillna(g_p)
        parent_r = l_agg["city"].map(city_r_map).fillna(g_r)
        loc_p_map = ((l_agg["sp"] + self.loc_smooth * parent_p) / (l_agg["cnt"] + self.loc_smooth)).to_dict()
        loc_r_map = ((l_agg["sr"] + self.loc_smooth * parent_r) / (l_agg["cnt"] + self.loc_smooth)).to_dict()
        loc_cnt = l_agg["cnt"].to_dict()

        # City x BHK smoothed toward city
        cb_agg = tmp.groupby("city_bhk").agg(
            city=("city", "first"), cnt=("y_log", "count"), sp=("y_log", "sum"), sr=("y_ppsqft_log", "sum")
        )
        cp_b = cb_agg["city"].map(city_p_map).fillna(g_p)
        cr_b = cb_agg["city"].map(city_r_map).fillna(g_r)
        cb_p_map = ((cb_agg["sp"] + 12.0 * cp_b) / (cb_agg["cnt"] + 12.0)).to_dict()
        cb_r_map = ((cb_agg["sr"] + 12.0 * cr_b) / (cb_agg["cnt"] + 12.0)).to_dict()

        # City x PostedBy smoothed toward city rate
        cp_agg = tmp.groupby("city_posted").agg(
            city=("city", "first"), cnt=("y_ppsqft_log", "count"), sr=("y_ppsqft_log", "sum")
        )
        cr_p = cp_agg["city"].map(city_r_map).fillna(g_r)
        cp_r_map = ((cp_agg["sr"] + 15.0 * cr_p) / (cp_agg["cnt"] + 15.0)).to_dict()

        lat, lon = self._repair_coords(df)
        coords_km = self._coords_to_km(np.column_stack([lat, lon]))
        nn = NearestNeighbors(n_neighbors=min(self.n_neighbors, len(df)), metric="euclidean")
        nn.fit(coords_km)

        return {
            "g_p": g_p, "g_r": g_r,
            "city_p": city_p_map, "city_r": city_r_map, "city_cnt": city_cnt,
            "loc_p": loc_p_map, "loc_r": loc_r_map, "loc_cnt": loc_cnt,
            "cb_p": cb_p_map, "cb_r": cb_r_map, "cp_r": cp_r_map,
            "nn": nn, "y_log": y_log, "y_ppsqft_log": y_ppsqft_log,
        }

    def _apply_te_maps(self, df: pd.DataFrame, maps: dict) -> pd.DataFrame:
        g_p, g_r = maps["g_p"], maps["g_r"]
        cities = df["city"].astype(str)
        locs = cities + "||" + df["locality"].astype(str)
        city_bhks = cities + "||" + pd.to_numeric(df["BHK_NO."], errors="coerce").fillna(2).astype(int).astype(str)
        city_posteds = cities + "||" + df["POSTED_BY"].astype(str)
        sqft = np.maximum(pd.to_numeric(df["SQUARE_FT"], errors="coerce").fillna(1175.0).values, 100.0)

        c_p = cities.map(maps["city_p"]).fillna(g_p).values
        c_r = cities.map(maps["city_r"]).fillna(g_r).values
        c_cnt = cities.map(maps["city_cnt"]).fillna(0).values

        def _map_with_fallback(series: pd.Series, mapping: dict, fallback: np.ndarray) -> np.ndarray:
            arr = series.map(mapping).values.astype(float)
            return np.where(np.isnan(arr), fallback, arr)

        l_p = _map_with_fallback(locs, maps["loc_p"], c_p)
        l_r = _map_with_fallback(locs, maps["loc_r"], c_r)
        l_cnt = locs.map(maps["loc_cnt"]).fillna(0).values
        cb_p = _map_with_fallback(city_bhks, maps["cb_p"], c_p)
        cb_r = _map_with_fallback(city_bhks, maps["cb_r"], c_r)
        cp_r = _map_with_fallback(city_posteds, maps["cp_r"], c_r)

        lat, lon = self._repair_coords(df)
        coords_km = self._coords_to_km(np.column_stack([lat, lon]))
        dists, idxs = maps["nn"].kneighbors(coords_km, n_neighbors=min(self.n_neighbors, len(maps["y_log"])))
        weights = 1.0 / (dists + 1.0)
        w_norm = weights / np.maximum(weights.sum(axis=1, keepdims=True), 1e-9)
        nbr_r = maps["y_ppsqft_log"][idxs]
        nbr_p = maps["y_log"][idxs]
        k5 = min(5, idxs.shape[1])
        w5 = weights[:, :k5] / np.maximum(weights[:, :k5].sum(axis=1, keepdims=True), 1e-9)
        nbr_r_k5 = (w5 * nbr_r[:, :k5]).sum(axis=1)
        nbr_r_k12 = (w_norm * nbr_r).sum(axis=1)
        nbr_p_k12 = (w_norm * nbr_p).sum(axis=1)

        return pd.DataFrame({
            "city_log_price": c_p,
            "city_log_ppsqft": c_r,
            "city_count_log": np.log1p(c_cnt),
            "loc_log_price": l_p,
            "loc_log_ppsqft": l_r,
            "loc_count_log": np.log1p(l_cnt),
            "city_bhk_log_price": cb_p,
            "city_bhk_log_ppsqft": cb_r,
            "city_posted_log_ppsqft": cp_r,
            "anchor_city_log_price": np.log1p((sqft * np.expm1(c_r)) / 1e5),
            "anchor_loc_log_price": np.log1p((sqft * np.expm1(l_r)) / 1e5),
            "anchor_cb_log_price": np.log1p((sqft * np.expm1(cb_r)) / 1e5),
            "nbr_log_ppsqft_k5": nbr_r_k5,
            "nbr_log_ppsqft_k12": nbr_r_k12,
            "nbr_log_ppsqft_std": np.std(nbr_r, axis=1),
            "nbr_log_price_k12": nbr_p_k12,
            "anchor_nbr_log_price": np.log1p((sqft * np.expm1(nbr_r_k12)) / 1e5),
        }, index=df.index)

    def fit(self, X: pd.DataFrame, y_lacs):
        df = self._prepare_df(X)
        y = np.asarray(y_lacs, dtype=float)
        sqft = np.maximum(pd.to_numeric(df["SQUARE_FT"], errors="coerce").fillna(1175.0).values, 100.0)
        y_log = np.log1p(y)
        y_ppsqft_log = np.log1p((y * 1e5) / sqft)

        self.global_lat_ = float(np.median(df["lat"].clip(6.0, 37.5)))
        self.global_lon_ = float(np.median(df["lon"].clip(68.0, 98.0)))
        valid_geo = df["lat"].between(6.0, 37.5) & df["lon"].between(68.0, 98.0)
        self.city_coords_ = {
            c: (float(g["lat"].median()), float(g["lon"].median()))
            for c, g in df.loc[valid_geo].groupby("city")
        }
        self.full_maps_ = self._fit_target_encoder_maps(df, y_log, y_ppsqft_log)
        sample_out = pd.concat([self._base_features(df.iloc[:2]), self._apply_te_maps(df.iloc[:2], self.full_maps_)], axis=1)
        self.feature_names_out_ = sample_out.columns.tolist()
        return self

    def fit_transform(self, X: pd.DataFrame, y_lacs, **fit_params):
        df = self._prepare_df(X)
        y = np.asarray(y_lacs, dtype=float)
        sqft = np.maximum(pd.to_numeric(df["SQUARE_FT"], errors="coerce").fillna(1175.0).values, 100.0)
        y_log = np.log1p(y)
        y_ppsqft_log = np.log1p((y * 1e5) / sqft)

        self.fit(X, y_lacs)
        base_df = self._base_features(df)

        # STRICT inner K-fold OOF target encoding (zero LOO bias, zero target leakage!)
        kf = KFold(n_splits=self.te_folds, shuffle=True, random_state=42)
        te_parts = []
        for tr_i, va_i in kf.split(df):
            fold_maps = self._fit_target_encoder_maps(df.iloc[tr_i], y_log[tr_i], y_ppsqft_log[tr_i])
            te_parts.append(self._apply_te_maps(df.iloc[va_i], fold_maps))
        te_df = pd.concat(te_parts, axis=0).sort_index()
        return pd.concat([base_df, te_df], axis=1)

    def transform(self, X: pd.DataFrame):
        df = self._prepare_df(X)
        return pd.concat([self._base_features(df), self._apply_te_maps(df, self.full_maps_)], axis=1)

    def get_feature_names_out(self, input_features=None):
        return np.array(self.feature_names_out_)
