# =========================================================
# DATA UTILS: Load, Clean, Climatology, Features & Scaling
# =========================================================

import os
import numpy as np
import pandas as pd
from sklearn.preprocessing import RobustScaler
from joblib import dump

# =========================================================
# 1️⃣ LOAD CSV
# =========================================================
def load_power(csv_path):
    df = pd.read_csv(csv_path)
    df.columns = [c.strip().lower().replace(" ", "_") for c in df.columns]

    time_col  = next((c for c in df.columns if "timestamp" in c or "time" in c), df.columns[0])
    ghi_col   = next((c for c in df.columns if "ghi" in c), None)
    power_col = next((c for c in df.columns if "actual" in c or "power" in c), None)
    zen_col   = next((c for c in df.columns if c == "zenith"), None)
    cosz_col  = next((c for c in df.columns if c == "cos_zenith"), None)

    if not all([time_col, ghi_col, zen_col, cosz_col]):
        raise ValueError(f"❌ Missing required columns in {csv_path}")

    rename = {
        time_col: "Timestamp",
        ghi_col: "ghi",
        zen_col: "zenith",
        cosz_col: "cos_zenith",
    }
    if power_col:
        rename[power_col] = "Actual"

    df.rename(columns=rename, inplace=True)
    return df


# =========================================================
# 2️⃣ PERSISTENCE MODEL
# =========================================================
def make_persistence_forecast(df, window=96):
    df = df.copy()
    df["persistence_forecast"] = (
        df["Actual"]
        .shift(1)
        .rolling(window, min_periods=1)
        .mean()
    )
    df["persistence_forecast"].fillna(df["Actual"].fillna(0), inplace=True)
    return df


# =========================================================
# 3️⃣ CLEAN + POWER & BIAS CLIMATOLOGY
# =========================================================
def clean_and_engineer(
    df,
    mode="train",
    window=96,
    all_pth=None
):
    df = df.copy()

    # ---------- GHI ----------
    df.loc[df["ghi"] < 50, "ghi"] = 50

    ts = pd.to_datetime(df["Timestamp"])
    df["month"] = ts.dt.month
    df["hour"] = ts.dt.hour

    # =====================================================
    # TRAIN MODE
    # =====================================================
    if mode == "train":
        if "Actual" not in df.columns:
            raise ValueError("❌ Actual power required in train mode")

        df.loc[df["Actual"] < 0, "Actual"] = 0
        df.interpolate(inplace=True)

        df = make_persistence_forecast(df, window)
        df["forecast_bias"] = df["Actual"] - df["persistence_forecast"]
        return df

    # =====================================================
    # TEST / INFER MODE
    # =====================================================
    if all_pth is None:
        raise ValueError("❌ all_pth must be provided in test/infer mode")

    all_df = pd.read_csv(all_pth)
    all_df.columns = [c.strip().lower().replace(" ", "_") for c in all_df.columns]

    ts_all = pd.to_datetime(all_df["timestamp"])
    all_df["month"] = ts_all.dt.month
    all_df["hour"] = ts_all.dt.hour

    # ---------- Power climatology ----------
    power_clim = (
        all_df.groupby(["month", "hour"])["actual"]
        .mean()
        .reset_index()
        .rename(columns={"actual": "Actual_clim"})
    )

    # ---------- Bias climatology ----------
    all_df = all_df.rename(columns={"actual": "Actual"})
    all_df = make_persistence_forecast(all_df, window)
    all_df["forecast_bias"] = all_df["Actual"] - all_df["persistence_forecast"]

    bias_clim = (
        all_df.groupby(["month", "hour"])["forecast_bias"]
        .mean()
        .reset_index()
        .rename(columns={"forecast_bias": "forecast_bias_clim"})
    )

    # ---------- Merge ----------
    df = df.merge(power_clim, on=["month", "hour"], how="left")
    df = df.merge(bias_clim, on=["month", "hour"], how="left")

    # ---------- Fill ----------
    if "Actual" not in df.columns:
        df["Actual"] = df["Actual_clim"]

    df["forecast_bias"] = df["forecast_bias_clim"]

    df.drop(
        columns=["Actual_clim", "forecast_bias_clim"],
        inplace=True,
        errors="ignore",
    )

    return df


# =========================================================
# 4️⃣ FEATURE ENGINEERING + T2M CLIMATOLOGY
# =========================================================
def add_features(
    df,
    mode="train",
    all_pth=None
):
    df = df.copy()

    # ---------- GHI Features ----------
    df["log_GHI"] = np.log1p(df["ghi"])
    df["GHI_sq"] = df["ghi"] ** 2
    df["GHI_cubed"] = df["ghi"] ** 3
    df["GHI_cosZ"] = df["ghi"] * df["cos_zenith"]

    # ---------- Time ----------
    ts = pd.to_datetime(df["Timestamp"])
    df["hour_float"] = ts.dt.hour + ts.dt.minute / 60
    df["hour_sin"] = np.sin(2 * np.pi * df["hour_float"] / 24)
    df["hour_cos"] = np.cos(2 * np.pi * df["hour_float"] / 24)

    df["month"] = ts.dt.month
    df["hour"] = ts.dt.hour

    # =====================================================
    # TRAIN MODE
    # =====================================================
    if mode == "train":
        if "t2m" in df.columns:
            df["t2m"] = df["t2m"].astype(float)
        return df

    # =====================================================
    # TEST / INFER MODE
    # =====================================================
    if all_pth is None:
        raise ValueError("❌ all_pth must be provided in test/infer mode")

    all_df = pd.read_csv(all_pth)
    all_df.columns = [c.strip().lower().replace(" ", "_") for c in all_df.columns]

    ts_all = pd.to_datetime(all_df["timestamp"])
    all_df["month"] = ts_all.dt.month
    all_df["hour"] = ts_all.dt.hour

    # ---------- t2m climatology ----------
    t2m_clim = (
        all_df.groupby(["month", "hour"])["t2m"]
        .mean()
        .reset_index()
        .rename(columns={"t2m": "t2m_clim"})
    )

    df = df.merge(t2m_clim, on=["month", "hour"], how="left")

    if "t2m" not in df.columns:
        df["t2m"] = df["t2m_clim"]

    df["t2m"].fillna(df["t2m"].mean(), inplace=True)
    df.drop(columns=["t2m_clim"], inplace=True, errors="ignore")

    return df


# =========================================================
# 5️⃣ FEATURE SCALING
# =========================================================
def scale_features(df_train, df_val, df_test, feature_cols, save_dir):
    scaler = RobustScaler()

    X_train = scaler.fit_transform(df_train[feature_cols])
    X_val   = scaler.transform(df_val[feature_cols])
    X_test  = scaler.transform(df_test[feature_cols])

    dump({"scaler_x": scaler}, os.path.join(save_dir, "scaler_x.pkl"))
    return X_train, X_val, X_test


# =========================================================
# 6️⃣ TARGET NORMALIZATION
# =========================================================
def preprocess_data(df_train, df_val, df_test, save_dir):

    bias_mean = df_train["forecast_bias"].mean()
    bias_std  = df_train["forecast_bias"].std()

    for df in (df_train, df_val, df_test):
        df["forecast_bias_z"] = (df["forecast_bias"] - bias_mean) / (bias_std + 1e-6)

    P_mean, P_std = df_train["Actual"].mean(), df_train["Actual"].std()
    G_mean, G_std = df_train["ghi"].mean(), df_train["ghi"].std()

    for df in (df_train, df_val, df_test):
        df["ghi_norm"] = (df["ghi"] - G_mean) / (G_std + 1e-6)
        df["power_norm"] = (df["Actual"] - P_mean) / (P_std + 1e-6)
        df["y_rel"] = (df["power_norm"] / (df["ghi_norm"] + 1e-6)) - 1
        df["y_rel"] = df["y_rel"].clip(-0.5, 1.0)

    np.save(
        os.path.join(save_dir, "power_ghi_bias_stats.npy"),
        np.array([P_mean, P_std, G_mean, G_std, bias_mean, bias_std])
    )

    return df_train, df_val, df_test


def ensure_tz(series, TZ):
    s = pd.to_datetime(series)
    return s.dt.tz_localize(TZ) if s.dt.tz is None else s.dt.tz_convert(TZ)

def find_revision_csv(root, site_name: str):
    key = site_name.lower().replace(" ", "_")
    for p in root.glob("*.csv"):
        if key in p.name.lower():
            return p
    return None
