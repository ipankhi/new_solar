# =========================================================
# REAL-TIME INFERENCE — EnhancedPowerNet (Clean Version)
# =========================================================

import os
import torch
import numpy as np
import pandas as pd
from joblib import load
from pvlib import solarposition

from config.config_mosdac import *
from data.data_utils import (
    clean_and_engineer,
    add_features,
    ensure_tz,
    find_revision_csv,
)
from models.power_net import PowerNet


# =========================================================
# ENTRY POINT
# =========================================================


def run_nowcast_powernet(site_name: str = SITE_NAME):

    device = torch.device(DEVICE)

    # -----------------------------------------------------
    # Load model + scalers
    # -----------------------------------------------------
    model = load_model(device)
    scaler_x = load(os.path.join(SAVE_DIR, "scaler_x.pkl"))["scaler_x"]
    P_mean, P_std, G_mean, G_std, bias_mean, bias_std = load_stats()

    # -----------------------------------------------------
    # Site metadata + capacity
    # -----------------------------------------------------
    lat, lon = load_site_coords(site_name)
    max_cap = load_max_capacity(site_name)

    # -----------------------------------------------------
    # Revision data
    # -----------------------------------------------------
    rev_path = find_revision_csv(REVISION_ROOT, site_name)
    if rev_path is None:
        raise FileNotFoundError("❌ Revision CSV not found")

    rev = load_revision_csv(rev_path)

    outputs = []

    # -----------------------------------------------------
    # Revision-wise inference
    # -----------------------------------------------------
    for rev_id, batch in rev.groupby("revision"):

        print(f"▶ Revision {rev_id} | {len(batch)} rows")

        batch = prepare_features(batch, lat, lon, bias_mean, bias_std)
        X = scale_features(batch, scaler_x)

        with torch.no_grad():
            y_rel = model(torch.tensor(X, dtype=torch.float32).to(device)) \
                        .cpu().numpy().ravel()

        batch["prediction"] = reconstruct_power(
            batch["ghi"].values,
            y_rel,
            P_mean, P_std,
            G_mean, G_std,
            max_cap
        )

        outputs.append(batch)

    # -----------------------------------------------------
    # Save output
    # -----------------------------------------------------
    final_df = finalize_output(outputs)
    out_csv = os.path.join(OUT_DIR, f"{rev_path.stem}.csv")
    final_df.to_csv(out_csv, index=False)

    print(f"✅ REAL-TIME output saved → {out_csv}")
    return final_df


# =========================================================
# HELPERS
# =========================================================
def load_model(device):
    ckpt = torch.load(os.path.join(SAVE_DIR, "best_ghi_correction.pt"),
                      map_location=device)

    ckpt = {k.replace("module.", ""): v for k, v in ckpt.items()}
    model = PowerNet(len(FEATURE_COLS)).to(device)
    model.load_state_dict(ckpt)
    model.eval()
    return model


def load_stats():
    return np.load(os.path.join(SAVE_DIR, "power_ghi_bias_stats.npy"))


def load_site_coords(site_name):
    sites = pd.read_csv(SITE_CSV)
    sites.columns = sites.columns.str.lower()
    site = sites[sites["pos_name"] == site_name].iloc[0]
    return site["latitude"], site["longitude"]


def load_max_capacity(site_name):
    power = pd.read_csv(os.path.join(POWER_DIR, f"{site_name}.csv"))
    power.columns = power.columns.str.lower()
    cap_col = next(c for c in power.columns if "available" in c or "avc" in c)
    return power[cap_col].max()


def load_revision_csv(path):
    rev = pd.read_csv(path)
    rev.columns = rev.columns.str.lower()
    rev["timestamp"] = ensure_tz(rev["valid_time_ist"], TZ).dt.tz_localize(None)
    rev["ghi"] = rev.get("ghi_pred_wm2", 0.0)
    return rev.sort_values(["revision", "timestamp"])


def prepare_features(df, lat, lon, bias_mean, bias_std):

    solpos = solarposition.get_solarposition(
        ensure_tz(df["timestamp"], TZ), lat, lon
    )

    df = df.copy()
    df["zenith"] = solpos["zenith"].values
    df["cos_zenith"] = np.cos(np.radians(df["zenith"]))
    df["Timestamp"] = df["timestamp"]

    df = clean_and_engineer(df, mode="test", all_pth=ALL_PATH)
    df = add_features(df, mode="test", all_pth=ALL_PATH)

    df["forecast_bias_z"] = (
        (df["forecast_bias"] - bias_mean) / (bias_std + 1e-6)
    )

    return df.drop(columns="Timestamp", errors="ignore")


def scale_features(df, scaler):
    X = df[FEATURE_COLS].replace([np.inf, -np.inf], np.nan)
    X = X.ffill().bfill().fillna(0.0)
    return scaler.transform(X)


def reconstruct_power(ghi, y_rel, P_mean, P_std, G_mean, G_std, max_cap):

    ghi_norm = (ghi - G_mean) / (G_std + 1e-6)
    power_norm = ghi_norm * (1 + y_rel)
    power = (power_norm * P_std) + P_mean

    return np.clip(power, 0.0, max_cap)


def finalize_output(batches):

    df = pd.concat(batches, ignore_index=True)
    df["revision_num"] = df["revision"].astype(str).str.extract(r"(\d+)").astype(int)

    return df.sort_values(["revision_num", "timestamp"]) \
             .drop(columns="revision_num") \
             [["revision", "timestamp", "ghi", "prediction"]]

if __name__ == "__main__":
    results = run_nowcast_powernet()