# =========================================================
# CONFIG FILE: MOSDAC Physics-Guided EnhancedPowerNet Setup
# =========================================================

import os
import torch
from pathlib import Path

# =========================================================
# SITE INFORMATION
# =========================================================
SITE_NAME = "Mograle_132kV"
STATE = "Maharashtra"
# =========================================================
# BASE DIRECTORIES (PATHLIB)
# =========================================================
BASE_DIR = Path("/mnt/DATA1/pankhi/forecast/new_solar/DATA/local_data")
SAVE_PATH = Path("/mnt/DATA1/pankhi/forecast/new_solar/weights")

# =========================================================
# DATA SPLITS
# =========================================================
SPLIT_DIR = BASE_DIR / "split" / STATE

TRAIN_PATH = SPLIT_DIR / "train" / f"{SITE_NAME}.csv"
VAL_PATH   = SPLIT_DIR / "val" / f"{SITE_NAME}.csv"
TEST_PATH  = SPLIT_DIR / "test" / f"{SITE_NAME}.csv"
ALL_PATH   = SPLIT_DIR / "all"  / f"{SITE_NAME}.csv"

# =========================================================
# MODEL SAVE & OUTPUT
# =========================================================
SAVE_DIR = SAVE_PATH / SITE_NAME
MODEL_DIR = SAVE_DIR

OUT_DIR_NOWCAST = Path("/mnt/DATA1/pankhi/forecast/new_solar/results_nowcast")
OUT_DIR_INTRADAY = Path("/mnt/DATA1/pankhi/forecast/new_solar/results_intraday")
# =========================================================
# REAL-TIME / REVISION INPUTS
# =========================================================
REVISION_NOWCAST = Path("/mnt/DATA1/pankhi/forecast/new_solar/DATA/MH_020126")
REVISION_INTRADAY = Path("/mnt/DATA1/pankhi/forecast/new_solar/DATA/Predicted_sites_specific_csv/MH_08012026")
SITE_CSV = Path("/mnt/DATA1/pankhi/forecast/new_solar/DATA/WR_site.csv")
POWER_DIR = Path("/mnt/DATA1/pankhi/forecast/new_solar/DATA/all_site_with_data")

# =========================================================
# TIMEZONE
# =========================================================
TZ = "Asia/Kolkata"

# =========================================================
# CREATE DIRECTORIES (SAFE)
# =========================================================
SAVE_DIR.mkdir(parents=True, exist_ok=True)
OUT_DIR_NOWCAST.mkdir(parents=True, exist_ok=True)
OUT_DIR_INTRADAY.mkdir(parents=True, exist_ok=True)
# =========================================================
# FEATURE LIST
# =========================================================
FEATURE_COLS = [
    "ghi", "zenith", "cos_zenith",
    "log_GHI", "GHI_sq", "GHI_cubed", "GHI_cosZ",
    "hour_sin", "hour_cos",
    "forecast_bias_z",
    "t2m"
]

# =========================================================
# HYPERPARAMETERS
# =========================================================
HYPERPARAMS = {
    "hidden": 512,
    "dropout": 0.18,
    "lr": 1e-6,
    "weight_decay": 5e-5,
    "epochs": 6000,
    "patience": 1000,
    "scheduler_T0": 100,
    "scheduler_eta_min": 1e-5
}

# =========================================================
# DEVICE
# =========================================================
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
