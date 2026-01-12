import pandas as pd
import numpy as np
from pathlib import Path
from pvlib import solarposition, location

# =========================================================
# PATHS
# =========================================================
SITE_CSV = Path("/mnt/DATA1/pankhi/forecast/new_solar/DATA/WR_site.csv")

GHI_ROOT  = Path("/mnt/DATA1/pankhi/forecast/DATA/GHI_allsite_csvs")
ERA5_ROOT = Path("/mnt/DATA1/pankhi/forecast/new_solar/DATA/era5_by_pos")
POWER_DIR = Path("/mnt/DATA1/pankhi/forecast/new_solar/DATA/all_site_with_data")

BASE_OUT_DIR = Path("/mnt/DATA1/pankhi/forecast/new_solar/DATA/local_data")

TZ = "Asia/Kolkata"

# =========================================================
# READ SITE METADATA
# =========================================================
sites_df = pd.read_csv(SITE_CSV)
sites_df.columns = [c.strip().lower() for c in sites_df.columns]

assert {"pos_name", "state", "latitude", "longitude", "train"}.issubset(sites_df.columns)

# =========================================================
# HELPERS
# =========================================================
def normalize_underscore(name: str) -> str:
    return "_".join(str(name).strip().split())

def normalize_space(name: str) -> str:
    return " ".join(str(name).strip().split())

def ghi_filename(pos):
    return f"GHI_{normalize_underscore(pos)}.csv"

def era5_filename(pos):
    return f"{normalize_space(pos)}.csv"

def power_filename(pos):
    return f"{normalize_underscore(pos)}.csv"

def read_csv_safe(path):
    df = pd.read_csv(path)
    df.columns = [c.strip().lower() for c in df.columns]
    return df

def find_ghi_file(root: Path, pos: str):
    matches = list(root.rglob(ghi_filename(pos)))
    return matches[0] if matches else None

# =========================================================
# MAIN LOOP
# =========================================================
for _, row in sites_df.iterrows():

    pos   = row["pos_name"]
    state = row["state"]
    lat   = row["latitude"]
    lon   = row["longitude"]
    is_train = str(row["train"]).lower() == "yes"

    print(f"\n🔹 Processing {pos} ({state}) | Train={is_train}")

    OUT_DIR = BASE_OUT_DIR / state
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    ghi_file   = find_ghi_file(GHI_ROOT, pos)
    era5_file  = ERA5_ROOT / era5_filename(pos)
    power_file = POWER_DIR / power_filename(pos)

    if ghi_file is None or not era5_file.exists():
        print("  ❌ Missing GHI / ERA5, skipping")
        continue

    # ---------------- READ ----------------
    ghi   = read_csv_safe(ghi_file)
    era5  = read_csv_safe(era5_file)

    power = None
    if is_train and power_file.exists():
        power = read_csv_safe(power_file)

    # ---------------- GHI: UTC → IST ----------------
    ghi_ts_col = "time" if "time" in ghi.columns else "timestamp"
    ghi["timestamp"] = pd.to_datetime(ghi[ghi_ts_col], utc=True, errors="coerce")
    ghi["timestamp"] = ghi["timestamp"].dt.tz_convert(TZ).dt.tz_localize(None)

    era5["timestamp"] = pd.to_datetime(era5["time"])

    # ---------------- COMMON PERIOD ----------------
    start = max(ghi["timestamp"].min(), era5["timestamp"].min())
    end   = min(ghi["timestamp"].max(), era5["timestamp"].max())

    if is_train:
        power["timestamp"] = pd.to_datetime(power["timestamp"])
        start = max(start, power["timestamp"].min())
        end   = min(end, power["timestamp"].max())

    if start >= end:
        print("  ❌ No overlapping time range")
        continue

    full_time = pd.date_range(start, end, freq="15min")

    ghi  = ghi.set_index("timestamp").reindex(full_time)
    era5 = era5.set_index("timestamp").reindex(full_time).interpolate("time")

    if is_train:
        power = power.set_index("timestamp").reindex(full_time)

    # ---------------- BASE MERGE ----------------
    final = pd.DataFrame({
        "timestamp": full_time,
        "ghi": ghi["ghi"],
        "t2m": era5["t2m"]
    })

    if is_train:
        final["actual"] = power["actual"]
    else:
        final["actual"] = np.nan   # blank for non-train sites

    final = final.dropna(subset=["ghi", "t2m"])

    # =====================================================
    # SOLAR GEOMETRY
    # =====================================================
    ts_local = pd.DatetimeIndex(final["timestamp"]).tz_localize(TZ, nonexistent="shift_forward")

    solpos = solarposition.get_solarposition(ts_local, lat, lon)
    final["zenith"] = solpos["zenith"].values
    final["cos_zenith"] = np.cos(np.radians(final["zenith"]))

    # =====================================================
    # FINAL COLUMN ORDER
    # =====================================================
    final = final[["timestamp", "ghi", "zenith", "cos_zenith", "t2m", "actual"]]

    # =====================================================
    # SAVE
    # =====================================================
    out_file = OUT_DIR / f"{normalize_underscore(pos)}.csv"
    final.to_csv(out_file, index=False)

    print(f"  ✅ Saved → {out_file}")

print("\n🎯 ALL SITES PROCESSED SUCCESSFULLY")
