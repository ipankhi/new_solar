import pandas as pd
import numpy as np

csv_path = "/mnt/DATA1/pankhi/forecast/new_solar/DATA/WR_site.csv"

# -------------------------------
# Load
# -------------------------------
df = pd.read_csv(csv_path)
df.columns = [c.strip().lower() for c in df.columns]

required = ["pos_name", "latitude", "longitude", "train"]
assert all(c in df.columns for c in required)

# -------------------------------
# Haversine (km)
# -------------------------------
def haversine(lat1, lon1, lat2, lon2):
    R = 6371
    lat1, lon1, lat2, lon2 = map(np.radians, [lat1, lon1, lat2, lon2])
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a = np.sin(dlat/2)**2 + np.cos(lat1)*np.cos(lat2)*np.sin(dlon/2)**2
    c = 2 * np.arcsin(np.sqrt(a))
    return R * c

# -------------------------------
# Split
# -------------------------------
train_yes = df[df["train"].str.lower() == "yes"].copy()
train_no  = df[df["train"].str.lower() == "no"].copy()

# Create columns if not present
df["nearest_pos"] = ""
df["weight"] = ""

# -------------------------------
# Fill for non-train sites
# -------------------------------
for idx, row in train_no.iterrows():
    distances = haversine(
        row["latitude"], row["longitude"],
        train_yes["latitude"].values,
        train_yes["longitude"].values
    )

    nearest_idx = np.argmin(distances)
    nearest_site = train_yes.iloc[nearest_idx]["pos_name"]

    df.at[idx, "nearest_pos"] = nearest_site
    df.at[idx, "model_checkpoint"] = nearest_site   # model weight name

# -------------------------------
# Fill for train sites (self)
# -------------------------------
for idx, row in train_yes.iterrows():
    df.at[idx, "nearest_pos"] = row["pos_name"]
    df.at[idx, "weight"] = row["pos_name"]

# -------------------------------
# Overwrite same CSV
# -------------------------------
df.to_csv(csv_path, index=False)

print("nearest_pos and weight columns added to existing WR_site.csv")
