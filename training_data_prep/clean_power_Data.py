import pandas as pd
from pathlib import Path

DATA_ROOT = Path("/mnt/DATA1/pankhi/forecast/new_solar/DATA/all_site_with_data")

print("🧹 Cleaning empty rows from all site CSV files...")

for csv_file in DATA_ROOT.rglob("*.csv"):
    try:
        df = pd.read_csv(csv_file)
        before = len(df)

        df_clean = df.dropna(how="any")
        after = len(df_clean)

        if after < before:
            df_clean.to_csv(csv_file, index=False)
            print(f"✅ {csv_file.name}: removed {before - after} empty rows")
        else:
            print(f"✔ {csv_file.name}: no empty rows")

    except Exception as e:
        print(f"❌ Failed for {csv_file}: {e}")

print("\n🎯 All files cleaned successfully.")
