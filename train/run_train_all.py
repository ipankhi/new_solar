# =========================================================
# CLI TRAIN SCRIPT (AUTO LOOP FROM WR_site.csv)
# =========================================================

import argparse
from pathlib import Path
import pandas as pd

from train.train import train_powernet
from config import config_mosdac as cfg


def parse_args():
    parser = argparse.ArgumentParser(
        description="Train PowerNet for all sites from WR_site.csv"
    )

    parser.add_argument("--base_data_dir", type=str,
                        default=str(cfg.BASE_DIR),
                        help="Base DATA directory")

    parser.add_argument("--save_dir", type=str,
                        default=str(cfg.SAVE_PATH),
                        help="Base results directory")

    parser.add_argument("--site_csv", type=str,
                        default=str(cfg.SITE_CSV),
                        help="WR_site.csv path")

    return parser.parse_args()


def main():
    args = parse_args()

    base_data_dir = Path(args.base_data_dir)
    save_root = Path(args.save_dir)
    site_csv = Path(args.site_csv)

    # =====================================================
    # Read WR_site
    # =====================================================
    sites_df = pd.read_csv(site_csv, engine="python")
    sites_df.columns = [c.strip().lower() for c in sites_df.columns]

    assert {"pos_name", "state", "train"}.issubset(sites_df.columns)

    # =====================================================
    # Loop over all sites
    # =====================================================
    for _, row in sites_df.iterrows():

        site = row["pos_name"]
        state = row["state"]
        is_train = str(row["train"]).lower() == "yes"

        if not is_train:
            print(f"⏭ Skipping {site} ({state}) : train = no")
            continue

        save_dir = save_root / state / f"{site}_powernet_with_temp"
        weights_file = save_dir / "best_model.pth"

        if weights_file.exists():
            print(f"✅ Weights already exist for {site} ({state}) → skipping")
            continue

        # =====================================================
        # Construct paths
        # =====================================================
        split_dir = base_data_dir / "split" / state

        train_path = split_dir / "train" / f"{site}.csv"
        val_path   = split_dir / "val"   / f"{site}.csv"
        test_path  = split_dir / "test"  / f"{site}.csv"

        print("====================================")
        print(f"📍 SITE  : {site}")
        print(f"🗺 STATE : {state}")
        print(f"📂 TRAIN : {train_path}")
        print(f"📂 VAL   : {val_path}")
        print(f"📂 TEST  : {test_path}")
        print(f"💾 SAVE  : {save_dir}")
        print("====================================")

        # =====================================================
        # Train
        # =====================================================
        train_powernet(
            site_name=site,
            save_dir=str(save_dir),
            train_path=str(train_path),
            val_path=str(val_path),
            test_path=str(test_path),
            feature_cols=cfg.FEATURE_COLS,
            hyperparams=cfg.HYPERPARAMS,
        )


if __name__ == "__main__":
    main()
