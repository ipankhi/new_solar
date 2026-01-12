# =========================================================
# CLI TRAIN SCRIPT
# =========================================================

import argparse
from pathlib import Path

from train.train import train_powernet
from config import config_mosdac as cfg


def parse_args():
    parser = argparse.ArgumentParser(
        description="Train PowerNet for a given site and state"
    )

    parser.add_argument("--site", required=True, type=str,
                        help="Site name (e.g. Mograle_132kV)")
    parser.add_argument("--state", required=True, type=str,
                        help="State name (e.g. Maharashtra)")

    parser.add_argument("--base_data_dir", type=str,
                        default=str(cfg.BASE_DIR),
                        help="Base DATA directory")

    parser.add_argument("--save_dir", type=str,
                        default=str(cfg.SAVE_PATH),
                        help="Base results directory")

    return parser.parse_args()


def main():
    args = parse_args()

    site = args.site
    state = args.state

    base_data_dir = Path(args.base_data_dir)
    save_root = Path(args.save_dir)

    # =====================================================
    # Dynamically construct paths
    # =====================================================
    split_dir = base_data_dir / "split" / state

    train_path = split_dir / "train" / f"{site}.csv"
    val_path   = split_dir / "val"   / f"{site}.csv"
    test_path  = split_dir / "test"  / f"{site}.csv"

    save_dir = save_root / state / f"{site}_powernet_with_temp"

    print("====================================")
    print(f"📍 SITE  : {site}")
    print(f"🗺 STATE : {state}")
    print(f"📂 TRAIN : {train_path}")
    print(f"📂 VAL   : {val_path}")
    print(f"📂 TEST  : {test_path}")
    print(f"💾 SAVE  : {save_dir}")
    print("====================================")

    # =====================================================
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
