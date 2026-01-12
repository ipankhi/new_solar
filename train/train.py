# =========================================================
# TRAIN FUNCTION: Physics-Guided EnhancedPowerNet_v4
# =========================================================
import os
import torch
import numpy as np
import matplotlib.pyplot as plt

from config.config_mosdac import *
from data.data_utils import (
    load_power,
    clean_and_engineer,
    add_features,
    preprocess_data,
    scale_features
)
from models.power_net import PowerNet
from models.loss_functions import AsymSmoothL1_Physics


def train_powernet(
    site_name: str = SITE_NAME,
    save_dir: str = SAVE_DIR,
    train_path: str = TRAIN_PATH,
    val_path: str = VAL_PATH,
    test_path: str = TEST_PATH,
    feature_cols: list = FEATURE_COLS,
    hyperparams: dict = HYPERPARAMS,
):

    os.makedirs(save_dir, exist_ok=True)
    print(f"🚀 Training Power Net for {site_name} on DEVICE: {DEVICE}")

    # === 1. Load & Clean Data ===
    print("📥 Loading and cleaning data ...")
    df_train = load_power(train_path)
    df_val   = load_power(val_path)
    df_test  = load_power(test_path)

    df_train = clean_and_engineer(df_train, mode="train")
    df_val   = clean_and_engineer(df_val, mode="train")
    df_test  = clean_and_engineer(df_test, mode="train")

    # === 2. Feature Engineering ===
    print("⚙️ Adding engineered features ...")
    df_train = add_features(df_train, mode="train")
    df_val   = add_features(df_val, mode="train")
    df_test  = add_features(df_test, mode="train")

    # === 3. Bias Normalization + Target ===
    print("📊 Computing normalized bias & target (y_rel) ...")
    df_train, df_val, df_test = preprocess_data(df_train, df_val, df_test, save_dir)

    # === 4. Feature Scaling ===
    print("📏 Scaling features ...")
    x_train, x_val, _ = scale_features(df_train, df_val, df_test, feature_cols, save_dir)
    y_train = df_train["y_rel"].values.reshape(-1, 1)
    y_val   = df_val["y_rel"].values.reshape(-1, 1)

    # === 4.5 NaN / Inf checks (NumPy) ===
    def check(name, arr):
        if np.isnan(arr).any():
            raise ValueError(f"❌ NaN detected in {name}")
        if np.isinf(arr).any():
            raise ValueError(f"❌ Inf detected in {name}")
        print(f"   ✅ {name} clean")

    print("🔍 Checking for NaN / Inf in data ...")
    check("x_train", x_train)
    check("x_val", x_val)
    check("y_train", y_train)
    check("y_val", y_val)
    check("ghi_train", df_train["ghi"].values)
    check("ghi_val", df_val["ghi"].values)

    # === 5. Torch Tensor Conversion ===
    x_train_t = torch.tensor(x_train, dtype=torch.float32).to(DEVICE)
    x_val_t   = torch.tensor(x_val, dtype=torch.float32).to(DEVICE)
    y_train_t = torch.tensor(y_train, dtype=torch.float32).to(DEVICE)
    y_val_t   = torch.tensor(y_val, dtype=torch.float32).to(DEVICE)
    ghi_train = torch.tensor(df_train["ghi"].values, dtype=torch.float32).to(DEVICE)
    ghi_val   = torch.tensor(df_val["ghi"].values, dtype=torch.float32).to(DEVICE)

    # === 5.5 Torch Finite Checks ===
    assert torch.isfinite(x_train_t).all(), "❌ NaN/Inf in x_train_t"
    assert torch.isfinite(x_val_t).all(),   "❌ NaN/Inf in x_val_t"
    assert torch.isfinite(y_train_t).all(), "❌ NaN/Inf in y_train_t"
    assert torch.isfinite(y_val_t).all(),   "❌ NaN/Inf in y_val_t"
    assert torch.isfinite(ghi_train).all(), "❌ NaN/Inf in ghi_train"
    assert torch.isfinite(ghi_val).all(),   "❌ NaN/Inf in ghi_val"

    # === 6. Model Setup ===
    print("🧠 Initializing model ...")
    model = PowerNet(len(feature_cols),
                     hidden=hyperparams["hidden"],
                     drop=hyperparams["dropout"])

    if torch.cuda.device_count() > 1:
        print(f"🚀 Using {torch.cuda.device_count()} GPUs")
        model = torch.nn.DataParallel(model)

    model = model.to(DEVICE)

    criterion = AsymSmoothL1_Physics()
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=hyperparams["lr"],
        weight_decay=hyperparams["weight_decay"]
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
        optimizer,
        T_0=hyperparams["scheduler_T0"],
        eta_min=hyperparams["scheduler_eta_min"]
    )

    # === 7. Training Loop with Hard Safety ===
    print(f"📈 Training for {hyperparams['epochs']} epochs ...")
    best_val, wait = float("inf"), 0
    train_losses, val_losses = [], []

    for epoch in range(hyperparams["epochs"]):

        model.train()
        optimizer.zero_grad()

        pred_train = model(x_train_t)

        if not torch.isfinite(pred_train).all():
            raise RuntimeError(f"❌ NaN/Inf in model output (train) at epoch {epoch+1}")

        loss_train = criterion(pred_train, y_train_t, ghi_train)

        if not torch.isfinite(loss_train):
            raise RuntimeError(f"❌ NaN/Inf in training loss at epoch {epoch+1}")

        loss_train.backward()
        optimizer.step()

        model.eval()
        with torch.no_grad():
            pred_val = model(x_val_t)

            if not torch.isfinite(pred_val).all():
                raise RuntimeError(f"❌ NaN/Inf in model output (val) at epoch {epoch+1}")

            loss_val = criterion(pred_val, y_val_t, ghi_val)

            if not torch.isfinite(loss_val):
                raise RuntimeError(f"❌ NaN/Inf in validation loss at epoch {epoch+1}")

        train_losses.append(loss_train.item())
        val_losses.append(loss_val.item())
        scheduler.step()

        if loss_val < best_val:
            best_val = loss_val
            torch.save(model.state_dict(), os.path.join(save_dir, "best_ghi_correction.pt"))
            wait = 0
        else:
            wait += 1
            if wait > hyperparams["patience"]:
                print(f"⏹ Early stopping at epoch {epoch+1}")
                break

        if (epoch + 1) % 50 == 0 or epoch == 0:
            print(f"Epoch {epoch+1:03d} | Train={loss_train.item():.6f} | Val={loss_val.item():.6f}")

    print("✅ Training complete without NaN explosions.")

    # === 8. Plot Loss Curve ===
    plt.figure(figsize=(6, 4))
    plt.plot(train_losses, label="Train")
    plt.plot(val_losses, label="Validation")
    plt.xlabel("Epoch")
    plt.ylabel("Physics-Guided Loss")
    plt.title(f"PowerNet {site_name}")
    plt.legend()
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, "training_loss.png"), dpi=300)
    plt.close()

    print(f"📊 Saved model and curves to {save_dir}")

    return {
        "train_losses": train_losses,
        "val_losses": val_losses,
        "best_val_loss": best_val,
        "save_dir": save_dir
    }
