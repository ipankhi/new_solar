# =========================================================
# PLOTTING UTILITIES for EnhancedPowerNet
# (Multi-Axis Forecast Plot + Scatter Fit Plot)
# =========================================================
import os
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# ---------- 1️⃣ Multi-Axis Forecast Plot (Fixed Date Range) ----------
def plot_fixed_day_forecast(df_test, site_name, base_dir,
                            start_date="2023-12-21", end_date="2023-12-22"):
    """
    Multi-axis power forecast plot for a fixed date range.
    Overlays Actual, Predicted, Intraday Forecast, and GHI curves.

    Args:
        df_test (pd.DataFrame): dataframe containing Timestamp, Actual_Power_MW, Predicted_Power_MW, ghi, and forecasts.
        site_name (str): site identifier (for title and saving path)
        base_dir (str): directory to save the plot
        start_date, end_date (str): date range in YYYY-MM-DD format
    """
    plt.rcParams.update({
        "font.size": 20,
        "axes.titlesize": 20,
        "axes.labelsize": 16,
        "xtick.labelsize": 16,
        "ytick.labelsize": 16,
        "legend.fontsize": 20,
        "figure.titlesize": 20,
        "axes.linewidth": 1.2,
    })

    df_test["Timestamp"] = pd.to_datetime(df_test["Timestamp"], errors="coerce")
    mask = (df_test["Timestamp"].dt.date >= pd.to_datetime(start_date).date()) & \
           (df_test["Timestamp"].dt.date <= pd.to_datetime(end_date).date())
    df_plot = df_test[mask]

    if df_plot.empty:
        print(f"⚠️ No data found for {start_date} → {end_date}.")
        return None

    # --- Color-blind-safe palette (Paul Tol) ---
    colors = {
        "actual":    "#1F77B4",  # deep blue
        "predicted": "red", #"#D62728",  # strong red (dashed)
        "intraday":  "#FF9F1C",  # warm amber
        "dayahead":  "#9467BD",  # muted purple
        "ghi":       "#2A9D8F"   # teal green
    }


    fig, ax1 = plt.subplots(figsize=(12, 6))

    # === Power Curves ===
    ax1.plot(df_plot["Timestamp"], df_plot["Actual_Power_MW"],
             color=colors["actual"], lw=2.2, label="Generated Power")
    ax1.plot(df_plot["Timestamp"], df_plot["Predicted_Power_MW"],
             color=colors["predicted"],  lw=2.2, label="Our Forecast")

    # === Forecast Lines ===
    if "IntradayForecast_MW" in df_plot.columns and df_plot["IntradayForecast_MW"].notna().any():
        ax1.plot(df_plot["Timestamp"], df_plot["IntradayForecast_MW"],
                 color=colors["intraday"], lw=1.6, label="Intra-Day External Forecast")
    if "dayaheadforecast" in df_plot.columns and df_plot["dayaheadforecast"].notna().any():
        ax1.plot(df_plot["Timestamp"], df_plot["dayaheadforecast"],
                 color=colors["dayahead"], lw=1.6,  label="Day-Ahead External Forecast")

    ax1.set_ylabel("Power (MW)")
    ax1.set_title(f"Summer: 14-15 May 2023")
    ax1.grid(alpha=0.3)

    # === GHI Overlay ===
    ax2 = ax1.twinx()
    ax2.plot(df_plot["Timestamp"], df_plot["ghi"],
             color=colors["ghi"], lw=1.6, label="GHI (W/m²)")
    ax2.set_ylabel("GHI (W/m²)", color=colors["ghi"])
    ax2.tick_params(axis="y", colors=colors["ghi"])

    # === Unified Legend ===
    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()

    fig.legend(
        lines1 + lines2,
        labels1 + labels2,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.18),
        ncol=5,
        frameon=False,
        handlelength=3.0,
    )


    plt.tight_layout()
    plot_path = os.path.join(base_dir,
                             f"summer.png")
    plt.savefig(plot_path, dpi=400, bbox_inches="tight")
    plt.show()
    print(f"📈 Multi-axis forecast plot saved: {plot_path}")
    return plot_path


# ---------- 2️⃣ Scatter Fit Plot ----------
def plot_scatter_fit(df_test, site_name, base_dir, r2, mae, rmse):
    """
    Scatter plot comparing Actual vs Predicted Power values.

    Args:
        df_test (pd.DataFrame): dataframe with columns 'Actual_Power_MW' and 'Predicted_Power_MW'
        site_name (str): site identifier (for title and saving path)
        base_dir (str): directory to save the plot
        r2, mae, rmse (float): evaluation metrics for annotation
    """
    plt.figure(figsize=(6, 6))
    plt.scatter(df_test["Actual_Power_MW"], df_test["Predicted_Power_MW"],
                alpha=0.5, edgecolor="k", linewidth=0.4, color="#E69F00")
    lims = [0, max(df_test["Actual_Power_MW"].max(),
                   df_test["Predicted_Power_MW"].max())]
    plt.plot(lims, lims, 'k--', lw=1)
    plt.xlim(lims)
    plt.ylim(lims)
    plt.xlabel("Actual Power (MW)")
    plt.ylabel("Predicted Power (MW)")
    plt.title(f"{site_name} — Model Fit\nR² = {r2:.3f}, MAE = {mae:.2f}, RMSE = {rmse:.2f}")
    plt.grid(alpha=0.4)

    scatter_path = os.path.join(base_dir, f"scatter_fit_{site_name}.png")
    plt.savefig(scatter_path, dpi=350, bbox_inches="tight")
    plt.show()
    print(f"📊 Scatter plot saved: {scatter_path}")
    return scatter_path
