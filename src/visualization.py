"""Focused EDA and model evaluation visualizations for DemandLens."""

from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.preprocessing import TRAIN_END_DAY

plt.rcParams.update(
    {
        "figure.dpi": 120,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "font.size": 10,
    }
)


def generate_eda_plots(df: pd.DataFrame, meta_df: pd.DataFrame, figures_dir: Path) -> None:
    """Generate focused EDA plots using pre-validation data (d_1..d_1885) only."""
    figures_dir.mkdir(parents=True, exist_ok=True)
    train_df = df[df["d_num"] <= TRAIN_END_DAY].copy()

    # 1. Overall sales trend
    daily_total = train_df.groupby("date", as_index=False)["sales"].sum().sort_values("date")
    daily_total["ma_28"] = daily_total["sales"].rolling(28, min_periods=1).mean()

    fig, ax = plt.subplots(figsize=(11, 4))
    ax.plot(daily_total["date"], daily_total["sales"], alpha=0.35, color="#4C78A8", label="Daily Total Sales")
    ax.plot(daily_total["date"], daily_total["ma_28"], color="#E45756", linewidth=2, label="28-Day Moving Average")
    ax.set_title("Aggregate Daily Unit Sales Across 150 Representative Series (Pre-Validation)")
    ax.set_xlabel("Date")
    ax.set_ylabel("Total Units Sold")
    ax.legend()
    fig.tight_layout()
    fig.savefig(figures_dir / "01_overall_sales_trend.png")
    plt.close(fig)

    # 2. Example product-level trends (Smooth High, Medium, Intermittent Low)
    examples = []
    for lvl, pat in [("High", "Smooth"), ("Medium", "Smooth"), ("Low", "Intermittent")]:
        sub = meta_df[(meta_df["demand_level"] == lvl) & (meta_df["demand_pattern"] == pat)]
        if sub.empty:
            sub = meta_df[meta_df["demand_level"] == lvl]
        examples.append((f"{lvl} / {pat}", sub.iloc[0]["id"]))

    recent_train = train_df[train_df["d_num"] > TRAIN_END_DAY - 180]
    fig, axes = plt.subplots(3, 1, figsize=(11, 7), sharex=True)
    for ax, (label, sid) in zip(axes, examples):
        s = recent_train[recent_train["id"] == sid].sort_values("date")
        ax.plot(s["date"], s["sales"], color="#2F4B7C", linewidth=1.2)
        ax.set_title(f"{sid} ({label})")
        ax.set_ylabel("Units")
    axes[-1].set_xlabel("Date (Last 180 Training Days)")
    fig.suptitle("Example Product-Store Demand Patterns", y=1.01, fontsize=12)
    fig.tight_layout()
    fig.savefig(figures_dir / "02_example_series_trends.png", bbox_inches="tight")
    plt.close(fig)

    # 3. Weekly seasonality and category comparison
    day_order = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
    wday_avg = train_df.groupby("weekday", observed=True)["sales"].mean().reindex(day_order)
    cat_stats = train_df.groupby("cat_id", observed=True).agg(
        mean_sales=("sales", "mean"),
        zero_rate=("sales", lambda s: (s == 0).mean() * 100),
    )

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4))
    ax1.bar(wday_avg.index, wday_avg.values, color="#4C78A8")
    ax1.set_title("Weekly Seasonality: Mean Daily Sales by Day of Week")
    ax1.set_ylabel("Mean Units / Series-Day")
    ax1.tick_params(axis="x", rotation=30)

    x = np.arange(len(cat_stats))
    width = 0.35
    ax2_twin = ax2.twinx()
    ax2.bar(x - width / 2, cat_stats["mean_sales"], width, color="#4C78A8", label="Mean Sales")
    ax2_twin.bar(x + width / 2, cat_stats["zero_rate"], width, color="#F58518", label="Zero-Sales %")
    ax2.set_xticks(x)
    ax2.set_xticklabels(cat_stats.index)
    ax2.set_ylabel("Mean Units / Series-Day", color="#4C78A8")
    ax2_twin.set_ylabel("Zero-Sales Observations (%)", color="#F58518")
    ax2_twin.spines["top"].set_visible(False)
    ax2.set_title("Category Comparison: Mean Demand vs Sparsity")
    fig.tight_layout()
    fig.savefig(figures_dir / "03_weekly_seasonality_and_categories.png")
    plt.close(fig)

    # 4. Sales distribution and zero-sales percentage
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4))
    capped = np.clip(train_df["sales"].to_numpy(), 0, 15)
    bins = np.arange(-0.5, 16.5, 1.0)
    ax1.hist(capped, bins=bins, color="#4C78A8", edgecolor="white")
    ax1.set_title("Daily Unit Sales Distribution (Capped at 15+)")
    ax1.set_xlabel("Daily Units Sold")
    ax1.set_ylabel("Observations")

    zero_by_series = train_df.groupby("id", observed=True)["sales"].apply(lambda s: (s == 0).mean() * 100)
    ax2.hist(zero_by_series, bins=20, color="#E45756", edgecolor="white")
    ax2.axvline(zero_by_series.mean(), color="black", linestyle="--", label=f"Mean: {zero_by_series.mean():.1f}%")
    ax2.set_title("Distribution of Zero-Sales Rate Across 150 Series")
    ax2.set_xlabel("Zero-Sales Percentage (%)")
    ax2.set_ylabel("Number of Series")
    ax2.legend()
    fig.tight_layout()
    fig.savefig(figures_dir / "04_sales_distribution_and_zeros.png")
    plt.close(fig)

    # 5. SNAP & Event effects + Price vs Demand
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4))
    snap_comp = (
        train_df.groupby(["cat_id", "snap_active"], observed=True)["sales"]
        .mean()
        .unstack("snap_active")
    )
    snap_comp.columns = ["Non-SNAP Day", "SNAP Day"]
    snap_comp.plot(kind="bar", ax=ax1, color=["#72B7B2", "#54A24B"])
    ax1.set_title("SNAP Indicator Effect by Category")
    ax1.set_ylabel("Mean Units / Series-Day")
    ax1.tick_params(axis="x", rotation=0)

    train_df["price_quartile"] = pd.qcut(train_df["sell_price"], q=4, labels=["Q1 (Lowest)", "Q2", "Q3", "Q4 (Highest)"])
    price_demand = train_df.groupby("price_quartile", observed=True)["sales"].mean()
    ax2.bar(price_demand.index.astype(str), price_demand.values, color="#B279A2")
    ax2.set_title("Mean Daily Sales Across Price Quartiles")
    ax2.set_ylabel("Mean Units / Series-Day")
    ax2.set_xlabel("Selling Price Quartile")
    fig.tight_layout()
    fig.savefig(figures_dir / "05_snap_and_price_effects.png")
    plt.close(fig)


def generate_evaluation_plots(
    metrics_df: pd.DataFrame,
    importance_df: pd.DataFrame,
    val_df: pd.DataFrame,
    figures_dir: Path,
) -> None:
    """Generate model comparison, feature importance, and actual-vs-predicted plots."""
    figures_dir.mkdir(parents=True, exist_ok=True)

    # 6. Model comparison and feature importance
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5))
    models = metrics_df["Model"].tolist()
    x = np.arange(len(models))
    width = 0.35
    ax1.bar(x - width / 2, metrics_df["WAPE"], width, label="WAPE", color="#4C78A8")
    ax1.bar(x + width / 2, metrics_df["RMSSE"], width, label="RMSSE", color="#F58518")
    ax1.set_xticks(x)
    ax1.set_xticklabels(models, rotation=15)
    ax1.set_title("28-Day Fixed-Origin Validation: WAPE & RMSSE")
    ax1.set_ylabel("Error (Lower is Better)")
    ax1.legend()

    top_imp = importance_df.head(12).iloc[::-1]
    ax2.barh(top_imp["feature"], top_imp["importance_gain"], color="#54A24B")
    ax2.set_title("Top 12 LightGBM Features by Split Gain")
    ax2.set_xlabel("Total Gain")
    fig.tight_layout()
    fig.savefig(figures_dir / "06_model_comparison_and_feature_importance.png")
    plt.close(fig)

    # 7. Actual vs Predicted examples (4 diverse series)
    series_summary = (
        val_df.groupby(["id", "cat_id", "demand_pattern"], observed=True)["sales"]
        .sum()
        .reset_index()
    )
    chosen_ids = []
    for cat in ["FOODS", "HOBBIES", "HOUSEHOLD"]:
        sub = series_summary[series_summary["cat_id"] == cat].sort_values("sales", ascending=False)
        if not sub.empty:
            chosen_ids.append(sub.iloc[0]["id"])
    interm = series_summary[series_summary["demand_pattern"] == "Intermittent"].sort_values("sales", ascending=False)
    if not interm.empty and interm.iloc[0]["id"] not in chosen_ids:
        chosen_ids.append(interm.iloc[0]["id"])

    fig, axes = plt.subplots(2, 2, figsize=(12, 7), sharex=True)
    for ax, sid in zip(axes.flat, chosen_ids[:4]):
        s = val_df[val_df["id"] == sid].sort_values("d_num")
        ax.plot(s["date"], s["sales"], label="Actual", color="black", linewidth=1.8, marker="o", markersize=3)
        ax.plot(s["date"], s["pred_lightgbm"], label="LightGBM", color="#E45756", linewidth=1.6)
        ax.plot(s["date"], s["pred_seasonal_naive"], label="Seasonal Naive", color="#4C78A8", linestyle="--", alpha=0.8)
        ax.set_title(f"{sid}")
        ax.set_ylabel("Units")
        ax.tick_params(axis="x", rotation=30)
    axes[0, 0].legend(fontsize=8)
    fig.suptitle("28-Day Fixed-Origin Forecast: Actual vs Predicted (d_1886 to d_1913)", y=1.01, fontsize=12)
    fig.tight_layout()
    fig.savefig(figures_dir / "07_actual_vs_predicted_examples.png", bbox_inches="tight")
    plt.close(fig)
