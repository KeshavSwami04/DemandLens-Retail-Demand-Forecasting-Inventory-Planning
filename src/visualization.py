"""Focused analytical visualizations generated from rolling-origin experiment outputs."""

from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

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


def generate_all_plots(
    val_preds_df: pd.DataFrame,
    eval_tables: dict,
    sim_per_series: pd.DataFrame,
    figures_dir: Path,
) -> None:
    """Generate 6 focused plots from the rolling-origin backtest and inventory simulation."""
    figures_dir.mkdir(parents=True, exist_ok=True)

    # 1. Actual vs forecast demand across representative series (Fold 3)
    f3 = val_preds_df[val_preds_df["fold"] == val_preds_df["fold"].max()].copy()
    series_totals = (
        f3.groupby(["id", "cat_id", "demand_pattern"], observed=True)["sales"]
        .sum()
        .reset_index()
    )
    chosen_ids = []
    for cat, pat in [("FOODS", "Smooth"), ("HOUSEHOLD", "Smooth"), ("HOBBIES", "Intermittent"), ("FOODS", "Intermittent")]:
        sub = series_totals[(series_totals["cat_id"] == cat) & (series_totals["demand_pattern"] == pat)]
        if sub.empty:
            sub = series_totals[series_totals["cat_id"] == cat]
        sub = sub.sort_values("sales", ascending=False)
        for sid in sub["id"]:
            if sid not in chosen_ids:
                chosen_ids.append(sid)
                break

    fig, axes = plt.subplots(2, 2, figsize=(12, 7), sharex=True)
    for ax, sid in zip(axes.flat, chosen_ids[:4]):
        s = f3[f3["id"] == sid].sort_values("d_num")
        pat = s["demand_pattern"].iloc[0]
        ax.plot(s["date"], s["sales"], label="Actual", color="black", linewidth=1.8, marker="o", markersize=3)
        ax.plot(s["date"], s["pred_lgbm_tweedie"], label="LightGBM (Tweedie)", color="#E45756", linewidth=1.5)
        ax.plot(s["date"], s["pred_lgbm_l2"], label="LightGBM (L2)", color="#4C78A8", linewidth=1.3, linestyle="--")
        ax.plot(s["date"], s["pred_sba"], label="Croston SBA", color="#54A24B", linewidth=1.2, linestyle=":")
        ax.set_title(f"{sid} ({pat})")
        ax.set_ylabel("Units")
        ax.tick_params(axis="x", rotation=30)
    axes[0, 0].legend(fontsize=8)
    fig.suptitle("Fold 3 (d_1886–d_1913): Actual vs Forecast Across Representative Series", y=1.01, fontsize=12)
    fig.tight_layout()
    fig.savefig(figures_dir / "01_actual_vs_forecast_examples.png", bbox_inches="tight")
    plt.close(fig)

    # 2. Model performance across rolling folds
    by_fold = eval_tables["by_fold"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5))
    for model_name, grp in by_fold.groupby("Model", sort=False):
        grp_s = grp.sort_values("Fold")
        ax1.plot(grp_s["Fold"], grp_s["WAPE"], marker="o", label=model_name)
        ax2.plot(grp_s["Fold"], grp_s["RMSSE"], marker="o", label=model_name)
    ax1.set_xticks(sorted(by_fold["Fold"].unique()))
    ax1.set_title("WAPE Across Rolling-Origin Folds")
    ax1.set_xlabel("Fold")
    ax1.set_ylabel("WAPE (Lower is Better)")
    ax2.set_xticks(sorted(by_fold["Fold"].unique()))
    ax2.set_title("Mean RMSSE Across Rolling-Origin Folds")
    ax2.set_xlabel("Fold")
    ax2.set_ylabel("RMSSE (Lower is Better)")
    ax2.legend(fontsize=8, bbox_to_anchor=(1.02, 1), loc="upper left")
    fig.tight_layout()
    fig.savefig(figures_dir / "02_model_performance_across_folds.png", bbox_inches="tight")
    plt.close(fig)

    # 3. Performance by demand pattern (Intermittent vs Smooth)
    by_pat = eval_tables["by_pattern"]
    piv_wape = by_pat.pivot(index="Model", columns="demand_pattern", values="WAPE")
    piv_rmsse = by_pat.pivot(index="Model", columns="demand_pattern", values="RMSSE")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5))
    piv_wape.plot(kind="bar", ax=ax1, color=["#E45756", "#4C78A8"])
    ax1.set_title("WAPE: Intermittent vs Smooth Demand")
    ax1.set_ylabel("WAPE")
    ax1.tick_params(axis="x", rotation=25)
    piv_rmsse.plot(kind="bar", ax=ax2, color=["#E45756", "#4C78A8"])
    ax2.set_title("RMSSE: Intermittent vs Smooth Demand")
    ax2.set_ylabel("RMSSE")
    ax2.tick_params(axis="x", rotation=25)
    fig.tight_layout()
    fig.savefig(figures_dir / "03_intermittent_vs_smooth_comparison.png", bbox_inches="tight")
    plt.close(fig)

    # 4. Performance by category and store
    by_cat = eval_tables["by_category"]
    by_store = eval_tables["by_store"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4.5))
    by_cat.pivot(index="cat_id", columns="Model", values="RMSSE").plot(kind="bar", ax=ax1)
    ax1.set_title("Mean RMSSE by Product Category")
    ax1.set_ylabel("RMSSE")
    ax1.tick_params(axis="x", rotation=0)
    ax1.legend(fontsize=7)

    by_store.pivot(index="store_id", columns="Model", values="WAPE").plot(kind="bar", ax=ax2)
    ax2.set_title("WAPE by Store")
    ax2.set_ylabel("WAPE")
    ax2.tick_params(axis="x", rotation=30)
    ax2.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(figures_dir / "04_performance_by_category_and_store.png", bbox_inches="tight")
    plt.close(fig)

    # 5. Combined overall metric comparison (WAPE vs Sampled Dollar-Weighted RMSSE)
    comb = eval_tables["combined"].sort_values("Sampled_Dollar_Weighted_RMSSE")
    fig, ax = plt.subplots(figsize=(10, 4.5))
    x = np.arange(len(comb))
    w = 0.35
    ax.bar(x - w / 2, comb["WAPE"], w, label="WAPE", color="#4C78A8")
    ax.bar(x + w / 2, comb["Sampled_Dollar_Weighted_RMSSE"], w, label="Sampled Dollar-Weighted RMSSE", color="#F58518")
    ax.set_xticks(x)
    ax.set_xticklabels(comb["Model"], rotation=20)
    ax.set_title("Combined 3-Fold Model Comparison")
    ax.set_ylabel("Error (Lower is Better)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(figures_dir / "05_combined_model_comparison.png", bbox_inches="tight")
    plt.close(fig)

    # 6. Inventory simulation results by demand pattern
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4))
    sim_pat = sim_per_series.groupby("demand_pattern", observed=True).agg(
        fill_rate=("fill_rate", lambda s: s.mean() * 100),
        stockout_rate=("stockout_rate", lambda s: s.mean() * 100),
        avg_on_hand=("avg_on_hand_inventory", "mean"),
    )
    sim_pat[["fill_rate", "stockout_rate"]].plot(kind="bar", ax=ax1, color=["#54A24B", "#E45756"])
    ax1.set_title("Fold 3 Inventory Simulation: Fill Rate vs Stockout Rate (%)")
    ax1.set_ylabel("Percentage (%)")
    ax1.tick_params(axis="x", rotation=0)

    sim_pat["avg_on_hand"].plot(kind="bar", ax=ax2, color="#4C78A8")
    ax2.set_title("Average On-Hand Inventory by Demand Pattern")
    ax2.set_ylabel("Units")
    ax2.tick_params(axis="x", rotation=0)
    fig.tight_layout()
    fig.savefig(figures_dir / "06_inventory_simulation_results.png", bbox_inches="tight")
    plt.close(fig)
