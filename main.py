"""End-to-end entry point for the DemandLens forecasting and inventory pipeline."""

from pathlib import Path
# pyrefly: ignore[missing-import]
import numpy as np

from src.data_loader import find_raw_data_dir, verify_raw_files
from src.evaluation import compute_series_rmsse_denominators, evaluate_models
from src.forecasting import train_and_forecast_lightgbm
from src.inventory import InventoryConfig, generate_inventory_recommendations
from src.preprocessing import TRAIN_END_DAY, run_preprocessing
from src.visualization import generate_eda_plots, generate_evaluation_plots


def main() -> None:
    np.random.seed(42)
    root = Path(__file__).resolve().parent
    results_dir = root / "results"
    figures_dir = root / "figures"
    results_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    raw_dir = find_raw_data_dir(root)
    file_sizes = verify_raw_files(raw_dir)
    print(f"Verified raw M5 dataset in: {raw_dir}")
    for fname, size in file_sizes.items():
        print(f"  - {fname}: {size:,} bytes")

    print("\nRunning preprocessing and stratified subset selection (150 series)...")
    full_df, meta_df = run_preprocessing(raw_dir=raw_dir, n_series=150, seed=42, force=False)
    print(f"Loaded processed dataset: {full_df.shape[0]:,} rows x {full_df.shape[1]} columns")

    print("\nGenerating EDA plots...")
    generate_eda_plots(full_df, meta_df, figures_dir)

    print("\nTraining global LightGBM model and running 28-day fixed-origin validation (d_1886..d_1913)...")
    val_preds_df, _, importance_df = train_and_forecast_lightgbm(full_df, seed=42)

    train_df = full_df[full_df["d_num"] <= TRAIN_END_DAY]
    rmsse_denoms = compute_series_rmsse_denominators(train_df)

    pred_cols = {
        "Seasonal Naive": "pred_seasonal_naive",
        "Moving Average": "pred_moving_avg",
        "LightGBM": "pred_lightgbm",
    }
    overall_df, cat_df, lvl_df, pat_df = evaluate_models(val_preds_df, pred_cols, rmsse_denoms)

    overall_df.to_csv(results_dir / "metrics.csv", index=False)
    cat_df.to_csv(results_dir / "metrics_by_category.csv", index=False)
    lvl_df.to_csv(results_dir / "metrics_by_demand_level.csv", index=False)
    pat_df.to_csv(results_dir / "metrics_by_pattern.csv", index=False)
    importance_df.to_csv(results_dir / "feature_importance.csv", index=False)
    val_preds_df.to_csv(results_dir / "forecasts.csv", index=False)

    print("\nGenerating evaluation plots...")
    generate_evaluation_plots(overall_df, importance_df, val_preds_df, figures_dir)

    print("\nGenerating simulated inventory replenishment recommendations...")
    inv_config = InventoryConfig(lead_time_days=7, review_period_days=7, service_level=0.95)
    inv_df = generate_inventory_recommendations(
        train_df=train_df,
        val_forecasts_df=val_preds_df,
        forecast_col="pred_lightgbm",
        config=inv_config,
    )
    inv_df.to_csv(results_dir / "inventory_recommendations.csv", index=False)

    print("\n=== Overall 28-Day Fixed-Origin Validation Metrics ===")
    print(overall_df.to_string(index=False))
    print(f"\nSaved results to {results_dir} and figures to {figures_dir}.")


if __name__ == "__main__":
    main()
