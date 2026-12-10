"""End-to-end entry point for DemandLens rolling-origin forecasting and inventory simulation."""

import argparse
from pathlib import Path
import time
# pyrefly: ignore[missing-import]
import numpy as np

from src.data_loader import find_raw_data_dir, verify_raw_files
from src.evaluation import evaluate_rolling_backtest
from src.forecasting import MODEL_PRED_COLS, run_rolling_origin_backtest
from src.inventory import (
    InventoryConfig,
    generate_inventory_recommendations,
    run_inventory_policy_comparison,
    simulate_periodic_review_inventory,
)
from src.preprocessing import run_preprocessing
from src.visualization import generate_all_plots


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="DemandLens Rolling-Origin Forecasting & Inventory Pipeline")
    parser.add_argument("--n-series", type=int, default=1500, help="Number of stratified series (default: 1500, quick test: 150)")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for reproducibility")
    parser.add_argument("--results-dir", type=str, default="results", help="Output directory for CSV results")
    parser.add_argument("--figures-dir", type=str, default="figures", help="Output directory for plots")
    parser.add_argument("--force-preprocess", action="store_true", help="Recompute Parquet preprocessing from raw CSVs")
    return parser.parse_args()


def main() -> None:
    t0 = time.perf_counter()
    args = parse_args()
    np.random.seed(args.seed)

    root = Path(__file__).resolve().parent
    results_dir = root / args.results_dir
    figures_dir = root / args.figures_dir
    results_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    raw_dir = find_raw_data_dir(root)
    verify_raw_files(raw_dir)
    print(f"Verified raw M5 dataset in: {raw_dir}")

    print(f"\n[1/5] Preparing stratified subset (n_series={args.n_series}, seed={args.seed})...")
    full_df, meta_df = run_preprocessing(
        raw_dir=raw_dir, n_series=args.n_series, seed=args.seed, force=args.force_preprocess
    )
    print(f"Loaded processed dataset: {full_df.shape[0]:,} rows x {full_df.shape[1]} columns ({meta_df['id'].nunique()} series)")

    print("\n[2/5] Running 3-fold rolling-origin backtest (6 models)...")
    val_preds_df, importance_df = run_rolling_origin_backtest(full_df, seed=args.seed)

    print("\n[3/5] Computing evaluation metrics across folds and segments...")
    eval_tables = evaluate_rolling_backtest(full_df, val_preds_df, MODEL_PRED_COLS)

    eval_tables["by_fold"].to_csv(results_dir / "metrics_by_fold.csv", index=False)
    eval_tables["combined"].to_csv(results_dir / "metrics_combined.csv", index=False)
    eval_tables["combined"].to_csv(results_dir / "metrics.csv", index=False)
    eval_tables["per_series"].to_csv(results_dir / "metrics_per_series.csv", index=False)
    eval_tables["by_category"].to_csv(results_dir / "metrics_by_category.csv", index=False)
    eval_tables["by_store"].to_csv(results_dir / "metrics_by_store.csv", index=False)
    eval_tables["by_demand_level"].to_csv(results_dir / "metrics_by_demand_level.csv", index=False)
    eval_tables["by_pattern"].to_csv(results_dir / "metrics_by_pattern.csv", index=False)
    importance_df.to_csv(results_dir / "feature_importance.csv", index=False)
    val_preds_df.to_csv(results_dir / "forecasts.csv", index=False)

    print("\n[4/5] Calibrating out-of-sample inventory policy & running Fold 3 simulation...")
    inv_config = InventoryConfig(
        lead_time_days=7, review_period_days=7, service_level=0.95, safety_stock_method="empirical"
    )
    inv_df = generate_inventory_recommendations(
        val_preds_df=val_preds_df,
        forecast_col="pred_lgbm_tweedie",
        target_fold=3,
        config=inv_config,
    )
    sim_per_series, sim_summary = simulate_periodic_review_inventory(
        val_preds_df=val_preds_df,
        inv_df=inv_df,
        target_fold=3,
        config=inv_config,
    )
    policy_comp_df = run_inventory_policy_comparison(val_preds_df, target_fold=3)
    inv_df.to_csv(results_dir / "inventory_recommendations.csv", index=False)
    sim_per_series.to_csv(results_dir / "inventory_simulation_per_series.csv", index=False)
    sim_summary.to_csv(results_dir / "inventory_simulation_summary.csv", index=False)
    policy_comp_df.to_csv(results_dir / "inventory_policy_comparison.csv", index=False)

    print("\n[5/5] Generating plots...")
    generate_all_plots(val_preds_df, eval_tables, sim_per_series, figures_dir)

    elapsed = time.perf_counter() - t0
    print(f"\n=== Combined 3-Fold Results ({args.n_series} series, {elapsed:.1f}s) ===")
    print(eval_tables["combined"].to_string(index=False))
    print("\n=== Fold 3 Inventory Simulation Summary ===")
    print(sim_summary.to_string(index=False))


if __name__ == "__main__":
    main()
