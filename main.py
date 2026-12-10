"""End-to-end entry point for DemandLens rolling-origin forecasting and inventory simulation."""

import argparse
from pathlib import Path
import time
# pyrefly: ignore[missing-import]
import numpy as np

import pandas as pd

from src.data_loader import find_raw_data_dir, verify_raw_files
from src.evaluation import (
    compute_fold_ranking_stability,
    compute_paired_statistical_tests,
    evaluate_rolling_backtest,
)
from src.forecasting import MODEL_PRED_COLS, run_rolling_origin_backtest
from src.inventory import (
    InventoryConfig,
    generate_inventory_recommendations,
    run_cost_sensitivity_analysis,
    run_inventory_policy_comparison,
    run_lead_time_robustness,
    simulate_periodic_review_inventory,
)
from src.preprocessing import run_preprocessing
from src.uncertainty import evaluate_prediction_intervals
from src.visualization import generate_all_plots


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="DemandLens Rolling-Origin Forecasting & Inventory Pipeline")
    parser.add_argument("--n-series", type=int, default=1500, help="Number of stratified series (default: 1500, quick test: 150)")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for reproducibility")
    parser.add_argument("--results-dir", type=str, default="results", help="Output directory for CSV results")
    parser.add_argument("--figures-dir", type=str, default="figures", help="Output directory for plots")
    parser.add_argument("--force-preprocess", action="store_true", help="Recompute Parquet preprocessing from raw CSVs")
    parser.add_argument("--from-saved-forecasts", action="store_true", help="Reuse existing results/forecasts.csv without retraining models")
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

    forecasts_path = results_dir / "forecasts.csv"
    if args.from_saved_forecasts and forecasts_path.is_file():
        print("\n[2/6] Loading saved rolling-origin forecasts...")
        val_preds_df = pd.read_csv(forecasts_path, parse_dates=["date"])
        importance_df = pd.read_csv(results_dir / "feature_importance.csv") if (results_dir / "feature_importance.csv").is_file() else pd.DataFrame()
    else:
        print("\n[2/6] Running 3-fold rolling-origin backtest (6 models)...")
        val_preds_df, importance_df = run_rolling_origin_backtest(full_df, seed=args.seed)

    print("\n[3/6] Computing evaluation metrics, fold ranking stability & paired statistical tests...")
    eval_tables = evaluate_rolling_backtest(full_df, val_preds_df, MODEL_PRED_COLS)
    ranking_df = compute_fold_ranking_stability(eval_tables["by_fold"])
    stat_tests_df = compute_paired_statistical_tests(eval_tables["per_series"], seed=args.seed)

    eval_tables["by_fold"].to_csv(results_dir / "metrics_by_fold.csv", index=False)
    eval_tables["combined"].to_csv(results_dir / "metrics_combined.csv", index=False)
    eval_tables["combined"].to_csv(results_dir / "metrics.csv", index=False)
    eval_tables["per_series"].to_csv(results_dir / "metrics_per_series.csv", index=False)
    eval_tables["by_category"].to_csv(results_dir / "metrics_by_category.csv", index=False)
    eval_tables["by_store"].to_csv(results_dir / "metrics_by_store.csv", index=False)
    eval_tables["by_demand_level"].to_csv(results_dir / "metrics_by_demand_level.csv", index=False)
    eval_tables["by_pattern"].to_csv(results_dir / "metrics_by_pattern.csv", index=False)
    ranking_df.to_csv(results_dir / "fold_ranking_stability.csv", index=False)
    stat_tests_df.to_csv(results_dir / "statistical_comparisons.csv", index=False)
    if not importance_df.empty:
        importance_df.to_csv(results_dir / "feature_importance.csv", index=False)
    if not args.from_saved_forecasts:
        val_preds_df.to_csv(forecasts_path, index=False)

    print("\n[4/6] Evaluating empirical asymmetric prediction intervals (Fold 3 from Folds 1-2)...")
    pi_overall_df, pi_seg_df, pi_hor_df = evaluate_prediction_intervals(val_preds_df, target_fold=3)
    pi_overall_df.to_csv(results_dir / "prediction_intervals_overall.csv", index=False)
    pi_seg_df.to_csv(results_dir / "prediction_intervals_by_segment.csv", index=False)
    pi_hor_df.to_csv(results_dir / "prediction_intervals_by_horizon.csv", index=False)

    print("\n[5/6] Running OOS inventory calibration, cost-based newsvendor & lead-time robustness...")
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
    cost_sens_df = run_cost_sensitivity_analysis(val_preds_df, target_fold=3)
    lt_robust_df = run_lead_time_robustness(val_preds_df, forecast_col="pred_lgbm_tweedie", target_fold=3)

    inv_df.to_csv(results_dir / "inventory_recommendations.csv", index=False)
    sim_per_series.to_csv(results_dir / "inventory_simulation_per_series.csv", index=False)
    sim_summary.to_csv(results_dir / "inventory_simulation_summary.csv", index=False)
    policy_comp_df.to_csv(results_dir / "inventory_policy_comparison.csv", index=False)
    cost_sens_df.to_csv(results_dir / "inventory_cost_sensitivity.csv", index=False)
    lt_robust_df.to_csv(results_dir / "inventory_lead_time_robustness.csv", index=False)

    print("\n[6/6] Generating plots...")
    generate_all_plots(val_preds_df, eval_tables, sim_per_series, figures_dir)

    elapsed = time.perf_counter() - t0
    print(f"\n=== Combined 3-Fold Results ({args.n_series} series, {elapsed:.1f}s) ===")
    print(eval_tables["combined"].to_string(index=False))
    print("\n=== Fold 3 Inventory Simulation Summary ===")
    print(sim_summary.to_string(index=False))


if __name__ == "__main__":
    main()
