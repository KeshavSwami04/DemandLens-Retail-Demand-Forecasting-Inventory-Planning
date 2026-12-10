"""Focused unit tests for DemandLens time-series features, models, metrics, and inventory."""

import math
import unittest
# pyrefly: ignore[missing-import]
import lightgbm as lgb
# pyrefly: ignore[missing-import]
import numpy as np
import pandas as pd

from src.evaluation import (
    compute_fold_ranking_stability,
    compute_metrics,
    compute_paired_statistical_tests,
    compute_pre_origin_dollar_weights,
    compute_series_rmsse_denominators,
    holm_bonferroni_adjust,
)
from src.feature_engineering import (
    CATEGORICAL_FEATURES,
    FEATURE_COLUMNS,
    add_calendar_and_price_features,
    add_lag_and_rolling_features,
    compute_step_sales_features,
)
from src.forecasting import (
    DEFAULT_FOLDS,
    croston_point_forecast,
    run_single_fold,
)
from src.inventory import (
    InventoryConfig,
    compute_newsvendor_critical_fractile,
    estimate_oos_horizon_error_stats,
    generate_inventory_recommendations,
    run_inventory_policy_comparison,
    run_lead_time_robustness,
    simulate_periodic_review_inventory,
)
from src.preprocessing import select_representative_series
from src.uncertainty import (
    apply_prediction_intervals,
    calibrate_asymmetric_residual_quantiles,
    compute_interval_metrics,
    evaluate_prediction_intervals,
)


def _make_synthetic_panel(n_series: int = 4, n_days: int = 80) -> pd.DataFrame:
    rows = []
    dates = pd.date_range("2016-01-01", periods=n_days, freq="D")
    weekdays = ["Friday", "Saturday", "Sunday", "Monday", "Tuesday", "Wednesday", "Thursday"]
    for s_idx in range(n_series):
        sid = f"ITEM_{s_idx}_CA_1_validation"
        for d_idx in range(1, n_days + 1):
            rows.append(
                {
                    "id": sid,
                    "item_id": f"ITEM_{s_idx}",
                    "dept_id": "FOODS_1",
                    "cat_id": "FOODS",
                    "store_id": "CA_1",
                    "state_id": "CA",
                    "d": f"d_{d_idx}",
                    "d_num": d_idx,
                    "date": dates[d_idx - 1],
                    "wm_yr_wk": 11601 + (d_idx - 1) // 7,
                    "weekday": weekdays[(d_idx - 1) % 7],
                    "wday": ((d_idx - 1) % 7) + 1,
                    "month": dates[d_idx - 1].month,
                    "year": dates[d_idx - 1].year,
                    "event_name_1": "None",
                    "event_type_1": "None",
                    "snap_CA": 1 if d_idx % 10 == 0 else 0,
                    "snap_TX": 0,
                    "snap_WI": 0,
                    "sell_price": 2.5 + 0.1 * s_idx,
                    "demand_level": "Medium",
                    "demand_pattern": "Smooth" if s_idx % 2 == 0 else "Intermittent",
                    "snap_active": 1 if d_idx % 10 == 0 else 0,
                    "sales": float((d_idx + s_idx) % 5),
                }
            )
    return pd.DataFrame(rows)


class TestDemandLens(unittest.TestCase):
    def test_lag_and_rolling_features_no_target_leakage(self) -> None:
        df = _make_synthetic_panel(n_series=1, n_days=40)
        feat = add_lag_and_rolling_features(add_calendar_and_price_features(df))
        row_35 = feat[feat["d_num"] == 35].iloc[0]
        sales_arr = df.sort_values("d_num")["sales"].to_numpy()
        # d_num=35 corresponds to index 34; shifted rolling mean 7 uses indices 27..33
        self.assertAlmostEqual(row_35["lag_1"], sales_arr[33], places=5)
        self.assertAlmostEqual(row_35["lag_7"], sales_arr[27], places=5)
        self.assertAlmostEqual(row_35["rolling_mean_7"], float(np.mean(sales_arr[27:34])), places=5)
        self.assertAlmostEqual(row_35["rolling_mean_28"], float(np.mean(sales_arr[6:34])), places=5)

    def test_recursive_forecast_no_validation_leakage(self) -> None:
        df1 = _make_synthetic_panel(n_series=3, n_days=80)
        df2 = df1.copy()
        # Corrupt validation actuals (d_num > 52) in df2
        df2.loc[df2["d_num"] > 52, "sales"] = 9999.0

        f1 = add_calendar_and_price_features(df1)
        f2 = add_calendar_and_price_features(df2)

        out1, _ = run_single_fold(f1, fold_id=1, train_end_day=52, val_start_day=53, val_end_day=80, seed=42)
        out2, _ = run_single_fold(f2, fold_id=1, train_end_day=52, val_start_day=53, val_end_day=80, seed=42)

        np.testing.assert_allclose(out1["pred_lgbm_l2"], out2["pred_lgbm_l2"], rtol=1e-6)
        np.testing.assert_allclose(out1["pred_lgbm_tweedie"], out2["pred_lgbm_tweedie"], rtol=1e-6)
        self.assertTrue((out1["pred_lgbm_tweedie"] >= 0.0).all())
        self.assertTrue(np.isfinite(out1["pred_lgbm_tweedie"]).all())

    def test_rolling_origin_date_boundaries(self) -> None:
        self.assertEqual(len(DEFAULT_FOLDS), 3)
        for fold_id, train_end, val_start, val_end in DEFAULT_FOLDS:
            self.assertEqual(val_start, train_end + 1)
            self.assertEqual(val_end - val_start + 1, 28)

    def test_croston_and_sba_edge_cases(self) -> None:
        self.assertEqual(croston_point_forecast(np.zeros(30)), 0.0)
        self.assertEqual(croston_point_forecast(np.zeros(30), sba=True), 0.0)
        y = np.array([0, 0, 4, 0, 0, 4, 0, 0, 4], dtype=float)
        c_val = croston_point_forecast(y, alpha=0.1, sba=False)
        sba_val = croston_point_forecast(y, alpha=0.1, sba=True)
        self.assertGreater(c_val, 0.0)
        self.assertAlmostEqual(sba_val, c_val * 0.95, places=6)

    def test_rmsse_active_period_and_weighted_metric(self) -> None:
        # Leading zeros before first non-zero sale should be excluded from RMSSE denominator
        train_df = pd.DataFrame(
            {
                "id": ["A"] * 6 + ["CONST"] * 4,
                "d_num": [1, 2, 3, 4, 5, 6, 1, 2, 3, 4],
                "sales": [0.0, 0.0, 2.0, 4.0, 2.0, 4.0, 3.0, 3.0, 3.0, 3.0],
                "sell_price": [1.0] * 10,
            }
        )
        denoms = compute_series_rmsse_denominators(train_df)
        # Active sales for A are [2, 4, 2, 4] -> diffs [2, -2, 2] -> squared diffs [4, 4, 4] -> mean = 4.0
        self.assertAlmostEqual(denoms["A"], 4.0, places=6)
        self.assertTrue(np.isnan(denoms["CONST"]))

        weights = compute_pre_origin_dollar_weights(train_df, train_end_day=6, lookback_days=4)
        self.assertAlmostEqual(float(weights.sum()), 1.0, places=6)

        m = compute_metrics(
            y_true=np.array([2.0, 2.0, 3.0, 3.0]),
            y_pred=np.array([0.0, 0.0, 3.0, 3.0]),
            series_ids=np.array(["A", "A", "CONST", "CONST"]),
            rmsse_denoms=denoms,
            dollar_weights=weights,
        )
        # For A: MSE=4.0, denom=4.0 -> RMSSE=1.0; CONST is excluded (zero denominator)
        self.assertAlmostEqual(m["RMSSE"], 1.0, places=6)
        self.assertEqual(m["n_valid_rmsse_series"], 1)
        self.assertAlmostEqual(m["Sampled_Dollar_Weighted_RMSSE"], 1.0, places=6)

    def test_inventory_oos_calibration_and_simulation(self) -> None:
        # Build 2 calibration folds + 1 target fold
        rows = []
        for fold in (1, 2, 3):
            for d in range(1, 29):
                rows.append(
                    {
                        "fold": fold,
                        "id": "S1",
                        "item_id": "S1",
                        "cat_id": "FOODS",
                        "store_id": "CA_1",
                        "demand_level": "Medium",
                        "demand_pattern": "Smooth",
                        "d_num": (fold - 1) * 28 + d,
                        "sales": 2.0 if d <= 14 else 1.0,
                        "pred_lgbm_tweedie": 2.0 if fold < 3 else (2.0 if d <= 7 else 4.0),
                    }
                )
        df = pd.DataFrame(rows)
        cfg = InventoryConfig(lead_time_days=7, review_period_days=7, service_level=0.95)
        inv = generate_inventory_recommendations(df, "pred_lgbm_tweedie", target_fold=3, config=cfg)
        row = inv.iloc[0]
        # Fold 3 first 7 days = 7 * 2.0 = 14.0; days 8..14 = 7 * 4.0 = 28.0 -> L+R = 42.0
        self.assertAlmostEqual(row["expected_lead_time_demand"], 14.0, places=5)
        self.assertEqual(row["recommended_order_qty"], math.ceil(42.0 + row["protection_safety_stock"]))

        sim_ps, sim_sum = simulate_periodic_review_inventory(df, inv, target_fold=3, config=cfg)
        self.assertEqual(len(sim_ps), 1)
        self.assertEqual(sim_sum.iloc[0]["Segment"], "Overall")
        self.assertGreaterEqual(sim_ps.iloc[0]["fill_rate"], 0.0)
        self.assertLessEqual(sim_ps.iloc[0]["fill_rate"], 1.0)

    def test_sampling_reproducibility_and_stratification(self) -> None:
        # Synthetic wide sales for 3 categories x 2 stores x 6 items = 36 eligible series
        n_days = 40
        day_cols = [f"d_{i}" for i in range(1, n_days + 1)]
        rows = []
        price_rows = []
        rng = np.random.default_rng(123)
        for cat in ("FOODS", "HOBBIES", "HOUSEHOLD"):
            for store in ("CA_1", "TX_1"):
                for k in range(6):
                    sid = f"{cat}_{k}_{store}_validation"
                    item_id = f"{cat}_{k}"
                    sales_vals = rng.integers(0, 5 + k * 2, size=n_days)
                    sales_vals[:20] = np.maximum(sales_vals[:20], 1)  # ensure >= 14 non-zero days
                    rows.append(
                        {
                            "id": sid,
                            "item_id": item_id,
                            "dept_id": f"{cat}_1",
                            "cat_id": cat,
                            "store_id": store,
                            "state_id": store[:2],
                            **dict(zip(day_cols, sales_vals)),
                        }
                    )
                    price_rows.append(
                        {"store_id": store, "item_id": item_id, "wm_yr_wk": 11601, "sell_price": 3.0}
                    )
        sales_df = pd.DataFrame(rows)
        cal_df = pd.DataFrame({"d_num": list(range(1, n_days + 1)), "wm_yr_wk": [11601] * n_days})
        prices_df = pd.DataFrame(price_rows)

        s1 = select_representative_series(sales_df, cal_df, prices_df, n_series=18, seed=42, origin_day=n_days)
        s2 = select_representative_series(sales_df, cal_df, prices_df, n_series=18, seed=42, origin_day=n_days)
        self.assertListEqual(s1["id"].tolist(), s2["id"].tolist())
        self.assertEqual(set(s1["cat_id"]), {"FOODS", "HOBBIES", "HOUSEHOLD"})
        self.assertEqual(set(s1["store_id"]), {"CA_1", "TX_1"})
        self.assertEqual(set(s1["demand_level"]), {"Low", "Medium", "High"})

    def test_weighted_rmsse_edge_cases(self) -> None:
        train_df = pd.DataFrame(
            {
                "id": ["A", "A", "A", "B", "B", "B"],
                "d_num": [1, 2, 3, 1, 2, 3],
                "sales": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                "sell_price": [2.0] * 6,
            }
        )
        denoms = compute_series_rmsse_denominators(train_df)
        weights = compute_pre_origin_dollar_weights(train_df, train_end_day=3, lookback_days=3)
        self.assertTrue(weights.isna().all())
        m = compute_metrics(
            y_true=np.array([0.0, 0.0]),
            y_pred=np.array([1.0, 1.0]),
            series_ids=np.array(["A", "B"]),
            rmsse_denoms=denoms,
            dollar_weights=weights,
        )
        self.assertTrue(np.isnan(m["RMSSE"]))
        self.assertTrue(np.isnan(m["Sampled_Dollar_Weighted_RMSSE"]))
        self.assertEqual(m["n_valid_rmsse_series"], 0)

    def test_empirical_safety_stock_quantiles_and_no_target_fold_leakage(self) -> None:
        # Fold 1 has negative errors (over-forecasting) -> safety stock must clamp to 0.0
        cal_neg = pd.DataFrame(
            {
                "fold": [1] * 14,
                "id": ["S1"] * 7 + ["S2"] * 7,
                "item_id": ["S1"] * 7 + ["S2"] * 7,
                "cat_id": ["FOODS"] * 14,
                "store_id": ["CA_1"] * 14,
                "demand_level": ["Low"] * 14,
                "demand_pattern": ["Smooth"] * 14,
                "d_num": list(range(1, 8)) * 2,
                "sales": [1.0] * 14,
                "pred_lgbm_tweedie": [3.0] * 14,
            }
        )
        target_f2 = cal_neg.copy()
        target_f2["fold"] = 2
        target_f2["d_num"] = target_f2["d_num"] + 7
        both = pd.concat([cal_neg, target_f2], ignore_index=True)

        cfg_emp = InventoryConfig(lead_time_days=3, review_period_days=4, service_level=0.95, safety_stock_method="empirical")
        inv_emp = generate_inventory_recommendations(both, "pred_lgbm_tweedie", target_fold=2, config=cfg_emp)
        self.assertTrue((inv_emp["lead_time_safety_stock"] == 0.0).all())
        self.assertTrue((inv_emp["protection_safety_stock"] == 0.0).all())

        # Must raise if no prior folds (< target_fold) exist
        with self.assertRaises(ValueError):
            generate_inventory_recommendations(cal_neg, "pred_lgbm_tweedie", target_fold=1, config=cfg_emp)

    def test_replenishment_arrival_timing_and_simulation_edge_cases(self) -> None:
        # Verify order placed on day 0 arrives on day L=3 (not day 2), preventing stockout on day 3
        inv_df = pd.DataFrame(
            [
                {
                    "id": "S_TIME",
                    "cat_id": "FOODS",
                    "demand_pattern": "Smooth",
                    "demand_level": "Medium",
                    "reorder_point": 0.0,       # initial on_hand = 0
                    "order_up_to_level": 10.0,  # day 0 orders 10, arrives on day 3
                },
                {
                    "id": "S_ZERO",
                    "cat_id": "HOBBIES",
                    "demand_pattern": "Intermittent",
                    "demand_level": "Low",
                    "reorder_point": 0.0,
                    "order_up_to_level": 0.0,
                },
            ]
        )
        # Days 0..4: S_TIME demands [0, 0, 2, 5, 0] -> day 2 stocks out (2 unmet), day 3 receives 10 & fulfills 5
        val_df = pd.DataFrame(
            {
                "fold": [3] * 10,
                "id": ["S_TIME"] * 5 + ["S_ZERO"] * 5,
                "d_num": [1, 2, 3, 4, 5] * 2,
                "sales": [0.0, 0.0, 2.0, 5.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            }
        )
        cfg = InventoryConfig(lead_time_days=3, review_period_days=7, service_level=0.95)
        sim_ps, _ = simulate_periodic_review_inventory(val_df, inv_df, target_fold=3, config=cfg)
        s_time = sim_ps[sim_ps["id"] == "S_TIME"].iloc[0]
        s_zero = sim_ps[sim_ps["id"] == "S_ZERO"].iloc[0]

        self.assertAlmostEqual(s_time["unmet_demand_units"], 2.0, places=5)
        self.assertEqual(s_time["stockout_days"], 1)
        self.assertAlmostEqual(s_time["total_replenishment_qty"], 10.0, places=5)
        self.assertAlmostEqual(s_zero["fill_rate"], 1.0, places=5)
        self.assertAlmostEqual(s_zero["stockout_rate"], 0.0, places=5)

    def test_prediction_intervals_quantiles_coverage_and_no_leakage(self) -> None:
        rows = []
        for fold, train_end, residuals in [(1, 10, [-1.0, 0.0, 1.0, 3.0] * 10), (3, 50, [0.0, 1.0, 2.0, 4.0] * 10)]:
            for i, res in enumerate(residuals):
                pred = 0.5 if i % 2 == 0 else 5.0
                rows.append(
                    {
                        "fold": fold,
                        "train_end_day": train_end,
                        "d_num": train_end + 1 + (i % 28),
                        "id": f"S_{i % 4}",
                        "cat_id": "FOODS",
                        "demand_pattern": "Smooth",
                        "demand_level": "Medium",
                        "pred_lgbm_tweedie": pred,
                        "pred_lgbm_l2": pred,
                        "sales": max(0.0, pred + res),
                    }
                )
        df = pd.DataFrame(rows)
        cal = df[df["fold"] < 3]
        tgt = df[df["fold"] == 3]

        _, lookup = calibrate_asymmetric_residual_quantiles(cal, "pred_lgbm_tweedie", nominal_level=0.80, min_obs=5)
        pi_df = apply_prediction_intervals(tgt, lookup, "pred_lgbm_tweedie")

        self.assertTrue((pi_df["pi_lower"] >= 0.0).all())
        self.assertTrue((pi_df["pi_upper"] >= pi_df["pi_lower"]).all())

        m = compute_interval_metrics(pi_df, nominal_level=0.80)
        self.assertGreaterEqual(m["Empirical_Coverage"], 0.0)
        self.assertLessEqual(m["Empirical_Coverage"], 1.0)
        self.assertGreaterEqual(m["Mean_Interval_Score"], m["Mean_Interval_Width"])

        with self.assertRaises(ValueError):
            evaluate_prediction_intervals(df[df["fold"] == 3], target_fold=3)

    def test_newsvendor_critical_fractile_costs_and_lead_time_sensitivity(self) -> None:
        cf = compute_newsvendor_critical_fractile(stockout_penalty_per_unit=1.0, holding_cost_per_unit_day=0.02, review_period_days=7)
        self.assertAlmostEqual(cf, 1.0 / (1.0 + 0.14), places=6)

        rows = []
        for fold in (1, 2, 3):
            for d in range(1, 29):
                rows.append(
                    {
                        "fold": fold,
                        "id": "S1",
                        "item_id": "S1",
                        "cat_id": "FOODS",
                        "store_id": "CA_1",
                        "demand_level": "Medium",
                        "demand_pattern": "Smooth",
                        "d_num": (fold - 1) * 28 + d,
                        "sales": 3.0 if d % 2 == 0 else 1.0,
                        "pred_lgbm_tweedie": 2.0,
                    }
                )
        df = pd.DataFrame(rows)
        cfg = InventoryConfig(
            lead_time_days=7,
            review_period_days=7,
            safety_stock_method="newsvendor",
            holding_cost_per_unit_day=0.02,
            stockout_penalty_per_unit=1.0,
            fixed_order_cost=2.0,
        )
        inv = generate_inventory_recommendations(df, "pred_lgbm_tweedie", target_fold=3, config=cfg)
        self.assertAlmostEqual(inv.iloc[0]["service_level"], cf, places=4)

        sim_ps, sim_sum = simulate_periodic_review_inventory(df, inv, target_fold=3, config=cfg)
        expected_total = (
            sim_ps.iloc[0]["total_holding_cost"]
            + sim_ps.iloc[0]["total_stockout_cost"]
            + sim_ps.iloc[0]["total_ordering_cost"]
        )
        self.assertAlmostEqual(sim_ps.iloc[0]["total_simulated_cost"], expected_total, places=6)
        self.assertAlmostEqual(sim_sum.iloc[0]["total_simulated_cost"], expected_total, places=6)

        lt_df = run_lead_time_robustness(df, "pred_lgbm_tweedie", lead_times=(3, 7, 14), target_fold=3)
        self.assertEqual(set(lt_df["Lead_Time_Days"]), {3, 7, 14})

    def test_statistical_evaluation_ranking_and_paired_tests(self) -> None:
        fold_df = pd.DataFrame(
            [
                {"Fold": 1, "Model": "A", "WAPE": 0.7, "RMSE": 1.5, "RMSSE": 0.7, "Sampled_Dollar_Weighted_RMSSE": 0.75},
                {"Fold": 1, "Model": "B", "WAPE": 0.8, "RMSE": 1.6, "RMSSE": 0.8, "Sampled_Dollar_Weighted_RMSSE": 0.85},
                {"Fold": 2, "Model": "A", "WAPE": 0.72, "RMSE": 1.52, "RMSSE": 0.71, "Sampled_Dollar_Weighted_RMSSE": 0.76},
                {"Fold": 2, "Model": "B", "WAPE": 0.82, "RMSE": 1.62, "RMSSE": 0.81, "Sampled_Dollar_Weighted_RMSSE": 0.86},
            ]
        )
        rk = compute_fold_ranking_stability(fold_df)
        self.assertEqual(rk.loc[rk["Model"] == "A", "WAPE_mean_rank"].iloc[0], 1.0)
        self.assertEqual(rk.loc[rk["Model"] == "A", "WAPE_rank_std"].iloc[0], 0.0)

        ps_df = pd.DataFrame(
            [
                {"id": f"S_{i}", "Model": "A", "Fold": 1, "RMSSE": 0.7 + 0.01 * i, "abs_err_sum": 14.0}
                for i in range(10)
            ]
            + [
                {"id": f"S_{i}", "Model": "B", "Fold": 1, "RMSSE": 0.7 + 0.01 * i, "abs_err_sum": 14.0}
                for i in range(10)
            ]
        )
        st = compute_paired_statistical_tests(ps_df, model_pairs=(("A", "B"),), n_boot=100)
        self.assertTrue((st["Wilcoxon_p_value"] == 1.0).all())
        self.assertTrue((st["Holm_Adjusted_p_value"] == 1.0).all())
        self.assertFalse(st["Significant_Holm_05"].any())
        self.assertTrue((st["Mean_Diff_A_minus_B"] == 0.0).all())

    def test_distinct_lead_time_and_protection_period_safety_stock(self) -> None:
        rows = []
        for fold in (1, 2, 3):
            for sid in ("S_1", "S_2"):
                for d in range(1, 29):
                    rows.append(
                        {
                            "fold": fold,
                            "id": sid,
                            "item_id": "ITEM_1",
                            "cat_id": "FOODS",
                            "store_id": "CA_1",
                            "demand_level": "Medium",
                            "demand_pattern": "Smooth",
                            "d_num": (fold - 1) * 28 + d,
                            "sales": 2.0 if d <= 7 else (5.0 if sid == "S_1" else 4.0),
                            "pred_lgbm_tweedie": 2.0,
                        }
                    )
        df = pd.DataFrame(rows)
        for method in ("empirical", "normal", "newsvendor"):
            cfg = InventoryConfig(lead_time_days=7, review_period_days=7, service_level=0.95, safety_stock_method=method)
            inv = generate_inventory_recommendations(df, "pred_lgbm_tweedie", target_fold=3, config=cfg)
            self.assertAlmostEqual(inv.iloc[0]["lead_time_safety_stock"], 0.0, places=5)
            self.assertGreater(inv.iloc[0]["protection_safety_stock"], 5.0)

        short_df = df[df["d_num"] <= 10]
        with self.assertRaises(ValueError):
            estimate_oos_horizon_error_stats(short_df, "pred_lgbm_tweedie", horizon_days=14, quantile_level=0.95)

    def test_holm_bonferroni_and_cluster_bootstrap(self) -> None:
        adj = holm_bonferroni_adjust([0.001, 0.04, 0.03])
        np.testing.assert_allclose(adj, [0.003, 0.06, 0.06], rtol=1e-6)

        ps_rows = []
        for item_idx in range(12):
            for store in ("CA_1", "TX_1"):
                sid = f"I{item_idx}_{store}"
                for fold in (1, 2):
                    ps_rows.append({"id": sid, "item_id": f"I{item_idx}", "Model": "A", "Fold": fold, "RMSSE": 0.6 + 0.01 * item_idx, "abs_err_sum": 14.0})
                    ps_rows.append({"id": sid, "item_id": f"I{item_idx}", "Model": "B", "Fold": fold, "RMSSE": 0.8 + 0.01 * item_idx, "abs_err_sum": 20.0})
        ps_df = pd.DataFrame(ps_rows)
        r1 = compute_paired_statistical_tests(ps_df, model_pairs=(("A", "B"),), n_boot=200, seed=42)
        r2 = compute_paired_statistical_tests(ps_df, model_pairs=(("A", "B"),), n_boot=200, seed=42)
        self.assertEqual(r1.iloc[0]["N_Clusters"], 12)
        self.assertEqual(r1.iloc[0]["N_Series_Fold_Pairs"], 48)
        self.assertAlmostEqual(r1.iloc[0]["CI_95_Low"], r2.iloc[0]["CI_95_Low"], places=8)
        self.assertAlmostEqual(r1.iloc[0]["CI_95_High"], r2.iloc[0]["CI_95_High"], places=8)

        one_cluster = ps_df[ps_df["item_id"] == "I0"]
        r_empty = compute_paired_statistical_tests(one_cluster, model_pairs=(("A", "B"),), n_boot=50)
        self.assertTrue(r_empty.empty)

    def test_pi_segment_demand_level_and_fallback(self) -> None:
        rows = []
        for lvl, res_hi in [("Low", 0.5), ("High", 10.0)]:
            for i in range(40):
                rows.append(
                    {
                        "fold": 1,
                        "train_end_day": 10,
                        "d_num": 11 + (i % 7),
                        "id": f"{lvl}_{i % 4}",
                        "cat_id": "FOODS",
                        "demand_pattern": "Smooth",
                        "demand_level": lvl,
                        "pred_lgbm_tweedie": 2.0,
                        "sales": 2.0 + (res_hi if i % 2 == 0 else 0.0),
                    }
                )
        cal = pd.DataFrame(rows)
        _, lookup = calibrate_asymmetric_residual_quantiles(cal, "pred_lgbm_tweedie", nominal_level=0.90, min_obs=30)
        tgt = cal.iloc[[0, 40]].copy()
        tgt["fold"] = 3
        pi_df = apply_prediction_intervals(tgt, lookup, "pred_lgbm_tweedie")
        low_w = pi_df[pi_df["demand_level"] == "Low"]["pi_width"].iloc[0]
        high_w = pi_df[pi_df["demand_level"] == "High"]["pi_width"].iloc[0]
        self.assertGreater(high_w, low_w)

    def test_periodic_review_rs_vs_rop_and_pipeline_inventory_position(self) -> None:
        # Verify (R, S) periodic-review behavior:
        # - Day 0: on_hand = ceil(rop) = 6, order_up_to = 10 -> orders 4 (arrives day 5).
        # - Day 1: demand = 5 drops on_hand to 1 (below rop=6), but t=1 is NOT a review day (R=3),
        #   so NO order is placed on day 1.
        # - Day 3 (review day): on_hand=1, in_transit=4 -> inv_position=5 < 10 -> orders 5 (not 9!).
        inv_df = pd.DataFrame(
            [
                {
                    "id": "S_RS",
                    "cat_id": "FOODS",
                    "demand_pattern": "Smooth",
                    "demand_level": "Medium",
                    "reorder_point": 6.0,
                    "order_up_to_level": 10.0,
                }
            ]
        )
        val_df = pd.DataFrame(
            {
                "fold": [3] * 6,
                "id": ["S_RS"] * 6,
                "d_num": [1, 2, 3, 4, 5, 6],
                "sales": [0.0, 5.0, 0.0, 0.0, 0.0, 0.0],
            }
        )
        cfg = InventoryConfig(
            lead_time_days=5,
            review_period_days=3,
            holding_cost_per_unit_day=0.1,
            stockout_penalty_per_unit=1.0,
            fixed_order_cost=2.0,
        )
        sim_ps, _ = simulate_periodic_review_inventory(val_df, inv_df, target_fold=3, config=cfg)
        row = sim_ps.iloc[0]
        # Total orders: day 0 ordered 4, day 3 ordered 5 -> n_orders=2, total_replenishment_qty=9
        self.assertEqual(row["n_orders"], 2)
        self.assertAlmostEqual(row["total_replenishment_qty"], 9.0, places=5)
        self.assertAlmostEqual(row["total_ordering_cost"], 4.0, places=5)
        self.assertAlmostEqual(row["total_stockout_cost"], 0.0, places=5)


if __name__ == "__main__":
    unittest.main()
