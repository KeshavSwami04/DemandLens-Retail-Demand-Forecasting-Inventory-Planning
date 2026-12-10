"""Out-of-sample forecast-error-calibrated inventory policy and periodic-review simulation."""

from dataclasses import dataclass
from statistics import NormalDist
from typing import Dict, List, Sequence, Tuple
# pyrefly: ignore[missing-import]
import numpy as np
import pandas as pd


@dataclass(frozen=True)
class InventoryConfig:
    """Configurable assumptions for the periodic-review replenishment policy."""

    lead_time_days: int = 7
    review_period_days: int = 7
    service_level: float = 0.95
    safety_stock_method: str = "empirical"  # "empirical" or "normal"


def estimate_oos_lead_time_error_stats(
    calibration_df: pd.DataFrame,
    forecast_col: str,
    lead_time_days: int = 7,
    service_level: float = 0.95,
    min_segment_obs: int = 5,
) -> Tuple[pd.DataFrame, float, float]:
    """Estimate lead-time cumulative forecast error stats from out-of-sample rolling folds.

    Computes e_LT = sum_{t=1..L} (actual_t - pred_t) per series and fold, then pools
    within (cat_id, demand_pattern) segments (with fallback to overall pooled stats).
    Returns:
        seg_stats: DataFrame with lt_error_std and lt_error_quantile per segment.
        pooled_std: Overall pooled std of e_LT.
        pooled_quantile: Overall pooled empirical quantile of e_LT at `service_level`.
    """
    ordered = calibration_df.sort_values(["fold", "id", "d_num"])
    lt_rows: List[dict] = []
    for (fold_id, sid), grp in ordered.groupby(["fold", "id"], observed=True):
        head = grp.iloc[:lead_time_days]
        lt_err = float((head["sales"] - head[forecast_col]).sum())
        lt_rows.append(
            {
                "fold": int(fold_id),
                "id": str(sid),
                "cat_id": str(head["cat_id"].iloc[0]),
                "demand_pattern": str(head["demand_pattern"].iloc[0]),
                "lt_error": lt_err,
            }
        )

    err_df = pd.DataFrame(lt_rows)
    pooled_std = float(err_df["lt_error"].std(ddof=1)) if len(err_df) > 1 else 0.0
    pooled_quantile = float(np.quantile(err_df["lt_error"], service_level)) if len(err_df) > 0 else 0.0

    seg_stats = (
        err_df.groupby(["cat_id", "demand_pattern"], observed=True)["lt_error"]
        .agg(
            n_obs="count",
            lt_error_std="std",
            lt_error_quantile=lambda s: float(np.quantile(s, service_level)),
        )
        .reset_index()
    )
    seg_stats["lt_error_std"] = np.where(
        (seg_stats["n_obs"] >= min_segment_obs) & seg_stats["lt_error_std"].notna(),
        seg_stats["lt_error_std"],
        pooled_std,
    )
    seg_stats["lt_error_quantile"] = np.where(
        (seg_stats["n_obs"] >= min_segment_obs) & seg_stats["lt_error_quantile"].notna(),
        seg_stats["lt_error_quantile"],
        pooled_quantile,
    )
    return seg_stats, pooled_std, pooled_quantile


def generate_inventory_recommendations(
    val_preds_df: pd.DataFrame,
    forecast_col: str = "pred_lgbm_tweedie",
    target_fold: int = 3,
    config: InventoryConfig = InventoryConfig(),
) -> pd.DataFrame:
    """Build replenishment recommendations calibrated strictly from prior out-of-sample folds.

    - Requires at least one calibration fold (< target_fold); target-fold actuals are never
      used to calibrate safety stock.
    - Supports two safety_stock_method options:
      1. "empirical": max(0.0, quantile_{service_level}(e_LT)) per (cat_id, demand_pattern).
      2. "normal": max(0.0, z_{service_level} * std(e_LT)) per (cat_id, demand_pattern).
    - Expected lead-time demand sums daily forecasts for the first `lead_time_days` (L).
    - Order-up-to target sums daily forecasts for the first (L + R) days plus safety stock.
    - Recommended order quantity assumes zero starting on-hand and zero open POs.
    """
    if config.safety_stock_method not in ("empirical", "normal"):
        raise ValueError(f"Unsupported safety_stock_method: {config.safety_stock_method}")

    cal_df = val_preds_df[val_preds_df["fold"] < target_fold]
    if cal_df.empty:
        raise ValueError(
            f"Calibration requires at least one out-of-sample fold < target_fold ({target_fold})."
        )

    z_score = float(NormalDist().inv_cdf(config.service_level))
    seg_err_df, pooled_std, pooled_quantile = estimate_oos_lead_time_error_stats(
        cal_df,
        forecast_col=forecast_col,
        lead_time_days=config.lead_time_days,
        service_level=config.service_level,
    )

    target_df = val_preds_df[val_preds_df["fold"] == target_fold].sort_values(["id", "d_num"]).copy()
    group_cols = ["id", "item_id", "cat_id", "store_id", "demand_level", "demand_pattern"]

    fc_summary = (
        target_df.groupby(group_cols, observed=True)[forecast_col]
        .agg(forecast_28d_total="sum", forecast_mean_daily="mean", horizon_days="count")
        .reset_index()
    )

    lt_demand = (
        target_df.groupby("id", observed=True)[forecast_col]
        .apply(lambda s: float(s.iloc[: config.lead_time_days].sum()))
        .rename("expected_lead_time_demand")
        .reset_index()
    )

    protection_days = config.lead_time_days + config.review_period_days
    prot_demand = (
        target_df.groupby("id", observed=True)[forecast_col]
        .apply(lambda s: float(s.iloc[:protection_days].sum()))
        .rename("expected_protection_demand")
        .reset_index()
    )

    for df_part in (fc_summary, lt_demand, prot_demand):
        df_part["id"] = df_part["id"].astype(str)
    fc_summary["cat_id"] = fc_summary["cat_id"].astype(str)
    fc_summary["demand_pattern"] = fc_summary["demand_pattern"].astype(str)

    inv = (
        fc_summary.merge(lt_demand, on="id", how="left")
        .merge(prot_demand, on="id", how="left")
        .merge(
            seg_err_df[["cat_id", "demand_pattern", "lt_error_std", "lt_error_quantile"]],
            on=["cat_id", "demand_pattern"],
            how="left",
        )
    )
    inv["lt_error_std"] = inv["lt_error_std"].fillna(pooled_std)
    inv["lt_error_quantile"] = inv["lt_error_quantile"].fillna(pooled_quantile)

    inv["lead_time_days"] = config.lead_time_days
    inv["review_period_days"] = config.review_period_days
    inv["service_level"] = config.service_level
    inv["safety_stock_method"] = config.safety_stock_method
    inv["z_score"] = round(z_score, 4)

    if config.safety_stock_method == "empirical":
        inv["safety_stock"] = np.maximum(0.0, inv["lt_error_quantile"])
    else:
        inv["safety_stock"] = np.maximum(0.0, z_score * inv["lt_error_std"])

    inv["reorder_point"] = inv["expected_lead_time_demand"] + inv["safety_stock"]

    protection_horizon_demand = np.where(
        protection_days <= inv["horizon_days"],
        inv["expected_protection_demand"],
        inv["forecast_mean_daily"] * protection_days,
    )
    inv["order_up_to_level"] = protection_horizon_demand + inv["safety_stock"]
    inv["recommended_order_qty"] = np.ceil(inv["order_up_to_level"]).astype(int)

    cols = [
        "id", "item_id", "cat_id", "store_id", "demand_level", "demand_pattern",
        "forecast_28d_total", "forecast_mean_daily", "lt_error_std", "lt_error_quantile",
        "lead_time_days", "review_period_days", "service_level", "safety_stock_method",
        "z_score", "expected_lead_time_demand", "safety_stock", "reorder_point",
        "order_up_to_level", "recommended_order_qty",
    ]
    return inv[cols].sort_values(["cat_id", "store_id", "id"]).reset_index(drop=True)


def simulate_periodic_review_inventory(
    val_preds_df: pd.DataFrame,
    inv_df: pd.DataFrame,
    target_fold: int = 3,
    config: InventoryConfig = InventoryConfig(),
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Simulate a periodic-review (R, S) lost-sales inventory policy over target_fold.

    Assumptions:
    - Initial on-hand inventory at day 0 equals ceil(reorder_point).
    - Every `review_period_days` (day 0, R, 2R, ...), if inventory_position < order_up_to_level,
      an order of ceil(order_up_to_level - inventory_position) is placed and arrives at day + L.
    - Unmet daily demand is treated as lost sales (on-hand floored at 0).
    """
    target_df = val_preds_df[val_preds_df["fold"] == target_fold].sort_values(["id", "d_num"]).copy()
    target_df["id"] = target_df["id"].astype(str)
    inv_lookup = inv_df.set_index("id")

    sim_rows: List[dict] = []
    for sid, grp in target_df.groupby("id", observed=True):
        sid = str(sid)
        policy = inv_lookup.loc[sid]
        rop = float(policy["reorder_point"])
        order_up_to = float(policy["order_up_to_level"])

        demand_seq = grp["sales"].to_numpy(dtype=np.float64)
        n_days = len(demand_seq)

        on_hand = float(np.ceil(rop))
        arrivals: Dict[int, float] = {}
        on_hand_history = np.zeros(n_days, dtype=np.float64)
        unmet_units = 0.0
        stockout_days = 0
        total_replenished = 0.0

        for t in range(n_days):
            if t in arrivals:
                on_hand += arrivals.pop(t)

            if t % config.review_period_days == 0:
                in_transit = sum(arrivals.values())
                inv_position = on_hand + in_transit
                if inv_position < order_up_to:
                    order_qty = float(np.ceil(order_up_to - inv_position))
                    arrival_day = t + config.lead_time_days
                    arrivals[arrival_day] = arrivals.get(arrival_day, 0.0) + order_qty
                    total_replenished += order_qty

            demand = float(demand_seq[t])
            if demand > on_hand:
                unmet_units += demand - on_hand
                stockout_days += 1
                on_hand = 0.0
            else:
                on_hand -= demand

            on_hand_history[t] = on_hand

        total_demand = float(demand_seq.sum())
        fill_rate = 1.0 - (unmet_units / total_demand) if total_demand > 0 else 1.0
        stockout_rate = stockout_days / n_days if n_days > 0 else 0.0

        sim_rows.append(
            {
                "id": sid,
                "cat_id": str(policy["cat_id"]),
                "demand_pattern": str(policy["demand_pattern"]),
                "demand_level": str(policy["demand_level"]),
                "total_actual_demand": total_demand,
                "avg_on_hand_inventory": float(on_hand_history.mean()),
                "unmet_demand_units": unmet_units,
                "total_replenishment_qty": total_replenished,
                "stockout_days": stockout_days,
                "stockout_rate": stockout_rate,
                "fill_rate": fill_rate,
                "cycle_service_level": 1.0 - stockout_rate,
            }
        )

    sim_per_series = pd.DataFrame(sim_rows)
    overall_summary = pd.DataFrame(
        [
            {
                "Segment": "Overall",
                "n_series": len(sim_per_series),
                "stockout_rate": float(sim_per_series["stockout_rate"].mean()),
                "avg_on_hand_inventory": float(sim_per_series["avg_on_hand_inventory"].mean()),
                "total_unmet_demand_units": float(sim_per_series["unmet_demand_units"].sum()),
                "total_replenishment_qty": float(sim_per_series["total_replenishment_qty"].sum()),
                "mean_fill_rate": float(sim_per_series["fill_rate"].mean()),
                "mean_cycle_service_level": float(sim_per_series["cycle_service_level"].mean()),
            }
        ]
    )
    by_pattern = (
        sim_per_series.groupby("demand_pattern", observed=True)
        .agg(
            n_series=("id", "count"),
            stockout_rate=("stockout_rate", "mean"),
            avg_on_hand_inventory=("avg_on_hand_inventory", "mean"),
            total_unmet_demand_units=("unmet_demand_units", "sum"),
            total_replenishment_qty=("total_replenishment_qty", "sum"),
            mean_fill_rate=("fill_rate", "mean"),
            mean_cycle_service_level=("cycle_service_level", "mean"),
        )
        .reset_index()
        .rename(columns={"demand_pattern": "Segment"})
    )
    sim_summary = pd.concat([overall_summary, by_pattern], ignore_index=True)
    return sim_per_series, sim_summary


def run_inventory_policy_comparison(
    val_preds_df: pd.DataFrame,
    forecast_models: Sequence[Tuple[str, str]] = (
        ("LightGBM (L2)", "pred_lgbm_l2"),
        ("LightGBM (Tweedie)", "pred_lgbm_tweedie"),
    ),
    safety_methods: Sequence[str] = ("normal", "empirical"),
    service_levels: Sequence[float] = (0.90, 0.95, 0.98),
    target_fold: int = 3,
    lead_time_days: int = 7,
    review_period_days: int = 7,
) -> pd.DataFrame:
    """Compare simulated inventory outcomes across models, safety-stock methods, and service levels."""
    rows: List[dict] = []
    for model_label, col in forecast_models:
        for method in safety_methods:
            for sl in service_levels:
                cfg = InventoryConfig(
                    lead_time_days=lead_time_days,
                    review_period_days=review_period_days,
                    service_level=sl,
                    safety_stock_method=method,
                )
                inv_df = generate_inventory_recommendations(
                    val_preds_df=val_preds_df,
                    forecast_col=col,
                    target_fold=target_fold,
                    config=cfg,
                )
                _, sim_sum = simulate_periodic_review_inventory(
                    val_preds_df=val_preds_df,
                    inv_df=inv_df,
                    target_fold=target_fold,
                    config=cfg,
                )
                overall = sim_sum[sim_sum["Segment"] == "Overall"].iloc[0]
                rows.append(
                    {
                        "Forecast_Model": model_label,
                        "Safety_Stock_Method": method,
                        "Service_Level": sl,
                        "Mean_Safety_Stock": float(inv_df["safety_stock"].mean()),
                        "Stockout_Rate": float(overall["stockout_rate"]),
                        "Mean_Fill_Rate": float(overall["mean_fill_rate"]),
                        "Total_Unmet_Demand": float(overall["total_unmet_demand_units"]),
                        "Avg_On_Hand_Inventory": float(overall["avg_on_hand_inventory"]),
                        "Total_Replenishment_Qty": float(overall["total_replenishment_qty"]),
                    }
                )
    return pd.DataFrame(rows)
