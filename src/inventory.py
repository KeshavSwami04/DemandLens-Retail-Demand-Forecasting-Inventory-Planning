"""Simulated inventory replenishment policy built on 28-day demand forecasts."""

from dataclasses import dataclass
from statistics import NormalDist
import numpy as np
import pandas as pd

from src.preprocessing import TRAIN_END_DAY


@dataclass(frozen=True)
class InventoryConfig:
    """Configurable assumptions for the simulated replenishment policy."""

    lead_time_days: int = 7
    review_period_days: int = 7
    service_level: float = 0.95
    history_lookback_days: int = 90


def generate_inventory_recommendations(
    train_df: pd.DataFrame,
    val_forecasts_df: pd.DataFrame,
    forecast_col: str = "pred_lightgbm",
    config: InventoryConfig = InventoryConfig(),
) -> pd.DataFrame:
    """Translate 28-day demand forecasts into safety stock, reorder point, and order quantity.

    - Expected lead-time demand is computed by summing daily forecasts over the first
      `lead_time_days` of the forecast horizon.
    - Safety stock uses pre-validation daily demand standard deviation (`hist_std_daily`
      over the last `history_lookback_days` up to d_1885) as a simplified approximation
      for daily forecast error uncertainty, scaled by sqrt(lead_time_days) under an
      assumption of independent daily demand.
    - Recommended order quantity assumes zero starting on-hand inventory and zero open
      purchase orders because M5 does not contain inventory-on-hand or PO records. In a
      real system, net replenishment would be computed using Inventory Position
      (On-Hand + On-Order - Backorders).
    """
    z_score = float(NormalDist().inv_cdf(config.service_level))

    # Estimate daily demand std strictly from pre-validation history (no validation leakage)
    recent_hist = train_df[
        (train_df["d_num"] > TRAIN_END_DAY - config.history_lookback_days)
        & (train_df["d_num"] <= TRAIN_END_DAY)
    ]
    hist_stats = (
        recent_hist.groupby("id", observed=True)["sales"]
        .agg(hist_mean_daily="mean", hist_std_daily="std")
        .reset_index()
    )
    hist_stats["id"] = hist_stats["id"].astype(str)
    hist_stats["hist_std_daily"] = hist_stats["hist_std_daily"].fillna(0.0)

    ordered_fc = val_forecasts_df.sort_values(["id", "d_num"]).copy()
    group_cols = ["id", "item_id", "cat_id", "store_id", "demand_level", "demand_pattern"]

    # Summarize 28-day forecast and sum exact daily forecasts over lead time & review period
    fc_summary = (
        ordered_fc.groupby(group_cols, observed=True)[forecast_col]
        .agg(
            forecast_28d_total="sum",
            forecast_mean_daily="mean",
            horizon_days="count",
        )
        .reset_index()
    )

    lt_demand = (
        ordered_fc.groupby("id", observed=True)[forecast_col]
        .apply(lambda s: s.iloc[: config.lead_time_days].sum())
        .rename("expected_lead_time_demand")
        .reset_index()
    )

    rp_demand = (
        ordered_fc.groupby("id", observed=True)[forecast_col]
        .apply(lambda s: s.iloc[: config.review_period_days].sum())
        .rename("expected_review_period_demand")
        .reset_index()
    )

    fc_summary["id"] = fc_summary["id"].astype(str)
    lt_demand["id"] = lt_demand["id"].astype(str)
    rp_demand["id"] = rp_demand["id"].astype(str)

    inv = (
        fc_summary.merge(lt_demand, on="id", how="left")
        .merge(rp_demand, on="id", how="left")
        .merge(hist_stats, on="id", how="left")
    )

    inv["lead_time_days"] = config.lead_time_days
    inv["review_period_days"] = config.review_period_days
    inv["service_level"] = config.service_level
    inv["z_score"] = round(z_score, 4)

    # Simplified safety stock assuming independent daily demand errors over lead time
    inv["safety_stock"] = z_score * inv["hist_std_daily"] * np.sqrt(config.lead_time_days)
    inv["reorder_point"] = inv["expected_lead_time_demand"] + inv["safety_stock"]

    # Assumes zero starting on-hand inventory and zero open purchase orders
    cycle_demand = np.where(
        config.review_period_days <= inv["horizon_days"],
        inv["expected_review_period_demand"],
        inv["forecast_mean_daily"] * config.review_period_days,
    )
    inv["recommended_order_qty"] = np.ceil(cycle_demand + inv["safety_stock"]).astype(int)

    cols = [
        "id", "item_id", "cat_id", "store_id", "demand_level", "demand_pattern",
        "forecast_28d_total", "forecast_mean_daily", "hist_std_daily",
        "lead_time_days", "review_period_days", "service_level", "z_score",
        "expected_lead_time_demand", "safety_stock", "reorder_point", "recommended_order_qty",
    ]
    return inv[cols].sort_values(["cat_id", "store_id", "id"]).reset_index(drop=True)
