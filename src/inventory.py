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

    Uses pre-validation demand variability (last `history_lookback_days` up to d_1885)
    to estimate daily demand standard deviation without leaking validation actuals.
    Note: M5 does not contain actual on-hand inventory, supplier lead times, or stockouts;
    this module provides a transparent, simulated decision-support layer.
    """
    z_score = float(NormalDist().inv_cdf(config.service_level))

    # Estimate daily demand std strictly from pre-validation history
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

    # Summarize 28-day forecast per series
    fc_summary = (
        val_forecasts_df.groupby(
            ["id", "item_id", "cat_id", "store_id", "demand_level", "demand_pattern"],
            observed=True,
        )[forecast_col]
        .agg(
            forecast_28d_total="sum",
            forecast_mean_daily="mean",
        )
        .reset_index()
    )
    fc_summary["id"] = fc_summary["id"].astype(str)

    inv = fc_summary.merge(hist_stats, on="id", how="left")

    inv["lead_time_days"] = config.lead_time_days
    inv["review_period_days"] = config.review_period_days
    inv["service_level"] = config.service_level
    inv["z_score"] = round(z_score, 4)

    inv["expected_lead_time_demand"] = inv["forecast_mean_daily"] * config.lead_time_days
    inv["safety_stock"] = z_score * inv["hist_std_daily"] * np.sqrt(config.lead_time_days)
    inv["reorder_point"] = inv["expected_lead_time_demand"] + inv["safety_stock"]

    # Recommended replenishment quantity for a review cycle assuming zero starting on-hand
    inv["recommended_order_qty"] = np.ceil(
        inv["forecast_mean_daily"] * config.review_period_days + inv["safety_stock"]
    ).astype(int)

    cols = [
        "id", "item_id", "cat_id", "store_id", "demand_level", "demand_pattern",
        "forecast_28d_total", "forecast_mean_daily", "hist_std_daily",
        "lead_time_days", "review_period_days", "service_level", "z_score",
        "expected_lead_time_demand", "safety_stock", "reorder_point", "recommended_order_qty",
    ]
    return inv[cols].sort_values(["cat_id", "store_id", "id"]).reset_index(drop=True)
