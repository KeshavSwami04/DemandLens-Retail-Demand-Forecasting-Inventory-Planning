"""Reproducible stratified subset selection and long-format preprocessing for DemandLens."""

from pathlib import Path
from typing import Optional, Tuple
# pyrefly: ignore[missing-import]
import numpy as np
import pandas as pd

from src.data_loader import load_all_raw

EARLIEST_ORIGIN_DAY = 1801  # Earliest rolling-origin fold cutoff (d_1801)
TRAIN_END_DAY = 1885
VAL_START_DAY = 1886
VAL_END_DAY = 1913
SELECTION_LOOKBACK_DAYS = 365  # d_1437..d_1801 (strictly before earliest origin)


def select_representative_series(
    sales_df: pd.DataFrame,
    calendar_df: pd.DataFrame,
    prices_df: pd.DataFrame,
    n_series: int = 1500,
    seed: int = 42,
    origin_day: int = EARLIEST_ORIGIN_DAY,
) -> pd.DataFrame:
    """Select a reproducible, stratified subset using pre-origin data only (<= origin_day).

    Stratifies across (cat_id, store_id, demand_level) while handling small or empty
    strata safely and guaranteeing zero selection leakage from any validation fold.
    """
    lookback_start = max(1, origin_day - SELECTION_LOOKBACK_DAYS + 1)
    lookback_cols = [f"d_{i}" for i in range(lookback_start, origin_day + 1)]
    recent_sales = sales_df[lookback_cols].to_numpy(dtype=np.float32)

    mean_sales = recent_sales.mean(axis=1)
    std_sales = recent_sales.std(axis=1)
    zero_rate = (recent_sales == 0).mean(axis=1)
    non_zero_days = (recent_sales > 0).sum(axis=1)

    meta = sales_df[["id", "item_id", "dept_id", "cat_id", "store_id", "state_id"]].copy()
    meta["pre_val_mean_sales"] = mean_sales
    meta["pre_val_std_sales"] = std_sales
    meta["pre_val_zero_rate"] = zero_rate
    meta["pre_val_non_zero_days"] = non_zero_days

    # Require series to be active before earliest origin and have a known price at origin_day
    origin_wk = int(calendar_df.loc[calendar_df["d_num"] == origin_day, "wm_yr_wk"].iloc[0])
    origin_prices = prices_df.loc[
        prices_df["wm_yr_wk"] == origin_wk, ["store_id", "item_id", "sell_price"]
    ].copy()
    origin_prices["store_id"] = origin_prices["store_id"].astype("string")
    meta["store_id_str"] = meta["store_id"].astype("string")

    meta = meta.merge(
        origin_prices,
        left_on=["store_id_str", "item_id"],
        right_on=["store_id", "item_id"],
        how="left",
        suffixes=("", "_p"),
    )
    meta = meta.drop(columns=[c for c in meta.columns if c.endswith("_p") or c == "store_id_str"])

    eligible = meta[(meta["pre_val_non_zero_days"] >= 14) & (meta["sell_price"].notna())].copy()
    if len(eligible) < n_series:
        raise ValueError(f"Requested {n_series} series, but only {len(eligible)} are eligible.")

    # Assign demand level tertiles within each category (strictly pre-origin)
    eligible["demand_level"] = eligible.groupby("cat_id")["pre_val_mean_sales"].transform(
        lambda s: pd.qcut(s.rank(method="first"), q=3, labels=["Low", "Medium", "High"])
    )
    eligible["demand_pattern"] = np.where(
        eligible["pre_val_zero_rate"] >= 0.50, "Intermittent", "Smooth"
    )

    # Stratify across (cat_id, store_id, demand_level)
    strata_groups = [
        (key, grp)
        for key, grp in eligible.groupby(["cat_id", "store_id", "demand_level"], observed=True)
        if len(grp) > 0
    ]
    n_strata = len(strata_groups)
    base_take = n_series // n_strata
    remainder = n_series % n_strata

    rng = np.random.default_rng(seed)
    sampled_indices = []
    shortfall = 0

    for idx, (_, grp) in enumerate(strata_groups):
        target = base_take + (1 if idx < remainder else 0)
        if len(grp) <= target:
            sampled_indices.extend(grp.index.tolist())
            shortfall += target - len(grp)
        else:
            chosen = rng.choice(grp.index.to_numpy(), size=target, replace=False)
            sampled_indices.extend(chosen.tolist())

    # Redistribute any shortfall from small strata deterministically across remaining eligible series
    if shortfall > 0:
        remaining = eligible.drop(index=sampled_indices)
        extra = rng.choice(remaining.index.to_numpy(), size=shortfall, replace=False)
        sampled_indices.extend(extra.tolist())

    selected = eligible.loc[sampled_indices].copy()
    selected = selected.sort_values(["cat_id", "demand_level", "store_id", "id"]).reset_index(drop=True)
    return selected


def build_long_dataset(
    sales_df: pd.DataFrame,
    calendar_df: pd.DataFrame,
    prices_df: pd.DataFrame,
    selected_df: pd.DataFrame,
) -> pd.DataFrame:
    """Melt selected series to long format and join calendar and sell_prices without leakage."""
    selected_ids = set(selected_df["id"].tolist())
    sub_sales = sales_df[sales_df["id"].isin(selected_ids)].copy()

    id_cols = ["id", "item_id", "dept_id", "cat_id", "store_id", "state_id"]
    day_cols = [f"d_{i}" for i in range(1, VAL_END_DAY + 1)]

    long_df = sub_sales[id_cols + day_cols].melt(
        id_vars=id_cols,
        value_vars=day_cols,
        var_name="d",
        value_name="sales",
    )
    long_df["sales"] = long_df["sales"].astype("float32")

    cal_cols = [
        "d", "d_num", "date", "wm_yr_wk", "weekday", "wday", "month", "year",
        "event_name_1", "event_type_1", "snap_CA", "snap_TX", "snap_WI",
    ]
    long_df = long_df.merge(calendar_df[cal_cols], on="d", how="left")

    prices_clean = prices_df.copy()
    prices_clean["store_id"] = prices_clean["store_id"].astype("string")
    long_df["store_id"] = long_df["store_id"].astype("string")

    long_df = long_df.merge(
        prices_clean,
        on=["store_id", "item_id", "wm_yr_wk"],
        how="left",
    )

    long_df = long_df.sort_values(["id", "d_num"]).reset_index(drop=True)

    # Drop pre-launch rows (before first available price week for that store-item)
    first_price_day = (
        long_df.loc[long_df["sell_price"].notna()]
        .groupby("id")["d_num"]
        .min()
        .rename("first_price_d_num")
    )
    long_df = long_df.merge(first_price_day, on="id", how="left")
    long_df = long_df[long_df["d_num"] >= long_df["first_price_d_num"]].drop(
        columns=["first_price_d_num"]
    )

    # Forward-fill any rare mid-series missing price causally within each series
    long_df["sell_price"] = long_df.groupby("id")["sell_price"].ffill()

    long_df = long_df.merge(
        selected_df[["id", "demand_level", "demand_pattern"]],
        on="id",
        how="left",
    )

    long_df["snap_active"] = np.where(
        long_df["state_id"] == "CA",
        long_df["snap_CA"],
        np.where(long_df["state_id"] == "TX", long_df["snap_TX"], long_df["snap_WI"]),
    ).astype("int8")

    for col in ("id", "item_id", "dept_id", "cat_id", "store_id", "state_id", "demand_level", "demand_pattern"):
        long_df[col] = long_df[col].astype("category")
    long_df["event_type_1"] = long_df["event_type_1"].fillna("None").astype("category")
    long_df["event_name_1"] = long_df["event_name_1"].fillna("None").astype("string")

    return long_df.sort_values(["id", "d_num"]).reset_index(drop=True)


def run_preprocessing(
    raw_dir: Optional[Path] = None,
    processed_dir: Optional[Path] = None,
    n_series: int = 1500,
    seed: int = 42,
    force: bool = False,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Run full preprocessing and persist sample-specific Parquet and metadata CSV."""
    root = Path(__file__).resolve().parent.parent
    out_dir = Path(processed_dir) if processed_dir is not None else root / "data" / "processed"
    out_dir.mkdir(parents=True, exist_ok=True)

    parquet_path = out_dir / f"m5_subset_{n_series}.parquet"
    meta_path = out_dir / f"selected_series_{n_series}.csv"

    if not force and parquet_path.is_file() and meta_path.is_file():
        return pd.read_parquet(parquet_path), pd.read_csv(meta_path)

    sales_df, calendar_df, prices_df = load_all_raw(raw_dir)
    selected_df = select_representative_series(
        sales_df, calendar_df, prices_df, n_series=n_series, seed=seed
    )
    long_df = build_long_dataset(sales_df, calendar_df, prices_df, selected_df)

    long_df.to_parquet(parquet_path, index=False)
    selected_df.to_csv(meta_path, index=False)
    return long_df, selected_df
