"""Reproducible stratified subset selection and long-format preprocessing for DemandLens."""

from pathlib import Path
from typing import Optional, Tuple
import numpy as np
import pandas as pd

from src.data_loader import load_all_raw

TRAIN_END_DAY = 1885
VAL_START_DAY = 1886
VAL_END_DAY = 1913
SELECTION_LOOKBACK_START = 1521  # Last 365 days before validation (d_1521..d_1885)


def select_representative_series(
    sales_df: pd.DataFrame,
    calendar_df: pd.DataFrame,
    prices_df: pd.DataFrame,
    n_series: int = 150,
    seed: int = 42,
) -> pd.DataFrame:
    """Select a reproducible, stratified subset of product-store series using pre-validation data only.

    Stratifies across all 3 product categories (FOODS, HOBBIES, HOUSEHOLD) and 3 demand
    tertiles (Low, Medium, High) while ensuring representation across stores and demand patterns.
    """
    lookback_cols = [f"d_{i}" for i in range(SELECTION_LOOKBACK_START, TRAIN_END_DAY + 1)]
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

    # Require series to be active in the pre-validation year and have a known price at forecast origin
    origin_wk = int(calendar_df.loc[calendar_df["d_num"] == TRAIN_END_DAY, "wm_yr_wk"].iloc[0])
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

    # Assign demand level tertiles within each category (pre-validation only)
    eligible["demand_level"] = eligible.groupby("cat_id")["pre_val_mean_sales"].transform(
        lambda s: pd.qcut(s.rank(method="first"), q=3, labels=["Low", "Medium", "High"])
    )
    eligible["demand_pattern"] = np.where(
        eligible["pre_val_zero_rate"] >= 0.50, "Intermittent", "Smooth"
    )

    categories = sorted(eligible["cat_id"].unique())
    levels = ["Low", "Medium", "High"]
    n_strata = len(categories) * len(levels)
    per_stratum = n_series // n_strata
    remainder = n_series % n_strata

    rng = np.random.default_rng(seed)
    sampled_parts = []
    stratum_idx = 0
    for cat in categories:
        for lvl in levels:
            stratum = eligible[(eligible["cat_id"] == cat) & (eligible["demand_level"] == lvl)]
            take = per_stratum + (1 if stratum_idx < remainder else 0)
            take = min(take, len(stratum))
            chosen_idx = rng.choice(stratum.index.to_numpy(), size=take, replace=False)
            sampled_parts.append(stratum.loc[chosen_idx])
            stratum_idx += 1

    selected = pd.concat(sampled_parts, ignore_index=True)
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

    # Join sell_prices on (store_id, item_id, wm_yr_wk)
    prices_clean = prices_df.copy()
    prices_clean["store_id"] = prices_clean["store_id"].astype("string")
    long_df["store_id"] = long_df["store_id"].astype("string")

    long_df = long_df.merge(
        prices_clean,
        on=["store_id", "item_id", "wm_yr_wk"],
        how="left",
    )

    # Sort chronologically within each series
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

    # Attach pre-validation metadata (demand_level, demand_pattern)
    long_df = long_df.merge(
        selected_df[["id", "demand_level", "demand_pattern"]],
        on="id",
        how="left",
    )

    # State-specific SNAP indicator
    long_df["snap_active"] = np.where(
        long_df["state_id"] == "CA",
        long_df["snap_CA"],
        np.where(long_df["state_id"] == "TX", long_df["snap_TX"], long_df["snap_WI"]),
    ).astype("int8")

    # Compact dtypes
    for col in ("id", "item_id", "dept_id", "cat_id", "store_id", "state_id", "demand_level", "demand_pattern"):
        long_df[col] = long_df[col].astype("category")
    long_df["event_type_1"] = long_df["event_type_1"].fillna("None").astype("category")
    long_df["event_name_1"] = long_df["event_name_1"].fillna("None").astype("string")

    return long_df.sort_values(["id", "d_num"]).reset_index(drop=True)


def run_preprocessing(
    raw_dir: Optional[Path] = None,
    processed_dir: Optional[Path] = None,
    n_series: int = 150,
    seed: int = 42,
    force: bool = False,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Run full preprocessing and persist processed Parquet and metadata CSV."""
    root = Path(__file__).resolve().parent.parent
    out_dir = Path(processed_dir) if processed_dir is not None else root / "data" / "processed"
    out_dir.mkdir(parents=True, exist_ok=True)

    parquet_path = out_dir / "m5_subset.parquet"
    meta_path = out_dir / "selected_series.csv"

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


if __name__ == "__main__":
    df, meta = run_preprocessing(force=True)
    print(f"Processed dataset shape: {df.shape}")
    print(f"Selected series count: {meta['id'].nunique()}")
    print("Category distribution:\n", meta["cat_id"].value_counts())
    print("Store distribution:\n", meta["store_id"].value_counts())
    print("Demand level distribution:\n", meta["demand_level"].value_counts())
    print("Demand pattern distribution:\n", meta["demand_pattern"].value_counts())
