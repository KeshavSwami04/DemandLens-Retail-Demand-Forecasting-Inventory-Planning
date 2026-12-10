"""Leakage-free feature engineering for DemandLens."""

from typing import List
# pyrefly: ignore[missing-import]
import numpy as np
import pandas as pd

LAG_DAYS = (1, 7, 14, 28)
ROLLING_MEAN_WINDOWS = (7, 14, 28)
ROLLING_STD_WINDOWS = (7, 28)

CATEGORICAL_FEATURES = [
    "item_id",
    "dept_id",
    "cat_id",
    "store_id",
    "state_id",
    "event_type_1",
]

NUMERIC_FEATURES = [
    "lag_1",
    "lag_7",
    "lag_14",
    "lag_28",
    "rolling_mean_7",
    "rolling_mean_14",
    "rolling_mean_28",
    "rolling_std_7",
    "rolling_std_28",
    "wday",
    "month",
    "year",
    "is_weekend",
    "has_event",
    "snap_active",
    "sell_price",
    "price_change_1w",
    "price_rel_hist",
]

FEATURE_COLUMNS: List[str] = CATEGORICAL_FEATURES + NUMERIC_FEATURES


def add_calendar_and_price_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add strictly causal calendar and price features."""
    out = df.sort_values(["id", "d_num"]).copy()

    # Calendar features
    out["is_weekend"] = out["weekday"].isin(["Saturday", "Sunday"]).astype("int8")
    out["has_event"] = (out["event_name_1"].astype("string") != "None").astype("int8")

    # Price features: causal lag and causal expanding historical mean
    price_lag_7 = out.groupby("id", observed=True)["sell_price"].shift(7)
    out["price_change_1w"] = np.where(
        price_lag_7.notna() & (price_lag_7 > 0),
        (out["sell_price"] - price_lag_7) / price_lag_7,
        0.0,
    ).astype("float32")

    hist_price_mean = (
        out.groupby("id", observed=True)["sell_price"]
        .transform(lambda s: s.expanding(min_periods=1).mean())
    )
    out["price_rel_hist"] = np.where(
        hist_price_mean > 0,
        out["sell_price"] / hist_price_mean,
        1.0,
    ).astype("float32")

    for col in CATEGORICAL_FEATURES:
        out[col] = out[col].astype("category")

    return out


def add_lag_and_rolling_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add strictly historical lag and shifted rolling features for training rows.

    Note: Must ONLY be called on observed history (e.g. d_num <= fold_train_end_day);
    during 28-day validation, lags and rolling features are computed recursively
    step-by-step from observed + predicted history.
    """
    out = df.sort_values(["id", "d_num"]).copy()
    grouped = out.groupby("id", observed=True)["sales"]

    for lag in LAG_DAYS:
        out[f"lag_{lag}"] = grouped.shift(lag).astype("float32")

    out["_shifted_sales"] = grouped.shift(1)
    shifted_grp = out.groupby("id", observed=True)["_shifted_sales"]

    for w in ROLLING_MEAN_WINDOWS:
        out[f"rolling_mean_{w}"] = (
            shifted_grp.rolling(w, min_periods=w)
            .mean()
            .reset_index(level=0, drop=True)
            .astype("float32")
        )

    for w in ROLLING_STD_WINDOWS:
        out[f"rolling_std_{w}"] = (
            shifted_grp.rolling(w, min_periods=w)
            .std()
            .reset_index(level=0, drop=True)
            .fillna(0.0)
            .astype("float32")
        )

    out = out.drop(columns=["_shifted_sales"])
    return out


def compute_step_sales_features(history_matrix: np.ndarray) -> pd.DataFrame:
    """Compute lag and rolling features for the next day from a (n_series, T) history array.

    history_matrix[:, -1] is day (t - 1), so target day t never enters its own predictors.
    """
    if history_matrix.shape[1] < 28:
        raise ValueError(f"Need at least 28 days of history, got {history_matrix.shape[1]}")

    data = {
        "lag_1": history_matrix[:, -1],
        "lag_7": history_matrix[:, -7],
        "lag_14": history_matrix[:, -14],
        "lag_28": history_matrix[:, -28],
        "rolling_mean_7": history_matrix[:, -7:].mean(axis=1),
        "rolling_mean_14": history_matrix[:, -14:].mean(axis=1),
        "rolling_mean_28": history_matrix[:, -28:].mean(axis=1),
        "rolling_std_7": history_matrix[:, -7:].std(axis=1, ddof=1),
        "rolling_std_28": history_matrix[:, -28:].std(axis=1, ddof=1),
    }
    return pd.DataFrame(data).astype("float32")
