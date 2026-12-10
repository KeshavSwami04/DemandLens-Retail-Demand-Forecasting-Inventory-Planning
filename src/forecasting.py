"""Baseline and LightGBM global forecasting models with fixed-origin 28-day evaluation."""

from typing import Dict, List, Tuple
import lightgbm as lgb
import numpy as np
import pandas as pd

from src.feature_engineering import (
    CATEGORICAL_FEATURES,
    FEATURE_COLUMNS,
    add_calendar_and_price_features,
    add_lag_and_rolling_features,
    compute_step_sales_features,
)
from src.preprocessing import TRAIN_END_DAY, VAL_END_DAY, VAL_START_DAY


def forecast_seasonal_naive(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
) -> np.ndarray:
    """Repeat the last observed 7-day weekly pattern (d_1879..d_1885) across d_1886..d_1913."""
    last_week = train_df[
        (train_df["d_num"] >= TRAIN_END_DAY - 6) & (train_df["d_num"] <= TRAIN_END_DAY)
    ][["id", "wday", "sales"]].copy()
    last_week["id"] = last_week["id"].astype(str)
    last_week = last_week.rename(columns={"sales": "pred_seasonal_naive"})

    val_keys = val_df[["id", "wday"]].copy()
    val_keys["id"] = val_keys["id"].astype(str)
    merged = val_keys.merge(last_week, on=["id", "wday"], how="left")
    return merged["pred_seasonal_naive"].fillna(0.0).to_numpy(dtype=np.float32)


def forecast_moving_average(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    window: int = 28,
) -> np.ndarray:
    """Forecast using the trailing 28-day historical average at forecast origin d_1885."""
    recent = train_df[train_df["d_num"] >= TRAIN_END_DAY - window + 1]
    ma_by_series = (
        recent.groupby("id", observed=True)["sales"]
        .mean()
        .rename("pred_moving_avg")
        .reset_index()
    )
    ma_by_series["id"] = ma_by_series["id"].astype(str)
    val_keys = val_df[["id"]].copy()
    val_keys["id"] = val_keys["id"].astype(str)
    merged = val_keys.merge(ma_by_series, on="id", how="left")
    return merged["pred_moving_avg"].fillna(0.0).to_numpy(dtype=np.float32)


def train_and_forecast_lightgbm(
    full_df: pd.DataFrame,
    seed: int = 42,
) -> Tuple[pd.DataFrame, lgb.LGBMRegressor, pd.DataFrame]:
    """Train a global LightGBM model on d_1..d_1885 and recursively forecast d_1886..d_1913.

    Returns:
        val_preds_df: Validation DataFrame with actuals and all model predictions.
        model: Fitted LGBMRegressor instance.
        importance_df: Feature importance DataFrame sorted by gain.
    """
    df_feat = add_calendar_and_price_features(full_df)

    train_raw = df_feat[df_feat["d_num"] <= TRAIN_END_DAY].copy()
    val_raw = df_feat[
        (df_feat["d_num"] >= VAL_START_DAY) & (df_feat["d_num"] <= VAL_END_DAY)
    ].copy()

    # Compute lag & rolling features strictly inside the training set
    train_feat = add_lag_and_rolling_features(train_raw)
    train_model_df = train_feat.dropna(subset=["lag_28", "rolling_mean_28"]).copy()

    # Ensure consistent category vocabularies between train and validation
    cat_dtypes = {col: train_model_df[col].dtype for col in CATEGORICAL_FEATURES}
    for col, dtype in cat_dtypes.items():
        val_raw[col] = val_raw[col].astype(dtype)

    X_train = train_model_df[FEATURE_COLUMNS]
    y_train = train_model_df["sales"].to_numpy(dtype=np.float32)

    model = lgb.LGBMRegressor(
        objective="regression",
        n_estimators=400,
        learning_rate=0.05,
        num_leaves=31,
        min_child_samples=50,
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=0.8,
        random_state=seed,
        n_jobs=-1,
        verbose=-1,
    )
    model.fit(X_train, y_train, categorical_feature=CATEGORICAL_FEATURES)

    # Prepare fixed-origin recursive 28-day forecast
    series_ids: List[str] = sorted(val_raw["id"].astype(str).unique().tolist())
    id_to_pos = {sid: idx for idx, sid in enumerate(series_ids)}

    hist_window = train_raw[
        (train_raw["d_num"] >= TRAIN_END_DAY - 27) & (train_raw["d_num"] <= TRAIN_END_DAY)
    ].copy()
    hist_pivot = (
        hist_window.pivot(index="id", columns="d_num", values="sales")
        .reindex(series_ids)
        .fillna(0.0)
    )
    history_matrix = hist_pivot.to_numpy(dtype=np.float32)

    static_and_known_cols = [
        c for c in FEATURE_COLUMNS if c not in compute_step_sales_features(history_matrix).columns
    ]

    step_predictions: List[pd.DataFrame] = []
    for day in range(VAL_START_DAY, VAL_END_DAY + 1):
        day_slice = val_raw[val_raw["d_num"] == day].copy()
        day_slice["_pos"] = day_slice["id"].astype(str).map(id_to_pos)
        day_slice = day_slice.sort_values("_pos").reset_index(drop=True)

        step_sales_feats = compute_step_sales_features(history_matrix)
        X_step = pd.concat(
            [day_slice[static_and_known_cols].reset_index(drop=True), step_sales_feats],
            axis=1,
        )[FEATURE_COLUMNS]

        for col, dtype in cat_dtypes.items():
            X_step[col] = X_step[col].astype(dtype)

        y_hat = np.clip(model.predict(X_step), 0.0, None).astype(np.float32)

        # Append day's predictions to history so day+1 uses them as lag/rolling inputs
        history_matrix = np.column_stack([history_matrix, y_hat])

        step_predictions.append(
            pd.DataFrame(
                {
                    "id": day_slice["id"].astype(str).to_numpy(),
                    "d_num": np.int16(day),
                    "pred_lightgbm": y_hat,
                }
            )
        )

    lgb_preds = pd.concat(step_predictions, ignore_index=True)

    # Assemble unified validation predictions table
    val_out = val_raw[
        [
            "id", "item_id", "dept_id", "cat_id", "store_id", "state_id",
            "d", "d_num", "date", "wday", "sell_price", "demand_level", "demand_pattern", "sales",
        ]
    ].copy()
    val_out["id"] = val_out["id"].astype(str)
    val_out = val_out.merge(lgb_preds, on=["id", "d_num"], how="left")
    val_out["pred_seasonal_naive"] = forecast_seasonal_naive(train_raw, val_out)
    val_out["pred_moving_avg"] = forecast_moving_average(train_raw, val_out, window=28)

    importance_df = pd.DataFrame(
        {
            "feature": FEATURE_COLUMNS,
            "importance_gain": model.booster_.feature_importance(importance_type="gain"),
            "importance_split": model.booster_.feature_importance(importance_type="split"),
        }
    ).sort_values("importance_gain", ascending=False).reset_index(drop=True)

    return val_out, model, importance_df
