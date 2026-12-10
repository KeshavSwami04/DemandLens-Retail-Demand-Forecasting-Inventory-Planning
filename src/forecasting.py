"""Rolling-origin forecasting models: baselines, Croston/SBA, and global LightGBM (L2 & Tweedie)."""

import gc
from typing import Dict, List, Sequence, Tuple
# pyrefly: ignore[missing-import]
import lightgbm as lgb
# pyrefly: ignore[missing-import]
import numpy as np
import pandas as pd

from src.feature_engineering import (
    CATEGORICAL_FEATURES,
    FEATURE_COLUMNS,
    add_calendar_and_price_features,
    add_lag_and_rolling_features,
    compute_step_sales_features,
)

# (fold_id, train_end_day, val_start_day, val_end_day)
DEFAULT_FOLDS: Tuple[Tuple[int, int, int, int], ...] = (
    (1, 1801, 1802, 1829),
    (2, 1843, 1844, 1871),
    (3, 1885, 1886, 1913),
)

MODEL_PRED_COLS: Dict[str, str] = {
    "Seasonal Naive": "pred_seasonal_naive",
    "Moving Average": "pred_moving_avg",
    "Croston": "pred_croston",
    "Croston SBA": "pred_sba",
    "LightGBM (L2)": "pred_lgbm_l2",
    "LightGBM (Tweedie)": "pred_lgbm_tweedie",
}


def forecast_seasonal_naive(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    train_end_day: int,
) -> np.ndarray:
    """Repeat the last observed 7-day weekly pattern ending at train_end_day."""
    last_week = train_df[
        (train_df["d_num"] >= train_end_day - 6) & (train_df["d_num"] <= train_end_day)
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
    train_end_day: int,
    window: int = 28,
) -> np.ndarray:
    """Forecast using the trailing `window`-day historical average at train_end_day."""
    recent = train_df[
        (train_df["d_num"] >= train_end_day - window + 1)
        & (train_df["d_num"] <= train_end_day)
    ]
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


def croston_point_forecast(y: np.ndarray, alpha: float = 0.1, sba: bool = False) -> float:
    """Compute Croston or Syntetos-Boylan Approximation (SBA) expected daily demand.

    Handles all-zero series and zero-division safely.
    """
    arr = np.asarray(y, dtype=np.float64)
    nz_indices = np.flatnonzero(arr > 0)
    if len(nz_indices) == 0:
        return 0.0

    first_nz = int(nz_indices[0])
    a = float(arr[first_nz])
    p = 1.0
    q = 1.0

    for val in arr[first_nz + 1 :]:
        if val > 0:
            a = alpha * float(val) + (1.0 - alpha) * a
            p = alpha * q + (1.0 - alpha) * p
            q = 1.0
        else:
            q += 1.0

    if p <= 0.0:
        return 0.0

    rate = a / p
    if sba:
        rate *= 1.0 - alpha / 2.0
    return float(max(0.0, rate))


def forecast_croston_batch(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    alpha: float = 0.1,
    sba: bool = False,
) -> np.ndarray:
    """Compute constant-rate Croston or SBA forecasts for all series in val_df."""
    ordered = train_df.sort_values(["id", "d_num"])
    rates = {
        str(sid): croston_point_forecast(grp["sales"].to_numpy(), alpha=alpha, sba=sba)
        for sid, grp in ordered.groupby("id", observed=True)
    }
    return val_df["id"].astype(str).map(rates).fillna(0.0).to_numpy(dtype=np.float32)


def _recursive_forecast_lgbm(
    model: lgb.LGBMRegressor,
    val_raw: pd.DataFrame,
    initial_history: np.ndarray,
    series_ids: List[str],
    id_to_pos: Dict[str, int],
    cat_dtypes: Dict[str, object],
    val_start_day: int,
    val_end_day: int,
    pred_col_name: str,
) -> pd.DataFrame:
    """Run fixed-origin recursive 28-day forecasting without touching validation actuals."""
    history_matrix = initial_history.copy()
    step_cols = list(compute_step_sales_features(history_matrix).columns)
    static_and_known_cols = [c for c in FEATURE_COLUMNS if c not in step_cols]

    step_predictions: List[pd.DataFrame] = []
    for day in range(val_start_day, val_end_day + 1):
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
        history_matrix = np.column_stack([history_matrix, y_hat])

        step_predictions.append(
            pd.DataFrame(
                {
                    "id": day_slice["id"].astype(str).to_numpy(),
                    "d_num": np.int16(day),
                    pred_col_name: y_hat,
                }
            )
        )

    return pd.concat(step_predictions, ignore_index=True)


def run_single_fold(
    df_feat: pd.DataFrame,
    fold_id: int,
    train_end_day: int,
    val_start_day: int,
    val_end_day: int,
    seed: int = 42,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Train all models strictly on <= train_end_day and forecast val_start_day..val_end_day."""
    train_raw = df_feat[df_feat["d_num"] <= train_end_day].copy()
    val_raw = df_feat[
        (df_feat["d_num"] >= val_start_day) & (df_feat["d_num"] <= val_end_day)
    ].copy()

    train_feat = add_lag_and_rolling_features(train_raw)
    train_model_df = train_feat.dropna(subset=["lag_28", "rolling_mean_28"]).copy()

    cat_dtypes = {col: train_model_df[col].dtype for col in CATEGORICAL_FEATURES}
    for col, dtype in cat_dtypes.items():
        val_raw[col] = val_raw[col].astype(dtype)

    X_train = train_model_df[FEATURE_COLUMNS]
    y_train = train_model_df["sales"].to_numpy(dtype=np.float32)

    base_params = dict(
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

    lgb_l2 = lgb.LGBMRegressor(objective="regression", **base_params)
    lgb_l2.fit(X_train, y_train, categorical_feature=CATEGORICAL_FEATURES)

    lgb_tweedie = lgb.LGBMRegressor(
        objective="tweedie", tweedie_variance_power=1.5, **base_params
    )
    lgb_tweedie.fit(X_train, y_train, categorical_feature=CATEGORICAL_FEATURES)

    # Free large training matrix before recursive rollout
    del train_feat, train_model_df, X_train, y_train
    gc.collect()

    series_ids: List[str] = sorted(val_raw["id"].astype(str).unique().tolist())
    id_to_pos = {sid: idx for idx, sid in enumerate(series_ids)}

    hist_window = train_raw[
        (train_raw["d_num"] >= train_end_day - 27) & (train_raw["d_num"] <= train_end_day)
    ].copy()
    hist_pivot = (
        hist_window.pivot(index="id", columns="d_num", values="sales")
        .reindex(series_ids)
        .fillna(0.0)
    )
    initial_history = hist_pivot.to_numpy(dtype=np.float32)

    preds_l2 = _recursive_forecast_lgbm(
        lgb_l2, val_raw, initial_history, series_ids, id_to_pos,
        cat_dtypes, val_start_day, val_end_day, "pred_lgbm_l2",
    )
    preds_tw = _recursive_forecast_lgbm(
        lgb_tweedie, val_raw, initial_history, series_ids, id_to_pos,
        cat_dtypes, val_start_day, val_end_day, "pred_lgbm_tweedie",
    )

    val_out = val_raw[
        [
            "id", "item_id", "dept_id", "cat_id", "store_id", "state_id",
            "d", "d_num", "date", "wday", "sell_price", "demand_level", "demand_pattern", "sales",
        ]
    ].copy()
    val_out["id"] = val_out["id"].astype(str)
    val_out["fold"] = np.int8(fold_id)
    val_out["train_end_day"] = np.int16(train_end_day)

    val_out = val_out.merge(preds_l2, on=["id", "d_num"], how="left")
    val_out = val_out.merge(preds_tw, on=["id", "d_num"], how="left")
    val_out["pred_seasonal_naive"] = forecast_seasonal_naive(train_raw, val_out, train_end_day)
    val_out["pred_moving_avg"] = forecast_moving_average(train_raw, val_out, train_end_day, window=28)
    val_out["pred_croston"] = forecast_croston_batch(train_raw, val_out, alpha=0.1, sba=False)
    val_out["pred_sba"] = forecast_croston_batch(train_raw, val_out, alpha=0.1, sba=True)

    imp_df = pd.DataFrame(
        {
            "fold": fold_id,
            "feature": FEATURE_COLUMNS,
            "gain_l2": lgb_l2.booster_.feature_importance(importance_type="gain"),
            "gain_tweedie": lgb_tweedie.booster_.feature_importance(importance_type="gain"),
        }
    ).sort_values("gain_l2", ascending=False).reset_index(drop=True)

    return val_out, imp_df


def run_rolling_origin_backtest(
    full_df: pd.DataFrame,
    folds: Sequence[Tuple[int, int, int, int]] = DEFAULT_FOLDS,
    seed: int = 42,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Run independent fixed-origin 28-day forecasts across multiple rolling-origin folds."""
    df_feat = add_calendar_and_price_features(full_df)
    fold_preds: List[pd.DataFrame] = []
    fold_imps: List[pd.DataFrame] = []

    for fold_id, train_end_day, val_start_day, val_end_day in folds:
        print(f"  Fold {fold_id}: train <= d_{train_end_day}, forecast d_{val_start_day}..d_{val_end_day}")
        val_out, imp_df = run_single_fold(
            df_feat, fold_id, train_end_day, val_start_day, val_end_day, seed=seed
        )
        fold_preds.append(val_out)
        fold_imps.append(imp_df)
        gc.collect()

    return pd.concat(fold_preds, ignore_index=True), pd.concat(fold_imps, ignore_index=True)
