"""Empirical asymmetric prediction intervals calibrated from out-of-sample rolling folds."""

from typing import Dict, List, Sequence, Tuple
# pyrefly: ignore[missing-import]
import numpy as np
import pandas as pd

HORIZON_BINS = (0, 7, 14, 21, 28)
HORIZON_LABELS = ("Days 1-7", "Days 8-14", "Days 15-21", "Days 22-28")


def assign_horizon_bucket(df: pd.DataFrame) -> pd.Series:
    """Map forecast day offset (d_num - train_end_day) into 7-day horizon buckets."""
    horizon_step = df["d_num"] - df["train_end_day"]
    return pd.cut(
        horizon_step,
        bins=list(HORIZON_BINS),
        labels=list(HORIZON_LABELS),
        include_lowest=False,
    ).astype(str)


def calibrate_asymmetric_residual_quantiles(
    calibration_df: pd.DataFrame,
    forecast_col: str,
    nominal_level: float,
    min_obs: int = 30,
) -> Tuple[pd.DataFrame, Dict[tuple, Tuple[float, float, int]]]:
    """Calibrate asymmetric lower/upper residual quantiles strictly from prior folds.

    Uses hierarchical fallback incorporating demand_level, demand_pattern, cat_id, and horizon:
      1. (cat_id, demand_pattern, demand_level, horizon_bucket)
      2. (demand_pattern, demand_level, horizon_bucket)
      3. (cat_id, demand_pattern, horizon_bucket)
      4. (demand_level, horizon_bucket)
      5. (horizon_bucket,)
      6. Overall pooled residuals
    """
    alpha = 1.0 - nominal_level
    q_low = alpha / 2.0
    q_high = 1.0 - alpha / 2.0

    cal = calibration_df.copy()
    cal["horizon_bucket"] = assign_horizon_bucket(cal)
    cal["residual"] = cal["sales"].astype(np.float64) - cal[forecast_col].astype(np.float64)
    cal["cat_id"] = cal["cat_id"].astype(str)
    cal["demand_pattern"] = cal["demand_pattern"].astype(str)
    cal["demand_level"] = cal["demand_level"].astype(str)

    overall_res = cal["residual"].to_numpy()
    overall_pair = (
        float(np.quantile(overall_res, q_low)),
        float(np.quantile(overall_res, q_high)),
        int(len(overall_res)),
    )

    lookup: Dict[tuple, Tuple[float, float, int]] = {(): overall_pair}

    for key_cols in (
        ["horizon_bucket"],
        ["demand_level", "horizon_bucket"],
        ["cat_id", "demand_pattern", "horizon_bucket"],
        ["demand_pattern", "demand_level", "horizon_bucket"],
        ["cat_id", "demand_pattern", "demand_level", "horizon_bucket"],
    ):
        for keys, grp in cal.groupby(key_cols, observed=True):
            key_tuple = (keys,) if not isinstance(keys, tuple) else keys
            if len(grp) >= min_obs:
                res_arr = grp["residual"].to_numpy()
                lookup[key_tuple] = (
                    float(np.quantile(res_arr, q_low)),
                    float(np.quantile(res_arr, q_high)),
                    int(len(res_arr)),
                )

    return cal, lookup


def apply_prediction_intervals(
    target_df: pd.DataFrame,
    lookup: Dict[tuple, Tuple[float, float, int]],
    forecast_col: str,
) -> pd.DataFrame:
    """Apply calibrated asymmetric residual quantiles to target_df with non-negative bounds."""
    out = target_df.copy()
    out["horizon_bucket"] = assign_horizon_bucket(out)
    out["cat_id_str"] = out["cat_id"].astype(str)
    out["pattern_str"] = out["demand_pattern"].astype(str)
    out["level_str"] = out["demand_level"].astype(str)

    q_lows = np.empty(len(out), dtype=np.float64)
    q_highs = np.empty(len(out), dtype=np.float64)
    cal_n = np.empty(len(out), dtype=np.int64)

    for idx, (cat, pat, lvl, hb) in enumerate(
        zip(out["cat_id_str"], out["pattern_str"], out["level_str"], out["horizon_bucket"])
    ):
        pair = (
            lookup.get((cat, pat, lvl, hb))
            or lookup.get((pat, lvl, hb))
            or lookup.get((cat, pat, hb))
            or lookup.get((lvl, hb))
            or lookup.get((hb,))
            or lookup[()]
        )
        q_lows[idx], q_highs[idx], cal_n[idx] = pair

    preds = out[forecast_col].to_numpy(dtype=np.float64)
    lower = np.maximum(0.0, preds + q_lows)
    upper = np.maximum(lower, preds + q_highs)

    out["pi_lower"] = lower
    out["pi_upper"] = upper
    out["pi_width"] = upper - lower
    out["pi_cal_n"] = cal_n
    return out.drop(columns=["cat_id_str", "pattern_str", "level_str"])


def compute_interval_metrics(
    pi_df: pd.DataFrame,
    nominal_level: float,
) -> Dict[str, float]:
    """Compute empirical coverage, mean width, interval score, and calibration sample size."""
    alpha = 1.0 - nominal_level
    y = pi_df["sales"].to_numpy(dtype=np.float64)
    l = pi_df["pi_lower"].to_numpy(dtype=np.float64)
    u = pi_df["pi_upper"].to_numpy(dtype=np.float64)

    covered = (y >= l) & (y <= u)
    width = u - l
    below_pen = (2.0 / alpha) * np.maximum(0.0, l - y)
    above_pen = (2.0 / alpha) * np.maximum(0.0, y - u)
    interval_score = width + below_pen + above_pen

    return {
        "Empirical_Coverage": float(np.mean(covered)),
        "Mean_Interval_Width": float(np.mean(width)),
        "Mean_Interval_Score": float(np.mean(interval_score)),
        "Median_Cal_Sample_Size": int(np.median(pi_df["pi_cal_n"])),
        "N_Eval_Obs": int(len(pi_df)),
    }


def evaluate_prediction_intervals(
    val_preds_df: pd.DataFrame,
    forecast_models: Sequence[Tuple[str, str]] = (
        ("LightGBM (L2)", "pred_lgbm_l2"),
        ("LightGBM (Tweedie)", "pred_lgbm_tweedie"),
    ),
    nominal_levels: Sequence[float] = (0.80, 0.90, 0.95),
    target_fold: int = 3,
    min_obs: int = 30,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Evaluate empirical asymmetric prediction intervals on target_fold from prior folds."""
    cal_df = val_preds_df[val_preds_df["fold"] < target_fold]
    if cal_df.empty:
        raise ValueError(
            f"Prediction interval calibration requires at least one fold < target_fold ({target_fold})."
        )
    target_df = val_preds_df[val_preds_df["fold"] == target_fold].copy()

    overall_rows: List[dict] = []
    segment_rows: List[dict] = []
    horizon_rows: List[dict] = []

    for model_label, col in forecast_models:
        for level in nominal_levels:
            _, lookup = calibrate_asymmetric_residual_quantiles(
                cal_df, forecast_col=col, nominal_level=level, min_obs=min_obs
            )
            pi_df = apply_prediction_intervals(target_df, lookup, forecast_col=col)

            m_all = compute_interval_metrics(pi_df, nominal_level=level)
            overall_rows.append(
                {
                    "Model": model_label,
                    "Nominal_Level": level,
                    "Total_Cal_Obs": len(cal_df),
                    **m_all,
                }
            )

            for seg_col in ("cat_id", "demand_pattern", "demand_level"):
                for seg_val, grp in pi_df.groupby(seg_col, observed=True):
                    ms = compute_interval_metrics(grp, nominal_level=level)
                    segment_rows.append(
                        {
                            "Model": model_label,
                            "Nominal_Level": level,
                            "Segment_Type": seg_col,
                            "Segment_Value": str(seg_val),
                            **ms,
                        }
                    )

            for hb, grp in pi_df.groupby("horizon_bucket", observed=True):
                mh = compute_interval_metrics(grp, nominal_level=level)
                horizon_rows.append(
                    {
                        "Model": model_label,
                        "Nominal_Level": level,
                        "Horizon_Bucket": str(hb),
                        **mh,
                    }
                )

    return pd.DataFrame(overall_rows), pd.DataFrame(segment_rows), pd.DataFrame(horizon_rows)
