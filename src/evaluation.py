"""Evaluation metrics (WAPE, RMSE, RMSSE) and segmented error analysis for DemandLens."""

from typing import Dict, List, Tuple
import numpy as np
import pandas as pd


def compute_series_rmsse_denominators(
    train_df: pd.DataFrame,
    id_col: str = "id",
    sales_col: str = "sales",
    day_col: str = "d_num",
) -> pd.Series:
    """Compute the M5 RMSSE scaling denominator for each series over its active training history.

    Denominator_i = (1 / (T_i - 1)) * sum_{t=2}^{T_i} (y_{i,t} - y_{i,t-1})^2
    """
    ordered = train_df.sort_values([id_col, day_col])
    diffs_sq = ordered.groupby(id_col, observed=True)[sales_col].diff().pow(2)
    denom = diffs_sq.groupby(ordered[id_col], observed=True).mean()
    denom.index = denom.index.astype(str)
    return denom


def compute_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    series_ids: np.ndarray,
    rmsse_denoms: pd.Series,
) -> Dict[str, float]:
    """Compute aggregate WAPE, RMSE, and mean per-series RMSSE with safe zero handling."""
    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.float64)

    total_actual = np.sum(np.abs(y_true))
    wape = float(np.sum(np.abs(y_true - y_pred)) / total_actual) if total_actual > 0 else np.nan
    rmse = float(np.sqrt(np.mean((y_true - y_pred) ** 2)))

    eval_df = pd.DataFrame({"id": pd.Series(series_ids).astype(str), "sq_err": (y_true - y_pred) ** 2})
    mse_by_series = eval_df.groupby("id", observed=True)["sq_err"].mean()
    aligned_denom = rmsse_denoms.reindex(mse_by_series.index)

    valid_mask = aligned_denom.notna() & (aligned_denom > 0)
    if valid_mask.any():
        rmsse_per_series = np.sqrt(mse_by_series[valid_mask] / aligned_denom[valid_mask])
        rmsse = float(rmsse_per_series.mean())
    else:
        rmsse = np.nan

    return {
        "WAPE": wape,
        "RMSE": rmse,
        "RMSSE": rmsse,
        "n_valid_rmsse_series": int(valid_mask.sum()),
    }


def evaluate_models(
    val_df: pd.DataFrame,
    pred_cols: Dict[str, str],
    rmsse_denoms: pd.Series,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Evaluate all models overall and segmented by category, demand level, and demand pattern."""
    overall_rows: List[dict] = []
    cat_rows: List[dict] = []
    lvl_rows: List[dict] = []
    pat_rows: List[dict] = []

    for model_name, col in pred_cols.items():
        m = compute_metrics(
            val_df["sales"].to_numpy(),
            val_df[col].to_numpy(),
            val_df["id"].to_numpy(),
            rmsse_denoms,
        )
        overall_rows.append({"Model": model_name, **m})

        for cat, grp in val_df.groupby("cat_id", observed=True):
            mc = compute_metrics(
                grp["sales"].to_numpy(),
                grp[col].to_numpy(),
                grp["id"].to_numpy(),
                rmsse_denoms,
            )
            cat_rows.append({"Model": model_name, "cat_id": str(cat), **mc})

        for lvl, grp in val_df.groupby("demand_level", observed=True):
            ml = compute_metrics(
                grp["sales"].to_numpy(),
                grp[col].to_numpy(),
                grp["id"].to_numpy(),
                rmsse_denoms,
            )
            lvl_rows.append({"Model": model_name, "demand_level": str(lvl), **ml})

        for pat, grp in val_df.groupby("demand_pattern", observed=True):
            mp = compute_metrics(
                grp["sales"].to_numpy(),
                grp[col].to_numpy(),
                grp["id"].to_numpy(),
                rmsse_denoms,
            )
            pat_rows.append({"Model": model_name, "demand_pattern": str(pat), **mp})

    return (
        pd.DataFrame(overall_rows),
        pd.DataFrame(cat_rows),
        pd.DataFrame(lvl_rows),
        pd.DataFrame(pat_rows),
    )
