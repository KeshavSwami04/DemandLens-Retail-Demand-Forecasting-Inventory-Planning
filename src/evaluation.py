"""Evaluation metrics (WAPE, RMSE, active-period RMSSE, sampled dollar-weighted RMSSE) for DemandLens."""

from typing import Dict, List, Sequence, Tuple
# pyrefly: ignore[missing-import]
import numpy as np
import pandas as pd
# pyrefly: ignore[missing-import]
from scipy import stats
# pyrefly: ignore[missing-import]
from scipy import stats


def compute_series_rmsse_denominators(
    train_df: pd.DataFrame,
    id_col: str = "id",
    sales_col: str = "sales",
    day_col: str = "d_num",
) -> pd.Series:
    """Compute M5 RMSSE scaling denominator over each series' active-selling period.

    Consistent with M5 methodology, leading zero-sales observations before the first
    non-zero sale are excluded so the scaling denominator begins at the first non-zero sale.
    Series with fewer than 2 active observations or zero first-difference variance receive NaN.
    """
    ordered = train_df.sort_values([id_col, day_col])
    denoms: Dict[str, float] = {}

    for sid, grp in ordered.groupby(id_col, observed=True):
        y = grp[sales_col].to_numpy(dtype=np.float64)
        nz = np.flatnonzero(y > 0)
        if len(nz) == 0:
            denoms[str(sid)] = np.nan
            continue
        active_y = y[int(nz[0]) :]
        if len(active_y) < 2:
            denoms[str(sid)] = np.nan
            continue
        diffs_sq = np.diff(active_y) ** 2
        mean_diff_sq = float(np.mean(diffs_sq))
        denoms[str(sid)] = mean_diff_sq if mean_diff_sq > 0.0 else np.nan

    return pd.Series(denoms, dtype=np.float64)


def compute_pre_origin_dollar_weights(
    train_df: pd.DataFrame,
    train_end_day: int,
    lookback_days: int = 28,
) -> pd.Series:
    """Compute normalized dollar-sales weights over the 28 days preceding train_end_day."""
    window = train_df[
        (train_df["d_num"] >= train_end_day - lookback_days + 1)
        & (train_df["d_num"] <= train_end_day)
    ].copy()
    window["dollar_sales"] = window["sales"].astype(np.float64) * window["sell_price"].astype(np.float64)
    totals = window.groupby("id", observed=True)["dollar_sales"].sum()
    totals.index = totals.index.astype(str)
    total_sum = float(totals.sum())
    if total_sum > 0.0:
        return totals / total_sum
    return pd.Series(np.nan, index=totals.index, dtype=np.float64)


def compute_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    series_ids: np.ndarray,
    rmsse_denoms: pd.Series,
    dollar_weights: pd.Series = None,
) -> Dict[str, float]:
    """Compute WAPE, RMSE, mean per-series RMSSE, and sampled dollar-weighted RMSSE."""
    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.float64)

    total_actual = np.sum(np.abs(y_true))
    wape = float(np.sum(np.abs(y_true - y_pred)) / total_actual) if total_actual > 0 else np.nan
    mae = float(np.mean(np.abs(y_true - y_pred)))
    bias = float(np.mean(y_true - y_pred))
    rmse = float(np.sqrt(np.mean((y_true - y_pred) ** 2)))

    eval_df = pd.DataFrame({"id": pd.Series(series_ids).astype(str), "sq_err": (y_true - y_pred) ** 2})
    mse_by_series = eval_df.groupby("id", observed=True)["sq_err"].mean()
    aligned_denom = rmsse_denoms.reindex(mse_by_series.index)

    valid_mask = aligned_denom.notna() & (aligned_denom > 0)
    if valid_mask.any():
        rmsse_per_series = np.sqrt(mse_by_series[valid_mask] / aligned_denom[valid_mask])
        rmsse = float(rmsse_per_series.mean())
    else:
        rmsse_per_series = pd.Series(dtype=np.float64)
        rmsse = np.nan

    weighted_rmsse = np.nan
    if dollar_weights is not None and len(rmsse_per_series) > 0:
        w = dollar_weights.reindex(rmsse_per_series.index).fillna(0.0)
        w_sum = float(w.sum())
        if w_sum > 0.0:
            weighted_rmsse = float((rmsse_per_series * (w / w_sum)).sum())

    return {
        "WAPE": wape,
        "MAE": mae,
        "Bias": bias,
        "RMSE": rmse,
        "RMSSE": rmsse,
        "Sampled_Dollar_Weighted_RMSSE": weighted_rmsse,
        "n_valid_rmsse_series": int(valid_mask.sum()),
    }


def evaluate_rolling_backtest(
    full_df: pd.DataFrame,
    val_preds_df: pd.DataFrame,
    pred_cols: Dict[str, str],
) -> Dict[str, pd.DataFrame]:
    """Evaluate all models by fold, combined across folds, per series, and by segments."""
    fold_rows: List[dict] = []
    per_series_rows: List[dict] = []

    folds_meta = (
        val_preds_df[["fold", "train_end_day"]]
        .drop_duplicates()
        .sort_values("fold")
        .to_records(index=False)
    )

    fold_denoms: Dict[int, pd.Series] = {}
    fold_weights: Dict[int, pd.Series] = {}

    for fold_id, train_end_day in folds_meta:
        fold_id = int(fold_id)
        train_end_day = int(train_end_day)
        train_slice = full_df[full_df["d_num"] <= train_end_day]
        denoms = compute_series_rmsse_denominators(train_slice)
        weights = compute_pre_origin_dollar_weights(train_slice, train_end_day, lookback_days=28)
        fold_denoms[fold_id] = denoms
        fold_weights[fold_id] = weights

        f_df = val_preds_df[val_preds_df["fold"] == fold_id]
        for model_name, col in pred_cols.items():
            m = compute_metrics(
                f_df["sales"].to_numpy(),
                f_df[col].to_numpy(),
                f_df["id"].to_numpy(),
                denoms,
                weights,
            )
            fold_rows.append({"Fold": fold_id, "Train_End_Day": train_end_day, "Model": model_name, **m})

            # Per-series metrics for this fold
            grp_cols = ["id", "cat_id", "store_id", "demand_level", "demand_pattern"]
            if "item_id" in f_df.columns:
                grp_cols.insert(1, "item_id")
            s_eval = f_df.groupby(grp_cols, observed=True).apply(
                lambda g: pd.Series(
                    {
                        "actual_sum": float(g["sales"].sum()),
                        "pred_sum": float(g[col].sum()),
                        "abs_err_sum": float(np.abs(g["sales"] - g[col]).sum()),
                        "mse": float(np.mean((g["sales"] - g[col]) ** 2)),
                    }
                ),
                include_groups=False,
            ).reset_index()
            s_eval["Fold"] = fold_id
            s_eval["Model"] = model_name
            s_eval["denom"] = s_eval["id"].astype(str).map(denoms)
            s_eval["RMSSE"] = np.where(
                s_eval["denom"].notna() & (s_eval["denom"] > 0),
                np.sqrt(s_eval["mse"] / s_eval["denom"]),
                np.nan,
            )
            s_eval["dollar_weight"] = s_eval["id"].astype(str).map(weights).fillna(0.0)
            per_series_rows.append(s_eval)

    fold_df = pd.DataFrame(fold_rows)
    per_series_df = pd.concat(per_series_rows, ignore_index=True)

    # Combined metrics across all 3 folds (mean of fold-level RMSSE & weighted RMSSE; pooled WAPE & RMSE)
    combined_rows: List[dict] = []
    for model_name, col in pred_cols.items():
        y_true = val_preds_df["sales"].to_numpy(dtype=np.float64)
        y_pred = val_preds_df[col].to_numpy(dtype=np.float64)
        total_act = np.sum(np.abs(y_true))
        wape = float(np.sum(np.abs(y_true - y_pred)) / total_act) if total_act > 0 else np.nan
        mae = float(np.mean(np.abs(y_true - y_pred)))
        bias = float(np.mean(y_true - y_pred))
        rmse = float(np.sqrt(np.mean((y_true - y_pred) ** 2)))
        m_folds = fold_df[fold_df["Model"] == model_name]
        combined_rows.append(
            {
                "Model": model_name,
                "WAPE": wape,
                "MAE": mae,
                "Bias": bias,
                "RMSE": rmse,
                "RMSSE": float(m_folds["RMSSE"].mean()),
                "Sampled_Dollar_Weighted_RMSSE": float(m_folds["Sampled_Dollar_Weighted_RMSSE"].mean()),
                "Folds": len(m_folds),
            }
        )
    combined_df = pd.DataFrame(combined_rows)

    def _segment_table(seg_col: str) -> pd.DataFrame:
        rows: List[dict] = []
        for model_name, col in pred_cols.items():
            for seg_val, grp in val_preds_df.groupby(seg_col, observed=True):
                y_t = grp["sales"].to_numpy(dtype=np.float64)
                y_p = grp[col].to_numpy(dtype=np.float64)
                act = np.sum(np.abs(y_t))
                wape = float(np.sum(np.abs(y_t - y_p)) / act) if act > 0 else np.nan
                rmse = float(np.sqrt(np.mean((y_t - y_p) ** 2)))
                ps = per_series_df[
                    (per_series_df["Model"] == model_name)
                    & (per_series_df[seg_col].astype(str) == str(seg_val))
                ]
                rmsse = float(ps["RMSSE"].mean()) if ps["RMSSE"].notna().any() else np.nan
                rows.append(
                    {
                        "Model": model_name,
                        seg_col: str(seg_val),
                        "WAPE": wape,
                        "RMSE": rmse,
                        "RMSSE": rmsse,
                    }
                )
        return pd.DataFrame(rows)

    return {
        "by_fold": fold_df,
        "combined": combined_df,
        "per_series": per_series_df,
        "by_category": _segment_table("cat_id"),
        "by_store": _segment_table("store_id"),
        "by_demand_level": _segment_table("demand_level"),
        "by_pattern": _segment_table("demand_pattern"),
    }


def compute_fold_ranking_stability(fold_df: pd.DataFrame) -> pd.DataFrame:
    """Rank models within each fold (1=best) and summarize rank stability across folds."""
    ranked = fold_df.copy()
    for metric in ("WAPE", "RMSE", "RMSSE", "Sampled_Dollar_Weighted_RMSSE"):
        ranked[f"{metric}_rank"] = ranked.groupby("Fold")[metric].rank(method="min", ascending=True)

    summary_rows: List[dict] = []
    for model_name, grp in ranked.groupby("Model", sort=False):
        row = {"Model": model_name, "N_Folds": len(grp)}
        for metric in ("WAPE", "RMSE", "RMSSE", "Sampled_Dollar_Weighted_RMSSE"):
            r = grp[f"{metric}_rank"]
            row[f"{metric}_mean_rank"] = float(r.mean())
            row[f"{metric}_rank_std"] = float(r.std(ddof=1)) if len(r) > 1 else 0.0
        summary_rows.append(row)
    return pd.DataFrame(summary_rows).sort_values("Sampled_Dollar_Weighted_RMSSE_mean_rank").reset_index(drop=True)


def holm_bonferroni_adjust(p_values: Sequence[float]) -> np.ndarray:
    """Apply step-down Holm-Bonferroni multiple-comparison p-value adjustment."""
    p = np.asarray(p_values, dtype=np.float64)
    m = len(p)
    if m == 0:
        return p
    order = np.argsort(p)
    sorted_p = p[order]
    adj_sorted = np.minimum(1.0, np.maximum.accumulate((m - np.arange(m)) * sorted_p))
    adj = np.empty(m, dtype=np.float64)
    adj[order] = adj_sorted
    return adj


def compute_paired_statistical_tests(
    per_series_df: pd.DataFrame,
    model_pairs: Sequence[Tuple[str, str]] = (
        ("LightGBM (L2)", "Moving Average"),
        ("LightGBM (Tweedie)", "LightGBM (L2)"),
        ("LightGBM (Tweedie)", "Moving Average"),
        ("Croston SBA", "Croston"),
    ),
    cluster_col: str = "item_id",
    n_boot: int = 2000,
    seed: int = 42,
    alpha: float = 0.05,
) -> pd.DataFrame:
    """Run cluster-aware paired Wilcoxon tests and cluster-bootstrap CIs with Holm correction.

    Keeps comparisons paired within each (id, fold), then aggregates to `cluster_col`
    (item_id across stores) and resamples item clusters with replacement so cross-store
    and repeated-fold dependencies are respected.
    """
    ps = per_series_df.copy()
    ps["MAE"] = ps["abs_err_sum"] / 28.0
    if cluster_col not in ps.columns:
        ps[cluster_col] = ps["id"]

    rng = np.random.default_rng(seed)
    rows: List[dict] = []

    for metric in ("RMSSE", "MAE"):
        piv = ps.pivot(index=[cluster_col, "id", "Fold"], columns="Model", values=metric)
        for model_a, model_b in model_pairs:
            if model_a not in piv.columns or model_b not in piv.columns:
                continue
            pair = piv[[model_a, model_b]].dropna()
            if len(pair) < 2:
                continue

            pair_df = pd.DataFrame(
                {
                    "cluster": pair.index.get_level_values(0).astype(str),
                    "diff": (pair[model_a] - pair[model_b]).to_numpy(dtype=np.float64),
                }
            )
            cluster_stats = pair_df.groupby("cluster", sort=True)["diff"].agg(["sum", "count", "mean"])
            n_clusters = len(cluster_stats)
            if n_clusters < 2:
                continue

            c_means = cluster_stats["mean"].to_numpy(dtype=np.float64)
            c_sums = cluster_stats["sum"].to_numpy(dtype=np.float64)
            c_counts = cluster_stats["count"].to_numpy(dtype=np.float64)

            mean_diff = float(pair_df["diff"].mean())
            median_diff = float(np.median(c_means))
            std_c = float(np.std(c_means, ddof=1))
            cohens_dz = float(np.mean(c_means) / std_c) if std_c > 0 else 0.0

            if np.allclose(c_means, 0.0):
                p_val = 1.0
            else:
                _, p_val = stats.wilcoxon(c_means, alternative="two-sided", zero_method="wilcox")
                p_val = float(p_val)

            boot_means = np.empty(n_boot, dtype=np.float64)
            for b in range(n_boot):
                idx = rng.integers(0, n_clusters, size=n_clusters)
                total_cnt = np.sum(c_counts[idx])
                boot_means[b] = np.sum(c_sums[idx]) / total_cnt if total_cnt > 0 else 0.0
            ci_low, ci_high = np.quantile(boot_means, [0.025, 0.975])

            rows.append(
                {
                    "Metric": metric,
                    "Model_A": model_a,
                    "Model_B": model_b,
                    "N_Clusters": int(n_clusters),
                    "N_Series_Fold_Pairs": int(len(pair_df)),
                    "Mean_Diff_A_minus_B": mean_diff,
                    "Median_Cluster_Diff": median_diff,
                    "CI_95_Low": float(ci_low),
                    "CI_95_High": float(ci_high),
                    "Cohens_dz": cohens_dz,
                    "Wilcoxon_p_value": p_val,
                }
            )

    out_df = pd.DataFrame(rows)
    if not out_df.empty:
        out_df["Holm_Adjusted_p_value"] = holm_bonferroni_adjust(out_df["Wilcoxon_p_value"].to_numpy())
        out_df["Significant_Holm_05"] = out_df["Holm_Adjusted_p_value"] < alpha
    return out_df
