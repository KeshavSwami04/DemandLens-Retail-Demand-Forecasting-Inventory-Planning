# DemandLens — Retail Demand Forecasting & Inventory Planning

DemandLens is a retail demand forecasting and inventory replenishment project built on the Walmart M5 Forecasting dataset. It evaluates six forecasting approaches—two simple baselines (`Seasonal Naive`, `Moving Average`), two intermittent-demand estimators (`Croston`, `Croston SBA`), and two global gradient-boosted models (`LightGBM L2`, `LightGBM Tweedie`)—across a **3-fold rolling-origin backtest** on **1,500 stratified product-store series**, and calibrates a periodic-review inventory simulation using out-of-sample lead-time forecast errors.

---

## 1. Problem Statement

A retailer must forecast daily unit demand over a 28-day horizon across thousands of heterogeneous SKUs—ranging from fast-moving food staples to slow-moving, zero-inflated hobby and household items—and translate those forecasts into replenishment decisions:
- **Underforecasting** increases stockout risk and unmet demand.
- **Overforecasting** ties up working capital and increases holding and spoilage costs.

The project investigates:
1. How global machine learning models (`LightGBM` with L2 vs. Tweedie objectives) compare against simple baselines and intermittent-demand methods (`Croston`, `SBA`) under strict rolling-origin recursive evaluation.
2. Which segments (`Smooth` vs. `Intermittent`, `Low`/`Medium`/`High` demand, categories, stores) favor which forecasting method.
3. How out-of-sample lead-time forecast errors can be used to calibrate safety stock and simulate a periodic-review replenishment policy.

---

## 2. Dataset and Limitations

The raw Walmart M5 CSV files live in `m5-forecasting-accuracy/` (kept unmodified and excluded from git via `.gitignore`):
- `sales_train_validation.csv` (30,490 product-store series, `d_1` to `d_1913`)
- `sales_train_evaluation.csv` (`d_1` to `d_1941`)
- `calendar.csv` (dates, day-of-week, holidays/events, state-level SNAP indicators)
- `sell_prices.csv` (weekly store-item selling prices)
- `sample_submission.csv`

### Stratified 1,500-Series Subset
To balance statistical breadth with local CPU/memory constraints (2.70 GB available RAM), `src/preprocessing.py` selects **1,500 series** (`--n-series 1500`, `seed=42`) using **only pre-origin data up to `d_1801`** (the earliest rolling-origin cutoff, `d_1437`–`d_1801` lookback, plus known `sell_price` at `d_1801`):
- **Categories**: `FOODS` (510), `HOBBIES` (510), `HOUSEHOLD` (480)
- **Stores**: Exactly `150` series per store across all 10 stores (`CA_1`–`CA_4`, `TX_1`–`TX_3`, `WI_1`–`WI_3`)
- **Demand levels** (within-category tertiles): `Low` (500), `Medium` (500), `High` (500)
- **Demand patterns**: `Intermittent` (1,087 series with >=50% zero-sales days), `Smooth` (413 series)

Pre-launch rows prior to each SKU's first available `sell_price` week are removed, producing **2,283,880** long-format observations in `data/processed/m5_subset_1500.parquet`. A 150-series quick-test option (`--n-series 150`) is preserved.

**Dataset limitations**: M5 does not contain stock-on-hand, stockout/lost-sales flags, supplier lead times, purchase orders, or promotion display indicators. Observed zero sales may therefore confound zero demand with out-of-stock periods.

---

## 3. Technical Architecture

```text
DemandLens/
├── data/processed/            # m5_subset_1500.parquet, selected_series_1500.csv
├── m5-forecasting-accuracy/   # Unchanged raw M5 CSVs (gitignored)
├── src/
│   ├── data_loader.py         # Raw file verification and memory-efficient loading
│   ├── preprocessing.py       # Pre-origin stratified sampling & Parquet export
│   ├── feature_engineering.py # Causal lags, shifted rolling stats, calendar & price features
│   ├── forecasting.py         # 6 models + 3-fold rolling-origin recursive backtesting
│   ├── evaluation.py          # WAPE, MAE, Bias, RMSE, RMSSE, fold stability & paired tests
│   ├── inventory.py           # OOS error calibration, newsvendor optimization & simulation
│   ├── uncertainty.py         # Empirical asymmetric prediction intervals & interval score
│   └── visualization.py       # 6 focused analytical plots
├── tests/
│   └── test_demandlens.py     # Unit tests (leakage, Croston/SBA, RMSSE, inventory)
├── results/                   # Fold, combined, per-series, segment, and inventory CSVs
├── figures/                   # Generated PNG plots
├── main.py                    # Configurable CLI entry point
├── requirements.txt
├── README.md
└── INTERVIEW_NOTES.md
```

---

## 4. Feature Engineering

All features in `src/feature_engineering.py` are strictly causal:
- **Lag features**: `lag_1`, `lag_7`, `lag_14`, `lag_28`.
- **Shifted rolling statistics**: `rolling_mean_7`, `rolling_mean_14`, `rolling_mean_28`, `rolling_std_7`, `rolling_std_28`, computed on `sales.shift(1)` so the target day never enters its own predictors.
- **Calendar features**: `wday`, `month`, `year`, `is_weekend`, `has_event`, `event_type_1`, and state-matched `snap_active`.
- **Price features**: `sell_price`, `price_change_1w`, and `price_rel_hist` (`sell_price` divided by the series' causal expanding historical mean price).
- **Static identifiers**: `item_id`, `dept_id`, `cat_id`, `store_id`, `state_id`.

*Note on interpretation*: Relationships learned between `snap_active`, `sell_price`, and sales—as well as tree split-gain importances—reflect predictive associations in observational data rather than established causal effects or measured price elasticity.

---

## 5. Forecasting Methods

1. **Seasonal Naive**: Repeats the last observed 7-day weekly pattern ending at the fold's forecast origin.
2. **Moving Average**: Trailing 28-day mean at the fold's forecast origin, projected flat over 28 days.
3. **Croston**: Classic Croston's intermittent-demand estimator (`alpha=0.1`) separating non-zero demand size and inter-demand interval, with safe handling for all-zero series.
4. **Croston SBA**: Syntetos–Boylan Approximation applying the `(1 - alpha / 2)` bias correction to Croston's rate.
5. **LightGBM (L2)**: Global `LGBMRegressor(objective="regression", n_estimators=400, learning_rate=0.05, num_leaves=31, min_child_samples=50, subsample=0.8, colsample_bytree=0.8, random_state=42)`.
6. **LightGBM (Tweedie)**: Global `LGBMRegressor(objective="tweedie", tweedie_variance_power=1.5)` with identical features and hyperparameters for a controlled comparison.

---

## 6. Rolling-Origin Validation Design

Rather than a single 28-day split, `src/forecasting.py` runs **three independent 28-day rolling-origin folds**:

| Fold | Training ends | Forecast window |
|---:|---|---|
| 1 | `d_1801` | `d_1802`–`d_1829` |
| 2 | `d_1843` | `d_1844`–`d_1871` |
| 3 | `d_1885` | `d_1886`–`d_1913` |

For every fold:
- Training features are rebuilt strictly from observations `<= train_end_day`.
- Both LightGBM models use **fixed-origin recursive forecasting**: each day `t` is predicted, clipped at `0.0`, appended to the series' history, and used to recompute lags and rolling statistics for `t+1`. Actual validation sales are never used as inputs.

---

## 7. Evaluation Metrics

- **WAPE**: `sum(|y - y_hat|) / sum(|y|)`. Volume-weighted, scale-free, and safe for zero observations.
- **RMSE**: `sqrt(mean((y - y_hat)^2))`. Penalizes large errors quadratically.
- **Active-Period RMSSE**: For each series, leading zeros before the first non-zero sale in the training fold are excluded, and validation MSE is scaled by the training-period mean squared first differences. Series with undefined/zero denominators are explicitly excluded (`NaN`) rather than replaced with arbitrary constants.
- **Combined 3-Fold Aggregation**: `WAPE` and `RMSE` in `results/metrics_combined.csv` are computed over the pooled validation observations across all 3 folds (`1,500 × 3 × 28 = 126,000` rows), while `RMSSE` and `Sampled_Dollar_Weighted_RMSSE` are the unweighted mean of the 3 fold-level values.
- **Sampled Product-Store Dollar-Weighted RMSSE**: Weights each series' RMSSE by its dollar sales (`sales * sell_price`) over the 28 days preceding each fold's origin. Because this experiment evaluates 1,500 bottom-level series rather than all 30,490 series across all 12 M5 hierarchy levels, this is reported explicitly as **Sampled Dollar-Weighted RMSSE** and **not** official M5 WRMSSE.

---

## 8. Results (1,500 Series, 3-Fold Rolling-Origin)

### Combined 3-Fold Performance (`results/v2_1500/metrics_combined.csv`)

| Model | WAPE | MAE | Bias | RMSE | RMSSE | Sampled Dollar-Weighted RMSSE |
|---|---:|---:|---:|---:|---:|---:|
| Seasonal Naive | 0.9499 | 1.0809 | +0.0086 | 2.4308 | 0.9247 | 1.0985 |
| Moving Average | **0.7994** | **0.9096** | +0.0201 | 1.9099 | **0.6974** | 0.8266 |
| Croston | 0.8785 | 0.9997 | -0.0912 | 2.0276 | 0.7262 | 0.8351 |
| Croston SBA | 0.8637 | 0.9828 | -0.0297 | 2.0055 | 0.7225 | 0.8286 |
| LightGBM (L2) | 0.8394 | 0.9551 | -0.1212 | **1.8162** | 0.7229 | **0.7971** |
| LightGBM (Tweedie) | 0.8514 | 0.9688 | -0.1697 | 1.8483 | 0.7154 | 0.8013 |

### Statistical Comparison & Fold Ranking Stability (`results/v2_1500/statistical_comparisons.csv`, `results/v2_1500/fold_ranking_stability.csv`)
To respect cross-store item dependence and repeated-fold correlation, pairwise comparisons are kept paired within each `(id, fold)` (`4,500` pairs) and aggregated/resampled by **`item_id` cluster (`N = 1,188` clusters)** using a paired cluster bootstrap (`n_boot=2000`), paired Wilcoxon signed-rank tests, Cohen's $d_z$, and **Holm–Bonferroni** multiple-comparison adjustment:
- `LightGBM (Tweedie)` vs. `LightGBM (L2)` (RMSSE): mean difference `-0.0075` (`95% CI [-0.0124, -0.0028]`, $d_z = -0.093$, Holm $p = 1.14 \times 10^{-4}$, significant, small effect size).
- `LightGBM (Tweedie)` vs. `LightGBM (L2)` (MAE): mean difference `+0.0137` (`95% CI [0.0036, 0.0260]`, $d_z = +0.080$, Holm $p = 0.2627$, **not significant** after cluster-level testing).
- `Croston SBA` vs. `Croston` (RMSSE): mean difference `-0.0037` (`95% CI [-0.0043, -0.0032]`, $d_z = -0.424$, Holm $p = 7.39 \times 10^{-58}$, significant).
- `LightGBM (L2)` vs. `Moving Average` (unweighted RMSSE): mean difference `+0.0256` (`95% CI [0.0209, 0.0306]`, $d_z = +0.298$, Holm $p = 3.50 \times 10^{-12}$, significant)—confirming Moving Average's unweighted advantage across sparse SKUs, even though LightGBM (L2) achieves the best combined `RMSE` (`1.8162`, mean fold rank `1.33`) and `Sampled Dollar-Weighted RMSSE` (`0.7971`, mean fold rank `1.33`). (*Note*: Aggregating to `item_id` cluster means for the Wilcoxon test gives equal weight to single-store and multi-store items, whereas the cluster bootstrap weights by series-fold pairs.)

### Empirical Asymmetric Prediction Intervals (`results/v2_1500/prediction_intervals_*.csv`)
Asymmetric lower/upper residual quantiles (`r = y - y_hat`) are calibrated strictly on **Folds 1–2 (`84,000` observations)** with hierarchical fallback `(cat_id, demand_pattern, demand_level, horizon_bucket) -> (demand_pattern, demand_level, horizon_bucket) -> (cat_id, demand_pattern, horizon_bucket) -> (demand_level, horizon_bucket) -> (horizon_bucket) -> overall`, clamped to non-negative bounds, and evaluated on **Fold 3 (`42,000` observations)**:

| Model | Nominal | Empirical Coverage | Mean Width | Interval Score | Median Cal Size |
|---|---:|---:|---:|---:|---:|
| LightGBM (L2) | 80% | 77.88% | 2.209 | 4.434 | 2,226 |
| LightGBM (L2) | 90% | 88.54% | 3.147 | 5.684 | 2,226 |
| LightGBM (L2) | 95% | 94.12% | 4.116 | 7.065 | 2,226 |
| LightGBM (Tweedie) | 80% | 77.72% | 2.249 | 4.450 | 2,226 |
| LightGBM (Tweedie) | 90% | 88.69% | 3.191 | 5.673 | 2,226 |
| LightGBM (Tweedie) | 95% | 94.26% | 4.157 | 7.076 | 2,226 |

Adding `demand_level` to the calibration hierarchy substantially improves segment calibration (90% Tweedie): `High`-demand coverage improves from `81.46%` (score `12.56`) to **`89.74%`** (score **`10.83`**), while `Low`-demand intervals tighten from width `1.84` (`96.84%`) to **`1.36`** (`87.54%`). These remain empirically calibrated intervals without formal conformal guarantees due to temporal dependence and limited calibration folds.

### Segment-Level Findings
- **Smooth vs. Intermittent (`results/v2_1500/metrics_by_pattern.csv`)**:
  - On **Smooth** series (413 series), **LightGBM (L2)** achieves the best performance across all three metrics (WAPE `0.6461`, RMSE `2.9249`, RMSSE `0.7088`), beating Moving Average (`0.6476` / `3.1234` / `0.7176`) and Seasonal Naive (`0.8058` / `3.9293` / `0.9515`).
  - On **Intermittent** series (1,087 series, 72.5% of sample), **Moving Average** achieves the lowest WAPE (`1.0994`) and RMSSE (`0.6897`), while **LightGBM (L2)** has the lowest RMSE (`1.1408`) and **LightGBM (Tweedie)** improves over L2 on both WAPE (`1.2058` vs `1.2214`) and RMSSE (`0.7104` vs `0.7283`).
- **Low vs. High Demand (`results/v2_1500/metrics_by_demand_level.csv`)**:
  - **Low-demand**: `Moving Average` leads on WAPE (`1.3719`) and RMSSE (`0.6533`); `LightGBM (Tweedie)` leads on RMSE (`0.6163`) and beats `LightGBM (L2)` on all three metrics.
  - **High-demand**: `LightGBM (L2)` leads on RMSE (`2.9196`) and RMSSE (`0.7214`), closely matching `Moving Average` on WAPE (`0.6780` vs `0.6732`).
- **Croston vs. SBA**: `Croston SBA` beats classic `Croston` across every metric and segment, confirming its theoretical bias reduction on intermittent series.

![Combined Model Comparison](figures/v2_1500/05_combined_model_comparison.png)
![Model Performance Across Folds](figures/v2_1500/02_model_performance_across_folds.png)
![Intermittent vs Smooth Comparison](figures/v2_1500/03_intermittent_vs_smooth_comparison.png)

---

## 9. Inventory Policy and Simulation (`src/inventory.py`)

`src/inventory.py` implements a **periodic-review $(R, S)$ order-up-to policy** (not a continuous-review $(s, Q)$ reorder-point policy):
- Every `review_period_days` (`R = 7`), inventory position (`on_hand + in_transit`) is compared against `order_up_to_level` (`S`). If below `S`, an order of `ceil(S - inventory_position)` is placed and arrives after `lead_time_days` (`L = 7`).
- `reorder_point` (`s`, calibrated over `L`) is a separately calculated **reference / lead-time risk threshold** used only to initialize day-0 starting inventory (`on_hand = ceil(reorder_point)`); it is not an active continuous-review trigger during the simulation.
- Safety stock is calibrated strictly from **out-of-sample cumulative forecast errors** in prior folds (`Folds 1–2`), pooled by `(cat_id, demand_pattern)` with hierarchical fallback within the **exact same horizon** (never substituting `L` for `L + R` or touching target-fold actuals):
  - **Lead-Time Safety Stock (`L = 7` days)**: Calibrated on `e_L = sum_{t=1..L} (actual_t - pred_t)` -> `Reorder Point = Expected Lead-Time Demand + Lead-Time Safety Stock`.
  - **Protection-Period Safety Stock (`L + R = 14` days)**: Calibrated separately on `e_{L+R} = sum_{t=1..L+R} (actual_t - pred_t)` -> `Order-Up-To Target = Expected Protection-Period Demand + Protection-Period Safety Stock`.
- **Simplified Newsvendor Cost Model**: `cf = c_u / (c_u + c_o)` where `c_u = stockout_penalty_per_unit` and `c_o = holding_cost_per_unit_day * review_period_days` (approximating holding exposure over one review cycle), applied to the **`L + R` protection-period** error distribution `e_{L+R}` for `order_up_to_level`. Fixed ordering cost `K` is kept separate from this unit-level marginal critical fractile and accrued once per positive replenishment order in simulation.

### Corrected Fold 3 Policy Comparison (`results/v2_1500/inventory_cost_sensitivity.csv`, Baseline `h=\$0.02/day`, `c_u=\$1.00`, `K=\$2.00`, `cf=0.8772`)
Assumptions: `L = 7`, `R = 7`, initial on-hand = `ceil(Reorder Point)`, lost-sales treatment for unmet demand. All results are **simulated** historical-demand outcomes.

| Forecast Model | Policy | Mean LT SS (`L`) | Mean Prot SS (`L+R`) | Avg On-Hand | Fill Rate | Total Simulated Cost |
|---|---|---:|---:|---:|---:|---:|
| LightGBM (L2) | Fixed SL 95% (Empirical) | 5.84 | 8.69 | 13.89 | 98.52% | \$23,505.28 |
| LightGBM (L2) | Newsvendor Cost-Based | 3.22 | 4.64 | 10.39 | 96.39% | \$21,758.38 |
| LightGBM (Tweedie) | Fixed SL 95% (Empirical) | 5.55 | 9.10 | 14.20 | 98.64% | \$23,945.22 |
| LightGBM (Tweedie) | Newsvendor Cost-Based | 3.15 | 4.69 | 10.48 | 96.80% | \$21,941.18 |

### Fixed Service-Level Comparison (`results/v2_1500/inventory_policy_comparison.csv`)
In simulated Fold 3 runs, empirical safety-stock calibration (`L` and `L + R`) achieves high fill rates with lower simulated on-hand inventory than the Gaussian normal approximation (reflecting right-skewed forecast errors, **not** measured real-world savings):
- At **90% nominal**: `LightGBM (L2)` empirical reaches `97.11%` fill rate (`11.09` avg on-hand vs. `15.83` normal); `LightGBM (Tweedie)` empirical reaches `97.41%` (`11.10` vs. `16.42`).
- At **95% nominal**: `LightGBM (L2)` empirical reaches `98.52%` fill rate with **`25.23%`** lower simulated average on-hand inventory (`13.89` vs. `18.58` normal); `LightGBM (Tweedie)` empirical reaches `98.64%` fill rate with **`26.60%`** lower simulated average on-hand inventory (`14.20` vs. `19.35` normal).

### Newsvendor Cost Sensitivity & Lead-Time Robustness (`results/v2_1500/inventory_cost_sensitivity.csv`, `results/v2_1500/inventory_lead_time_robustness.csv`)
- **Baseline (`h=\$0.02/day`, `c_u=\$1.00`, `cf=0.8772`)**: Newsvendor reduces total simulated cost vs. Fixed 95% Empirical (`\$21,941.18` vs. `\$23,945.22` for Tweedie; `\$21,758.38` vs. `\$23,505.28` for L2) by holding lower average inventory (`10.48` vs. `14.20` for Tweedie).
- **High Holding (`h=\$0.05/day`, `c_u=\$0.50`, `cf=0.5882`)**: Newsvendor lowers total simulated cost by ~32–33% (`\$27,551.80` vs. `\$40,212.20` for L2; `\$27,509.70` vs. `\$40,953.05` for Tweedie) by reducing protection-period safety stock near zero (`0.00–0.13`) and accepting `88.0%–88.7%` fill rate.
- **Low Holding / High Penalty (`h=\$0.01/day`, `c_u=\$2.00`, `cf=0.9662`)**: Newsvendor raises protection-period safety stock (`11.01–11.35` vs. `8.69–9.10`) to achieve `>99.0%` fill rate (`\$19,529.00` vs. `\$19,267.14` for L2; `\$19,960.77` vs. `\$19,755.11` for Tweedie).
- **Lead-Time Robustness (`L = 3, 7, 14` days, Tweedie)**: Average on-hand scales with lead time (`8.73` -> `10.48` -> `14.76` under Newsvendor; `11.70` -> `14.20` -> `19.62` under Fixed 95% Empirical), and Newsvendor achieves lower total simulated cost at all three lead times (`\$20,162.98` vs. `\$21,614.00` at `L=3`; `\$21,941.18` vs. `\$23,945.22` at `L=7`; `\$24,864.32` vs. `\$28,031.34` at `L=14`).

![Inventory Simulation Results](figures/v2_1500/06_inventory_simulation_results.png)

---

## 10. Reproduction Instructions

```bash
pip install -r requirements.txt

# Run unit tests
python -m unittest discover -s tests -v

# Quick 150-series 3-fold test (~7 min full train, or ~40s with --from-saved-forecasts)
python main.py --n-series 150 --results-dir results/v2_150 --figures-dir figures/v2_150

# Full 1,500-series 3-fold experiment
python main.py --n-series 1500 --results-dir results/v2_1500 --figures-dir figures/v2_1500
```

---

## 11. Limitations and Future Improvements

- **Sampled vs. full hierarchy**: Full 30,490-series / 12-level official WRMSSE was omitted because melting all 30,490 series (~45M rows) exceeds the host's 2.70 GB available RAM.
- **Recursive drift on sparse series**: Predicting 28 steps recursively can accumulate slight positive bias on intermittent SKUs compared to a flat moving average. Direct multi-horizon models or two-stage hurdle models are natural next steps.
- **Pooled safety stock**: With 2 calibration folds per series, lead-time error standard deviation is pooled at the `(cat_id, demand_pattern)` level rather than estimated per SKU.
