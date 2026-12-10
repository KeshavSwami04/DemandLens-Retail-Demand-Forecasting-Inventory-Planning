# DemandLens — Retail Demand Forecasting & Inventory Planning

## 1. Project Overview

DemandLens is an end-to-end retail demand forecasting and inventory replenishment project built on the Walmart M5 Forecasting dataset. It compares simple time-series baselines (Seasonal Naive and 28-day Moving Average) against a global LightGBM regression model under a strict, fixed-origin 28-day recursive evaluation protocol, and translates the resulting forecasts into configurable safety stock, reorder point, and replenishment quantity recommendations.

## 2. Business Problem

A retailer must decide how much inventory to order for each product-store SKU over a 28-day planning horizon:
- **Underforecasting** leads to stockouts, lost sales, and lower customer satisfaction.
- **Overforecasting** ties up working capital, increases holding costs, and risks spoilage or markdowns (especially in `FOODS`).

This project answers five practical questions:
1. Can we forecast daily unit demand across diverse SKUs over a 28-day horizon?
2. Which historical, calendar, and price features drive predictive accuracy?
3. How does a global LightGBM model compare with simple baselines, and where does each win or lose?
4. How can point forecasts and historical demand variability be translated into replenishment decisions?
5. Where do forecasting models fail (e.g., intermittent zero-inflated series) and why?

## 3. Dataset and Subset Selection

### Raw Data
The project uses the five M5 Forecasting CSV files located in `m5-forecasting-accuracy/` (kept completely unchanged):
- `sales_train_validation.csv` (30,490 series, `d_1` through `d_1913`)
- `sales_train_evaluation.csv` (`d_1` through `d_1941`)
- `calendar.csv` (dates, weekday, events, state-level SNAP indicators)
- `sell_prices.csv` (weekly store-item selling prices)
- `sample_submission.csv`

### Reproducible Stratified Subset (150 Series)
To keep iteration fast and reproducible on a CPU without claiming full M5 competition leaderboard equivalence, `src/preprocessing.py` selects **150 representative product-store series** (`seed=42`) using **only pre-validation data (`d_1521` to `d_1885`)**:
- **Categories**: `FOODS` (51), `HOBBIES` (51), `HOUSEHOLD` (48)
- **Demand levels** (within-category tertiles): `Low` (50), `Medium` (50), `High` (50)
- **Stores**: All 10 stores across CA, TX, and WI (`CA_1`..`CA_4`, `TX_1`..`TX_3`, `WI_1`..`WI_3`)
- **Demand patterns**: `Intermittent` (114 series with >=50% zero-sales days) and `Smooth` (36 series)

Pre-launch rows before each item's first available `sell_price` week are removed, yielding **222,172** long-format observations saved to `data/processed/m5_subset.parquet`.

## 4. Project Architecture

```text
DemandLens/
├── data/
│   └── processed/          # m5_subset.parquet, selected_series.csv
├── m5-forecasting-accuracy/ # Unchanged raw M5 CSVs
├── notebooks/
│   └── demand_analysis.ipynb
├── src/
│   ├── data_loader.py      # Raw file discovery, verification, memory-efficient loading
│   ├── preprocessing.py    # Pre-validation stratified sampling & Parquet export
│   ├── feature_engineering.py # Causal lags, shifted rolling stats, calendar & price features
│   ├── forecasting.py      # Seasonal Naive, Moving Average, recursive global LightGBM
│   ├── evaluation.py       # WAPE, RMSE, RMSSE & segmented breakdowns
│   ├── inventory.py        # Configurable safety stock, reorder point, order quantity
│   └── visualization.py    # Focused EDA and evaluation plots
├── results/                # metrics.csv, segmented CSVs, forecasts.csv, inventory_recommendations.csv
├── figures/                # Generated PNG plots
├── main.py                 # Reproducible end-to-end pipeline entry point
├── requirements.txt
├── README.md
└── INTERVIEW_NOTES.md
```

## 5. Exploratory Data Analysis Findings

All EDA was conducted strictly on the pre-validation training window (`d_1` to `d_1885`, 217,972 observations):
- **High sparsity**: **61.72%** of all daily observations are zero sales. Overall mean daily sales is **1.2302** units (median **0.0**, max **239**).
- **Category differences**:
  - `FOODS`: highest mean demand (**1.931** units/day) and lowest zero-sales rate (**51.01%**).
  - `HOUSEHOLD`: **0.935** units/day, **64.81%** zero-sales rate.
  - `HOBBIES`: lowest mean demand (**0.816** units/day) and highest sparsity (**69.32%** zero-sales rate).
- **Weekly seasonality**: Weekend demand is substantially higher (**1.469** on Saturday, **1.449** on Sunday) than mid-week (**1.087** on Tuesday, **1.092** on Wednesday).
- **SNAP indicator**: State-active SNAP days are **associated with** higher average daily sales (**1.327** vs **1.183** on non-SNAP days), particularly in `FOODS`. (Because SNAP dates are correlated with early-month calendar timing, this reflects an observational association rather than a proven causal effect.)

![Overall Sales Trend](figures/01_overall_sales_trend.png)
![Weekly Seasonality and Categories](figures/03_weekly_seasonality_and_categories.png)
![Sales Distribution and Zero-Sales Rate](figures/04_sales_distribution_and_zeros.png)

## 6. Feature Engineering

All features in `src/feature_engineering.py` are strictly causal:
- **Lag features**: `lag_1`, `lag_7`, `lag_14`, `lag_28` (capturing immediate momentum and 1-, 2-, and 4-week seasonal cycles).
- **Shifted rolling statistics**: `rolling_mean_7`, `rolling_mean_14`, `rolling_mean_28`, `rolling_std_7`, `rolling_std_28`. Computed on `sales.shift(1)` so the target day's sales never enter its own predictors.
- **Calendar features**: `wday`, `month`, `year`, `is_weekend`, `has_event`, `event_type_1`, and state-matched `snap_active`.
- **Price features**: `sell_price`, `price_change_1w` (week-over-week percentage change), and `price_rel_hist` (`sell_price` divided by the series' causal expanding historical mean price).
- **Static identifiers**: `item_id`, `dept_id`, `cat_id`, `store_id`, `state_id`.

## 7. Forecasting Methodology

Three models are trained and compared on the exact same 150 series:
1. **Seasonal Naive**: Repeats the last observed 7-day weekly pattern (`d_1879`–`d_1885`) across the 28-day horizon.
2. **Moving Average**: Uses each series' trailing 28-day average (`d_1858`–`d_1885`) at the forecast origin as a flat 28-day forecast.
3. **Global LightGBM Regressor**: One LightGBM model trained across all 150 series (`n_estimators=400`, `learning_rate=0.05`, `num_leaves=31`, `min_child_samples=50`, `subsample=0.8`, `colsample_bytree=0.8`, `random_state=42`).

## 8. Time-Series Validation Strategy

- **Chronological split**: Training uses `d_1` to `d_1885`; validation covers the fixed 28-day horizon `d_1886` to `d_1913`.
- **Fixed-origin recursive forecasting**: At forecast origin `d_1885`, no validation sales (`d_1886`–`d_1913`) are ever used as inputs. For each day `t` from `1886` to `1913`, LightGBM predicts day `t`, clips negative values to `0.0`, appends the prediction to history, and recomputes lags and rolling statistics for day `t+1` from observed (`<= d_1885`) plus previously predicted (`d_1886..t-1`) values.

## 9. Evaluation Metrics and Results

- **WAPE** (Weighted Absolute Percentage Error): `sum(|y - y_hat|) / sum(|y|)`. Handles zero actuals at the individual observation level and weights errors by unit volume.
- **RMSE** (Root Mean Squared Error): Penalizes large errors more heavily; aligns with L2 regression training.
- **RMSSE** (Root Mean Squared Scaled Error): M5 competition metric scaling each series' validation MSE by its training-period one-step squared-difference MSE.

### Overall 28-Day Fixed-Origin Results (`results/metrics.csv`)

| Model | WAPE | RMSE | RMSSE |
|---|---:|---:|---:|
| Seasonal Naive | 0.8990 | 2.4637 | 0.9834 |
| Moving Average | 0.7813 | 1.9653 | 0.7467 |
| LightGBM | 0.8145 | 1.9444 | 0.7636 |

### Segmented Performance Highlights
- **Smooth vs. Intermittent (`results/metrics_by_pattern.csv`)**:
  - On **Smooth** series (36 series), **LightGBM outperforms both baselines on all three metrics** (WAPE `0.6246` vs `0.6273`, RMSE `3.0121` vs `3.0149`, RMSSE `0.7624` vs `0.7704`).
  - On **Intermittent** series (114 series, 76% of the subset), LightGBM still achieves the lowest **RMSE** (`1.4524` vs `1.4871`), but **Moving Average achieves lower WAPE (`1.0241` vs `1.1142`) and RMSSE (`0.7392` vs `0.7640`)**.
- **By Category (`results/metrics_by_category.csv`)**: LightGBM beats Moving Average on RMSE in `FOODS` (`2.5045` vs `2.5268`) and `HOUSEHOLD` (`1.2564` vs `1.3573`), while `HOBBIES` (69.3% zeros) favors Moving Average.

![Model Comparison and Feature Importance](figures/06_model_comparison_and_feature_importance.png)
![Actual vs Predicted Examples](figures/07_actual_vs_predicted_examples.png)

## 10. Inventory Planning Methodology

`src/inventory.py` translates the 28-day LightGBM forecasts into a configurable periodic-review replenishment policy (default: `lead_time_days=7`, `review_period_days=7`, `service_level=0.95`, `z=1.6449`):
- `Expected Lead-Time Demand = sum of daily forecasts for the first L days` (days `1..lead_time_days` of the forecast horizon)
- `Safety Stock = z * hist_std_daily * sqrt(L)` where `hist_std_daily` is the pre-validation 90-day historical daily demand standard deviation (strictly prior to `d_1885`). This is a simplified **demand-variability-based** safety-stock approximation assuming independent daily demand across the lead time (it does not estimate forecast-error residuals).
- `Reorder Point = Expected Lead-Time Demand + Safety Stock`
- `Order-Up-To Target = sum of daily forecasts for the first (L + R) days + Safety Stock` (covering the `7 + 7 = 14`-day protection period within the 28-day horizon)
- `Recommended Order Quantity = ceil(Order-Up-To Target)`

Outputs are saved to `results/inventory_recommendations.csv`. Because M5 does not include actual on-hand inventory, outstanding purchase orders, supplier lead times, or stockout logs, `recommended_order_qty` assumes **zero starting inventory and zero open purchase orders**. In a real retail system, net replenishment would be computed using **Inventory Position** (`On-Hand + On-Order - Backorders`), ordering `max(0, ceil(Order-Up-To Target - Inventory Position))` at review or when Inventory Position drops to or below the Reorder Point.

## 11. Key Findings

1. **Both Moving Average and LightGBM beat Seasonal Naive** by ~10–13% on WAPE and ~22–24% on RMSSE because repeating a single week (`d_1879..d_1885`) amplifies recent noise on sparse SKUs.
2. **Global L2 LightGBM excels on smooth, higher-volume demand** (`Smooth` series, `High` demand, `HOUSEHOLD`), where rolling momentum and predictive calendar/SNAP associations are informative. Note that feature importance reflects predictive utility in tree splits, not causal impact or measured price elasticity.
3. **Why Moving Average edges out LightGBM on aggregate WAPE**: 76% of the representative subset is intermittent. Under L2 loss and 28-step recursive forecasting, LightGBM produces small positive predictions on zero-heavy days, which lowers squared error (RMSE) but increases absolute percentage error (WAPE) relative to a flat 28-day mean.

## 12. Limitations

- **150-series subset**: Results illustrate methodology on a stratified sample and do not represent full 30,490-series M5 competition performance.
- **L2 loss on zero-inflated counts**: Using Tweedie or Poisson objectives, or two-stage hurdle models, would likely improve WAPE/RMSSE on intermittent SKUs.
- **Recursive error drift**: Predicting 28 steps recursively without direct multi-horizon models can accumulate bias on sparse series.
- **Simulated inventory**: No actual stock-on-hand, backorder, or supplier lead-time data is available in M5.

## 13. Installation and Execution

```bash
pip install -r requirements.txt
python main.py
```

To run the analysis notebook from top to bottom:
```bash
jupyter nbconvert --to notebook --execute --inplace notebooks/demand_analysis.ipynb
```
