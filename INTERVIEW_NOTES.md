# DemandLens — Interview Preparation Notes

## 1. 60–90 Second Project Pitch

"I built **DemandLens**, an end-to-end retail demand forecasting and inventory planning pipeline using the Walmart M5 Forecasting dataset. To keep experimentation rigorous and reproducible on a CPU, I selected a stratified subset of 150 product-store series across all 3 categories (`FOODS`, `HOBBIES`, `HOUSEHOLD`), 10 stores, and low/medium/high demand tiers using only pre-validation history (`d_1` to `d_1885`).

I engineered strictly causal lag, shifted rolling, calendar, SNAP, and relative price features, and evaluated three models—Seasonal Naive, a 28-day Moving Average, and a global LightGBM regressor—under a strict **fixed-origin 28-day recursive validation** (`d_1886` to `d_1913`), where each day's prediction is fed back as history for the next day without ever touching actual validation sales.

Overall, LightGBM achieved the lowest **RMSE** (`1.9444` vs `1.9653` for Moving Average and `2.4637` for Seasonal Naive) and beat both baselines on **all three metrics** (WAPE, RMSE, RMSSE) on smooth-demand series. On intermittent zero-inflated series—which make up 76% of the subset—Moving Average had slightly lower WAPE (`0.7813` vs `0.8145` overall), which highlights why L2 regression on sparse counts can over-predict zeros during recursive rollouts. Finally, I connected the 28-day forecasts and pre-validation demand volatility to a configurable inventory replenishment layer computing safety stock, reorder points, and order quantities."

---

## 2. Forecasting Fundamentals

- **Time-series forecasting**: Predicting future values of a sequence indexed by time using historical observations and known/causal exogenous variables. Unlike standard tabular ML, observations are temporally ordered and autocorrelated.
- **Trend, seasonality, and noise**:
  - *Trend*: Long-term upward or downward shift (e.g., product adoption or store growth).
  - *Seasonality*: Repeating calendar patterns at fixed periods—in M5, strong **weekly seasonality** (weekend sales ~1.45–1.47 units/day vs ~1.09 mid-week) and **monthly/payday/SNAP** cycles.
  - *Noise*: Irreducible random variation, especially prominent in low-volume daily SKU sales.
- **Stationarity**: A series whose statistical properties (mean, variance, autocorrelation) are constant over time. Tree models like LightGBM do not strictly require differencing for stationarity, but non-stationary level shifts (like product launch or price changes) must be captured via recent rolling means and relative price features.
- **Autocorrelation**: Correlation of a series with lagged versions of itself (e.g., `y_t` with `y_{t-1}` or `y_{t-7}`). High lag-7 autocorrelation in retail reflects weekly shopping habits.
- **Why lag features work**: Lags (`lag_1`, `lag_7`, `lag_14`, `lag_28`) directly encode recent demand level and exact day-of-week persistence as tabular features for gradient boosted trees.
- **Why rolling averages are useful**: Daily SKU sales are noisy and often zero-inflated. Shifted rolling means (`7`, `14`, `28` days) smooth out single-day spikes and estimate the local demand rate, which is why `rolling_mean_14`, `rolling_mean_28`, and `rolling_mean_7` were the top 3 features by split gain in our LightGBM model.

---

## 3. Feature Engineering

- **Why each lag was selected**:
  - `lag_1`: Captures immediate short-term momentum or post-spike mean reversion.
  - `lag_7`, `lag_14`, `lag_28`: Capture 1-week, 2-week, and 4-week same-weekday seasonality.
- **How rolling features are calculated & why shifting is necessary**:
  - All rolling means (`7`, `14`, `28`) and rolling standard deviations (`7`, `28`) are computed on `sales.shift(1)`.
  - Without `.shift(1)`, the rolling window ending at day `t` would include `sales[t]`—the very target we are trying to predict! That would cause severe target leakage and artificially inflate offline accuracy.
- **How calendar and price features help**:
  - `wday`, `is_weekend`: Capture the ~35% weekend lift.
  - `snap_active`: State-matched SNAP benefit indicator; SNAP days are associated with higher average sales (`1.327` vs `1.183` on non-SNAP days), though this observational correlation reflects both SNAP timing and early-month payday cycles rather than an isolated causal effect.
  - `has_event`, `event_type_1`: Flag holidays/special events associated with shifts in shopping patterns.
  - `sell_price`, `price_change_1w`, `price_rel_hist`: Capture predictive associations between price levels/changes and observed sales (without implying causal price elasticity, since M5 lacks exogenous price experiments or promotion flags).

---

## 4. Model Understanding

- **How LightGBM works**: LightGBM (Light Gradient Boosting Machine) is a gradient boosted decision tree (GBDT) framework. It builds an ensemble of decision trees sequentially, where each new tree fits the negative gradient (residuals, for L2 regression) of the loss function from the previous trees. It uses histogram-based splitting and leaf-wise tree growth (`num_leaves=31`), making it fast and memory-efficient on ~220k+ rows.
- **Why a global forecasting model was selected**:
  - Instead of fitting 150 separate local models (which overfit on short or sparse histories), one global model learns shared predictive patterns across all 150 series: weekday associations, SNAP-day patterns, price-level associations, and how rolling averages map to next-day demand.
- **How it handles nonlinear relationships**: Decision trees naturally model nonlinear interactions (e.g., `snap_active == 1` being associated with different sales levels when `cat_id == FOODS` and `rolling_mean_28` is high) without manual interaction terms. Note that tree split-gain importance measures predictive contribution, not causal effect.
- **Important hyperparameters used**:
  - `objective="regression"` (L2 loss, directly minimizes RMSE).
  - `n_estimators=400`, `learning_rate=0.05` (moderate learning rate with enough trees to converge without overfitting).
  - `num_leaves=31`, `min_child_samples=50` (controls tree complexity and prevents overfitting on rare zero-inflation noise).
  - `subsample=0.8`, `colsample_bytree=0.8` (row/feature subsampling for variance reduction).

---

## 5. Validation and Leakage

- **Why random splitting is wrong for time series**: Random train/test splits leak future information into the training set (the model sees `t+1` when predicting `t`) and destroy temporal autocorrelation, producing wildly optimistic metrics that fail in production.
- **Fixed-origin vs. rolling-origin evaluation**:
  - *Fixed-origin*: One forecast origin (`d_1885`), predicting a multi-step horizon (`d_1886`..`d_1913`) without updating observed history. Matches real 28-day planning.
  - *Rolling-origin (expanding/sliding CV)*: Repeats fixed-origin evaluation across multiple historical cutoffs to measure stability across seasons.
- **Recursive multi-step forecasting**: Predicting `h=1` (`d_1886`), appending `y_hat` to history, recomputing lags/rolling stats, predicting `h=2` (`d_1887`), and repeating through `h=28` (`d_1913`).
- **How leakage is prevented in DemandLens**:
  1. Subset selection uses only `d_1521`..`d_1885`.
  2. `add_lag_and_rolling_features` runs strictly on `d_num <= 1885`.
  3. Validation uses `compute_step_sales_features` on observed (`<= 1885`) + predicted (`1886..t-1`) history—never actual validation sales.
  4. `price_rel_hist` uses a causal expanding mean, never full-series mean.
  5. Inventory demand std uses only the 90 days prior to `d_1885`.

---

## 6. Metrics

- **WAPE** ($\frac{\sum |y - \hat{y}|}{\sum |y|}$): Scale-free, handles zero actuals at the individual day level, and weights errors by unit volume. *Limitation*: Dominated by high-volume SKUs; masks poor performance on low-volume items.
- **RMSE** ($\sqrt{\frac{1}{N}\sum (y - \hat{y})^2}$): Penalizes large errors quadratically; matches L2 regression. *Limitation*: Scale-dependent and sensitive to outliers.
- **RMSSE** ($\sqrt{\frac{\text{MSE}_{\text{val}}}{\text{MSE}_{\text{train, naive-1}}}}$): Scale-free per-series metric from M5 that compares validation error against in-sample 1-step naive variance, allowing fair averaging across low- and high-volume SKUs. *Limitation*: Undefined if a training series is completely constant (denominator = 0), which we guard against explicitly in `src/evaluation.py`.

---

## 7. Inventory Planning

- **Lead time ($L$)**: Days between placing a replenishment order and receiving it (configured default: `7` days).
- **Expected lead-time demand**: Sum of daily forecasts over the first $L$ days of the forecast horizon ($\sum_{t=1}^{L} \hat{y}_t$).
- **Service level & $z$-score**: Target probability of not stocking out during lead time (default: `95%`, $z = 1.6449$).
- **Safety stock**: Buffer inventory protecting against demand variability over lead time: $\text{SS} = z \cdot \sigma_{\text{daily}} \cdot \sqrt{L}$, where $\sigma_{\text{daily}}$ is the pre-validation 90-day historical daily demand standard deviation (`hist_std_daily`). This is a simplified **demand-variability-based** safety-stock approximation assuming independent daily demand (it does not estimate forecast-error residuals).
- **Reorder point**: Inventory threshold triggering an order, covering lead time $L$: $\text{ROP} = \sum_{t=1}^{L} \hat{y}_t + \text{SS}$.
- **Periodic-review order-up-to target & Inventory Position**: Under a periodic-review policy with review period $R$ and lead time $L$, an order must cover the protection window $L + R$ (`7 + 7 = 14` days by default), giving order-up-to target $S = \sum_{t=1}^{L+R} \hat{y}_t + \text{SS}$. `recommended_order_qty` is $\lceil S \rceil$ assuming **zero starting on-hand inventory and zero open purchase orders** (since M5 lacks inventory-on-hand and PO data). In a real system, net replenishment uses **Inventory Position** ($\text{IP} = \text{On-Hand} + \text{On-Order} - \text{Backorders}$), ordering $\max(0, \lceil S - \text{IP} \rceil)$.
- **Underforecasting vs. overforecasting**: Underforecasting reduces ROP/order quantity and risks stockouts; overforecasting inflates safety stock and holding/spoilage costs.

---

## 8. Likely Interview Questions & Detailed Answers

1. **Why did Moving Average beat LightGBM on overall WAPE (`0.7813` vs `0.8145`)?**
   76% of our 150-series subset is intermittent (>=50% zeros). Under L2 (`regression`) loss and 28-step recursive forecasting, LightGBM outputs small positive fractions on zero-heavy days rather than exact zeros, which lowers RMSE (`1.9444` vs `1.9653`) but accumulates absolute error (WAPE). On smooth series, LightGBM beats both baselines on all three metrics.
2. **How would you improve LightGBM on intermittent series?**
   Use a **Tweedie** or **Poisson** objective (better suited for zero-inflated count data), train on more series (e.g., 2,000+ instead of 150), or use a **two-stage hurdle model** (classifier for $P(\text{sale} > 0)$ multiplied by a regressor for conditional size).
3. **Why use recursive forecasting instead of direct multi-horizon models?**
   Recursive forecasting trains a single model and guarantees temporal consistency across steps, whereas direct forecasting trains 28 separate models (one per horizon). The trade-off is recursive error accumulation at longer horizons (`h=14..28`).
4. **How did you guarantee zero target leakage?**
   Pre-validation-only subset selection, shifted rolling windows (`shift(1)`), causal expanding price mean, and a step-by-step numpy history matrix during validation that never touches `d_1886..d_1913` actuals.
5. **Why did Seasonal Naive perform so poorly (`WAPE 0.8990`, `RMSSE 0.9834`)?**
   Repeating a single recent week (`d_1879..d_1885`) copies any idiosyncratic spike or zero week 4 times over the 28-day horizon.
6. **What happens if demand patterns shift abruptly (regime change / COVID-like shock)?**
   Lags and 28-day rolling averages adapt with a 1–4 week delay. Monitoring rolling WAPE/bias and retraining on recent weighted windows (exponential decay weights) helps adapt faster.
7. **What if a holiday causes a sudden spike?**
   `has_event` and `event_type_1` help if the holiday was seen in training (`d_1..d_1885`). Rare/unseen events or store-specific promotions not in `calendar.csv` will still be underforecasted.
8. **What if prices change unexpectedly?**
   Because `sell_price` is known at the weekly level in M5, price changes enter via `sell_price`, `price_change_1w`, and `price_rel_hist`. In production, unscheduled markdowns require feeding planned promo prices into the feature pipeline before forecast generation.
9. **Why not use ARIMA or Prophet?**
   Classical ARIMA/Prophet fit one model per series, struggle with 61.7% zero-inflated daily counts, and cannot easily share cross-SKU signals (like SNAP or category effects) across hundreds or thousands of SKUs.
10. **What is the difference between `sales_train_validation.csv` and `sales_train_evaluation.csv`?**
    `sales_train_validation.csv` ends at `d_1913` (used for validation `d_1886..d_1913`); `sales_train_evaluation.csv` adds `d_1914..d_1941` (the final competition test window).
11. **Why drop pre-launch rows where `sell_price` is NaN?**
    Before an item is stocked in a store, M5 records `0` sales and missing `sell_price`. Treating pre-launch non-existence as zero demand biases both zero-sales rates and model training.
12. **How would you deploy this in a real retail environment?**
    Schedule weekly/daily batch inference (e.g., Airflow/Prefect), pull POS sales + promo calendar + current inventory-on-hand from a warehouse, generate 28-day forecasts, compute net order quantities (`ROP - inventory_position`), and log predictions for backtesting.
13. **How would you monitor the model over time?**
    Track rolling 7-day and 28-day WAPE, forecast bias ($\sum(\hat{y} - y) / \sum y$), feature drift (e.g., price distribution shifts), and downstream business KPIs (stockout rate, days of inventory on hand).
14. **What additional data would improve the system?**
    Actual on-hand inventory and stockout flags (to distinguish zero sales from zero stock!), promotion/display flags, competitor pricing, weather, and supplier lead-time distributions.
15. **What are the main weaknesses of this project, and how would you discuss them honestly?**
    - Only 150 series (for CPU speed) rather than all 30,490.
    - Single fixed-origin split (`d_1886..d_1913`) rather than multi-fold rolling-origin CV.
    - L2 loss on sparse intermittent SKUs instead of Tweedie/hurdle modeling.
    - Simulated inventory policy without real stock-on-hand or supplier lead-time data.
