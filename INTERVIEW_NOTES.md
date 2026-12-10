# DemandLens — Interview Preparation Notes

## 1. 60–90 Second Project Pitch

"I built **DemandLens**, a retail demand forecasting and inventory simulation pipeline on the Walmart M5 dataset. Rather than evaluating a single 28-day split on a tiny sample, I built a **3-fold rolling-origin backtest** (`d_1801`, `d_1843`, `d_1885`) across **1,500 stratified product-store series** covering all 3 categories, 10 stores, and low/medium/high demand tiers, selected strictly before the earliest forecast origin (`d_1801`).

I compared six models under identical conditions: Seasonal Naive, 28-day Moving Average, Croston, Croston SBA, Global LightGBM (L2), and Global LightGBM (Tweedie). Both LightGBM models used strictly causal shifted rolling/lag features and fixed-origin 28-day recursive forecasting.

On the combined 3-fold results, **LightGBM (L2)** achieved the lowest **RMSE (`1.8162`)** and **Sampled Dollar-Weighted RMSSE (`0.7971`)**, winning across all metrics on **Smooth** series. However, **Moving Average** achieved the lowest unweighted **WAPE (`0.7994`)** and **RMSSE (`0.6974`)** because 72.5% of the sample is intermittent, where recursive tree predictions accumulate small positive errors on zero-heavy days. `Croston SBA` consistently beat classic `Croston`, and `LightGBM (Tweedie)` beat `LightGBM (L2)` on intermittent and low-demand series. Finally, I calibrated a periodic-review inventory simulation using **out-of-sample lead-time cumulative forecast errors** from prior folds rather than historical demand standard deviation."

---

## 2. Core Concepts for Interview Discussion

### Why Rolling-Origin Validation Is Appropriate
A single 28-day split can be lucky or unlucky due to seasonal quirks, holidays, or local promotions. Evaluating three separate 28-day origins (`d_1801`, `d_1843`, `d_1885`) tests model stability across time, keeps training/feature creation independent per fold, and generates genuine out-of-sample errors for downstream inventory calibration.

### Why Recursive Forecasting Is Necessary
At forecast origin `T` (e.g., `d_1885`), actual sales for `T+1..T+28` are unknown. If a model uses `lag_1` or `rolling_mean_7`, feeding actual validation sales into day `T+2`'s features is **target leakage** (evaluating a 1-step-ahead model and calling it a 28-day forecast). Recursive forecasting appends each predicted `y_hat[t]` to history and recomputes lags and rolling statistics for `t+1`.

### How Leakage Can Occur in Time-Series Forecasting
1. **Unshifted rolling windows**: Computing `.rolling(7).mean()` without `.shift(1)` includes `sales[t]` in its own features.
2. **Future-aware normalization/selection**: Selecting series or computing mean prices/demand tiers using validation-period data (`> d_1801`).
3. **One-step evaluation masquerading as multi-step**: Using actual `y[t-1]` during the 28-day validation window.

### Croston's Method and SBA
- **Croston**: Designed for intermittent demand. Uses exponential smoothing separately on non-zero demand size (`a`) and inter-demand interval (`p`), forecasting constant rate `a / p`.
- **SBA (Syntetos–Boylan Approximation)**: Classic Croston has a positive inversion bias (`E[a/p] > E[a]/E[p]`). SBA multiplies the rate by `(1 - alpha / 2)` (`0.95` for `alpha=0.1`), which consistently improved WAPE, RMSE, and RMSSE in our backtest.

### Tweedie Loss and When It Is Useful
Tweedie regression (`tweedie_variance_power=1.5`) models a compound Poisson-Gamma distribution—ideal for zero-inflated, right-skewed non-negative counts. In our 1,500-series backtest, `LightGBM (Tweedie)` outperformed `LightGBM (L2)` on **Intermittent** (`WAPE 1.2058` vs `1.2214`, `RMSSE 0.7104` vs `0.7283`) and **Low-demand** (`WAPE 1.5611` vs `1.7643`, `RMSE 0.6163` vs `0.6255`) series, while `L2` remained stronger on **Smooth** and **High-demand** series.

### Why Simple Baselines Can Beat ML Models
In our 1,500-series experiment, `Moving Average` beat all ML models on unweighted `WAPE` (`0.7994`) and `RMSSE` (`0.6974`). Why?
1. 72.5% of SKUs are intermittent (mostly zeros).
2. A 28-day moving average has very low variance and zero recursive drift.
3. Tree models trained globally with 28-step recursion can emit small positive fractions on zero days, hurting unweighted WAPE/RMSSE on low-volume items even while winning on dollar-weighted RMSSE and RMSE.

### WAPE vs. RMSE vs. RMSSE
- **WAPE**: Unit-volume-weighted absolute error. Great for aggregate demand, but dominated by high-volume SKUs.
- **RMSE**: Penalizes large errors quadratically; dominated by high-volume/high-spike SKUs.
- **RMSSE**: Scales each series' MSE by its active-period 1-step naive training MSE (starting after the first non-zero sale). Allows fair averaging across low- and high-volume SKUs; undefined if training first differences are zero.

### Official M5 WRMSSE vs. Sampled Dollar-Weighted RMSSE
Official M5 WRMSSE aggregates all **30,490** bottom-level series across **12 hierarchy levels** (store, state, category, department, item, total) weighted by trailing 28-day dollar sales. Because melting 30,490 series (~45M rows) exceeds our 2.70 GB available RAM, we deliberately report **Sampled Dollar-Weighted RMSSE** on the 1,500 bottom-level series and do not claim comparability with official M5 WRMSSE.

### Inventory Safety Stock and Forecast Uncertainty
Safety stock should reflect **forecast error over the relevant protection horizon**, not raw historical demand standard deviation. We compute cumulative forecast errors `e_h = sum_{t=1..h} (actual_t - pred_t)` strictly from prior out-of-sample rolling folds (`Folds 1 & 2`, never the target fold), separately for `L` (lead time) and `L + R` (protection period), pooled by `(cat_id, demand_pattern)` segment:
- **Normal approximation (`z * std(e_h)`)**: Assumes symmetric Gaussian errors; can over-buffer on right-skewed intermittent SKUs.
- **Empirical upper-quantile (`max(0, quantile_p(e_h))`)**: Non-parametric, avoids Gaussian symmetry assumptions. In simulated Fold 3 runs (`results/v2_1500/inventory_policy_comparison.csv`), at **90% nominal** it achieves `97.11%` (L2) and `97.41%` (Tweedie) fill rates; at **95% nominal**, it achieves `98.52%` (L2) and `98.64%` (Tweedie) fill rates with **`25.23%`** (L2) and **`26.60%`** (Tweedie) lower simulated average on-hand inventory than the normal approximation (reflecting right-skewed errors under simulation, not real-world savings). At 98%, both methods converge as the quantile reaches the heavy right tail.

### Experimental Limitations & Trade-Offs
- **1,500-series subset** (for 2.70 GB available RAM) rather than full 30,490 series.
- **Distinct `L` vs `L + R` inventory protection periods & `(R, S)` policy**: Our simulator uses a **periodic-review $(R, S)$ order-up-to policy** (every `R = 7` days, order `ceil(S - inventory_position)` where `inventory_position = on_hand + in_transit`). `reorder_point` (`s`, calibrated over `L` using `e_L`) is a separately calculated reference/lead-time risk threshold used only to initialize day-0 `on_hand = ceil(s)`, NOT an active continuous-review `(s, Q)` trigger. `order_up_to_level` (`S`) uses `protection_safety_stock` calibrated separately over `L + R` (`e_{L+R}`).
- **Simplified Newsvendor cost model**: `cf = c_u / (c_u + c_o)` where `c_u = stockout_penalty_per_unit` and `c_o = holding_cost_per_unit_day * review_period_days`, applied to `e_{L+R}` for `order_up_to_level`. Fixed ordering cost `K` is kept separate from the marginal critical fractile and accrued once per positive order. As a single-period marginal approximation, it does not model multi-cycle carryover dynamics explicitly.
- **Segment-level prediction intervals**: Adding `demand_level` into the hierarchical residual calibration `(cat_id, demand_pattern, demand_level, horizon_bucket)` fixed `High`-demand under-coverage (`81.5%` -> `89.7%` at 90% nominal) and tightened `Low`-demand width (`1.84` -> `1.36`). Intervals remain empirically calibrated without formal conformal guarantees due to temporal dependence and 2 calibration folds.
- **Cluster-aware statistical testing & Holm correction**: Resampling `item_id` clusters (`N = 1,188`) across stores with paired `(id, fold)` differences and Holm–Bonferroni correction showed that `LightGBM (Tweedie)` vs `LightGBM (L2)` on MAE is **not significant** (`Holm p = 0.2627`), whereas `RMSSE` differences remain significant (`Holm p = 1.14e-4`, though small effect size `d_z = -0.093`). Note that the cluster-mean Wilcoxon test weights each `item_id` cluster equally regardless of store count, whereas the cluster bootstrap weights by series-fold pairs.
- **Simulated lost-sales inventory**: M5 lacks actual on-hand inventory, open POs, and supplier lead times.
- **Observational associations**: Feature importance, SNAP, and price features reflect predictive associations, not causal effects or measured price elasticity.
