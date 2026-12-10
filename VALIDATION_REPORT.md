# DemandLens — Final Execution & Reproducibility Validation Report

Execution log: [logs/final_validation.log](logs/final_validation.log)

---

## 1. Environment

- **Timestamp**: `2026-12-10T22:06:10+05:30`
- **Python**: `3.14.2` (64-bit)
- **Operating System**: `Windows-11-10.0.26300-SP0`
- **Key Packages**:
  - `pandas`: `3.0.2`
  - `numpy`: `2.4.4`
  - `lightgbm`: `4.7.0`
  - `scipy`: `1.17.1`
  - `scikit-learn`: `1.8.0`
  - `matplotlib`: `3.10.8`
  - `pyarrow`: `23.0.1`
- **M5 Dataset Files (`m5-forecasting-accuracy/`)**:
  - `calendar.csv`: `103,469` bytes
  - `sales_train_evaluation.csv`: `121,736,518` bytes
  - `sales_train_validation.csv`: `120,007,726` bytes
  - `sample_submission.csv`: `5,228,786` bytes
  - `sell_prices.csv`: `203,395,785` bytes

---

## 2. Complete Unit Test Suite

- **Command**: `python -m unittest discover -s tests -v`
- **Start / End**: `2026-12-10T22:06:10.449091` to `2026-12-10T22:06:16.088635`
- **Exit Code**: `0`
- **Counts**: `17` tests run, `17` passed, `0` failed, `0` skipped
- **Test Runner Duration**: `3.184s` (total subprocess wall time `5.64s`)
- **Warnings / Errors**: None

---

## 3. Fresh 150-Series End-to-End Experiment

- **Command**:
  ```bash
  python main.py --n-series 150 --results-dir results/final_validation_150 --figures-dir figures/final_validation_150 --force-preprocess
  ```
- **Start / End**: `2026-12-10T22:06:16.088686` to `2026-12-10T22:06:55.114584`
- **Exit Code**: `0`
- **Runtime**: `39.03s` (`36.1s` pipeline internal timer)
- **Configuration**: `150` stratified series (`233,575` post-launch rows), `seed=42`, `3` rolling-origin folds (`d_1801`, `d_1843`, `d_1885`), `6` models (`Seasonal Naive`, `Moving Average`, `Croston`, `Croston SBA`, `LightGBM (L2)`, `LightGBM (Tweedie)`).
- **Output Directories**: `results/final_validation_150/` (`21` CSVs) and `figures/final_validation_150/` (`6` PNGs).
- **Output Validation**:
  - `forecasts.csv`: `12,600` rows (`150` series × `3` folds × `28` days), all 6 model columns finite and non-negative.
  - `metrics_combined.csv`: `6` models, zero NaNs.
  - `prediction_intervals_overall.csv`: `6` rows (`2` models × `3` nominal levels), zero NaNs.
  - `inventory_recommendations.csv`: `150` rows, non-negative safety stocks and consistent `reorder_point` / `order_up_to_level`.
  - `statistical_comparisons.csv`: `8` pairwise comparisons, zero NaNs.
  - All `21` CSVs and `6` PNG figures verified present and non-empty.

---

## 4. Full 1,500-Series Experiment

- **Status**: **Not rerun** in this validation pass.
- **Reason**: Full 3-fold LightGBM (L2 + Tweedie) training, recursive rollout, cluster bootstrap, prediction intervals, and inventory sensitivity across `1,500` series (`2.28M` rows) requires ~`8–10` minutes on the host's `2.70 GB` available RAM, and no source files in `src/` were modified since the existing `results/v2_1500/` run (`497.5s`, exit code `0`) was generated and verified.

---

## 5. Remaining Limitations

- Full `1,500`-series end-to-end retraining was not re-executed in this pass (existing `results/v2_1500/` remains preserved and untouched).
- Full `30,490`-series / `12`-level official M5 WRMSSE is omitted due to `2.70 GB` available RAM.
- Inventory simulation uses lost-sales and hypothetical cost assumptions (`h`, `c_u`, `K`); M5 contains no actual stock-on-hand or supplier lead-time data.
- Empirical prediction intervals do not carry formal conformal coverage guarantees due to temporal autocorrelation and 2 calibration folds.
