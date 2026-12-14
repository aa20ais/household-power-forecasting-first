# Household Power Consumption Forecasting

Reproducible pipeline that forecasts the next 24 hours of household **global active power (kW)** from the UCI
*Individual Household Electric Power Consumption* data (1-minute data, Dec 2006 - Nov 2010) and compares:

| Model class | Models |
|---|---|
| Benchmarks | mean, naive, daily seasonal naive (lag 24), weekly seasonal naive (lag 168), drift |
| SARIMAX | `SARIMA(1,0,1)(1,1,1)24` target-only, and with 24 h-lagged exogenous variables |
| Feature-based ML | `HistGradientBoostingRegressor` (calendar + lag + rolling + measured covariates) |
| Foundation model | Amazon **Chronos** (`chronos-t5-tiny`), zero-shot, target-only |

## Forecasting set-up

* Target: `Global_active_power`, resampled to hourly means. Horizon: 24 h. Test set: final 28 days (672 h).
* Evaluation: **rolling-origin** - every 24 h a new forecast is issued using only data before that origin; realised
  values of the block are revealed *after* it has been forecast. All models use the same 28 origins.
* Metrics: MAE, RMSE, MASE (scale = in-sample one-step naive MAE of the training data), Bias (forecast - actual).
  Extra: % improvement over the strongest benchmark, Diebold-Mariano test, Ljung-Box test on residuals.
* Missing data: hourly gaps of <= 3 h are linearly interpolated; longer gaps stay missing (never invented).
  The test target has no missing values. ADF and ACF/PACF diagnostics use the longest continuous
  non-missing hourly segment so outages are not treated as adjacent observations. In the saved run, this segment contains 18,587 hourly observations (30 Apr 2007 to 13 Jun 2009).

## Leakage control and covariate availability

* Lags / rolling statistics use `shift(1)`; the ML model recomputes them step by step during recursive forecasting,
  so inside a 24 h block it only sees its **own predictions**, never the actuals (unit-tested).
* Measured covariates (`Global_reactive_power`, `Voltage`, `Global_intensity`) are **not known in advance**.
  They are therefore used with a **24 h lag** (`*_lag24`), which is known at the forecast origin for every step of the block.
* `feature_model_conditional` deliberately uses *same-hour* covariates from the test set. This is a **conditional
  forecast** that is not operationally realistic (`Global_intensity` is almost a deterministic function of power). It is
  reported only to demonstrate leakage and is never used as a recommended model.
* Sub-metering variables are **not used** as covariates (they are components of the target).
* Scaling of covariates for SARIMAX uses training statistics only. Missing lagged exogenous
  observations are forward-filled only and then zero-filled; backward filling from future rows is avoided.
* The ML feature set (`base` vs `measured`) is chosen on a **validation window inside the training data** (last 28 days
  of train), not on the test set.
* Chronos has **no access to covariates** and is not fine-tuned (zero-shot).

## Repository layout

```
src/household_power/   config.py data.py features.py evaluation.py plotting.py pipeline.py
                       models/{benchmarks,sarimax,feature_models,foundation}.py
scripts/               run_pipeline.py  download_data.py  make_features.py  evaluate_models.py
notebooks/             00_Colab_Run_Pipeline  01_exploratory_analysis  02_model_comparison
tests/                 pytest tests (features, benchmarks, evaluation, data, outputs)
outputs/               figures/  forecasts/  metrics/  model_objects/   (generated)
data/                  raw/ interim/ processed/                        (generated, not committed)
```

## Run locally

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt && pip install -e .
python scripts/run_pipeline.py                          # downloads the data automatically
# or, with your own copy of the data:
python scripts/run_pipeline.py --zip individual_household_electric_power_consumption.zip
pytest
```

Useful options: `--stages benchmarks sarimax sarimax_exog feature foundation` (any subset; `--stages evaluate` only recombines saved forecasts), `--no-eda`, `--chronos-model amazon/chronos-t5-small`.
Each stage stores its forecasts in `outputs/forecasts/by_model/`; `python scripts/evaluate_models.py` recombines them. Approximate run time on free Colab: SARIMAX ~5 min, SARIMAX-exog ~10+ min, Chronos ~5 min, the rest ~1 min.

## Run in Google Colab

Open `notebooks/00_Colab_Run_Pipeline.ipynb` (upload it to Colab, or open from GitHub) and run the cells top to bottom.
It uploads / clones the project, installs requirements, downloads the data, runs the tests and the pipeline stage by stage. Replace `YOUR_USERNAME` in `GITHUB_REPO_URL` in the setup cell to use your GitHub repository; otherwise, the notebook prompts for a project ZIP upload. The setup cell detects the project root even if the ZIP contains an extra outer folder.

## Outputs

* `outputs/forecasts/all_forecasts.csv` - actual + all forecasts (README columns: `actual, mean, naive, seasonal_naive_daily,
  seasonal_naive_weekly, drift, sarimax, feature_model, foundation_model`; plus ablations `sarimax_exog`,
  `feature_model_base|measured|conditional`).
* `outputs/metrics/model_comparison.csv` (`model, MAE, RMSE, MASE, Bias`) and `model_comparison_extended.csv`
  (+ improvement vs strongest benchmark), `diebold_mariano_vs_best_benchmark.csv`, `ljung_box.csv`,
  `feature_set_validation.csv`, `feature_importance.csv`, `data_summary.json`, `missing_periods.csv`, `adf_tests.csv`.
* `outputs/figures/` - `eda_*.png`, `forecast_comparison.png`, `metric_comparison.png`, `error_diagnostics.png`,
  `residual_acf.png`, `feature_importance.png`.

Random seed: 42 (`config.RANDOM_STATE`). Every number and figure in the report should come from these files.

## References

* Hebrail, G. & Berard, A. (2012). *Individual Household Electric Power Consumption*. UCI ML Repository.
* Hyndman, R.J. & Athanasopoulos, G. *Forecasting: Principles and Practice* (3rd ed.). OTexts.
* Ansari, A.F. et al. (2024). *Chronos: Learning the Language of Time Series*. arXiv:2403.07815.
* Diebold, F.X. & Mariano, R.S. (1995). Comparing predictive accuracy. *J. Business & Economic Statistics*, 13(3).
