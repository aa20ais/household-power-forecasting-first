"""End-to-end pipeline. Each stage saves its own CSV so a crashed / reset Colab
session can resume without recomputing everything."""
import json
import time
import warnings

import numpy as np
import pandas as pd

from . import config as C
from . import data as D
from . import plotting as P
from .evaluation import (add_skill_vs_benchmark, compute_metrics, diebold_mariano,
                         ljung_box, mase_scale)
from .models import benchmarks as B
from .models import feature_models as F

warnings.filterwarnings("ignore")
ALL_STAGES = ["benchmarks", "sarimax", "sarimax_exog", "feature", "foundation"]
MAIN_ORDER = ["mean", "naive", "seasonal_naive_daily", "seasonal_naive_weekly", "drift",
              "sarimax", "feature_model", "foundation_model"]
BENCH = B.BENCHMARK_NAMES


def _log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


# --------------------------------------------------------------------- data
def stage_data(extra_zip=None, make_figures=True):
    paths = C.PATHS.make()
    hourly = D.load_hourly_dataset(extra_zip=extra_zip)
    train, test = D.train_test_split(hourly)

    summary = {
        "hourly_rows": len(hourly),
        "start": str(hourly.index.min()), "end": str(hourly.index.max()),
        "train_rows": len(train), "train_start": str(train.index.min()), "train_end": str(train.index.max()),
        "test_rows": len(test), "test_start": str(test.index.min()), "test_end": str(test.index.max()),
        "target_missing_hours_after_cleaning": int(hourly[C.TARGET].isna().sum()),
        "target_missing_pct_after_cleaning": float(100 * hourly[C.TARGET].isna().mean()),
        "test_target_missing": int(test[C.TARGET].isna().sum()),
    }
    D.missing_periods(hourly[C.TARGET]).to_csv(paths.metrics / "missing_periods.csv", index=False)
    hourly.describe().T.to_csv(paths.metrics / "hourly_summary_stats.csv")
    with open(paths.metrics / "data_summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    try:  # stationarity tests need statsmodels
        from statsmodels.tsa.stattools import adfuller
        # Keep observations equally spaced: dropping isolated missing rows from
        # the entire series would incorrectly join timestamps across outages.
        y = D.longest_contiguous_segment(hourly[C.TARGET])
        rows = []
        for name, s in [("original", y), ("seasonal diff (24)", y.diff(24).dropna())]:
            r = adfuller(s)
            rows.append({"series": name, "ADF_stat": r[0], "p_value": r[1]})
        pd.DataFrame(rows).to_csv(paths.metrics / "adf_tests.csv", index=False)
    except ImportError:
        _log("statsmodels missing: ADF test skipped")

    if make_figures:
        P.plot_full_series(hourly, paths.figures)
        P.plot_missing(hourly, paths.figures)
        P.plot_seasonal_profiles(hourly, paths.figures)
        P.plot_distribution(hourly, paths.figures)
        P.plot_correlation(hourly, paths.figures)
        try:
            P.plot_acf_pacf(hourly, paths.figures)
        except ImportError:
            pass
    _log(f"data ready: {summary}")
    return hourly, train, test


# --------------------------------------------------------------- model stages
def stage_benchmarks(hourly, test):
    out = B.rolling_benchmarks(hourly[C.TARGET], test.index)
    out.to_csv(C.PATHS.by_model / "benchmarks.csv")
    return out


def stage_sarimax(hourly, train, test):
    """Target-only SARIMA(1,0,1)(1,1,1)24; forecasts are saved as soon as they exist."""
    from .models import sarimax as S
    _log("fitting SARIMAX (target only); this takes a few minutes ...")
    res = S.fit_sarimax(train[C.TARGET])
    res.params.to_csv(C.PATHS.models / "sarimax_params.csv")
    _log("rolling 24 h SARIMAX forecasts ...")
    out = S.rolling_sarimax(res, test[C.TARGET]).to_frame("sarimax")
    out.to_csv(C.PATHS.by_model / "sarimax.csv")
    _log("SARIMAX saved")
    return out


def stage_sarimax_exog(hourly, train, test):
    """SARIMAX with 24 h-lagged measured covariates (known at the forecast origin)."""
    from .models import sarimax as S
    _log("fitting SARIMAX with lagged exogenous variables; slower than target-only ...")
    ex = S.prepare_exog(hourly, train.index)
    res = S.fit_sarimax(train[C.TARGET], ex.loc[train.index])
    res.params.to_csv(C.PATHS.models / "sarimax_exog_params.csv")
    _log("rolling 24 h SARIMAX-exog forecasts ...")
    out = S.rolling_sarimax(res, test[C.TARGET], ex.loc[test.index]).to_frame("sarimax_exog")
    out.to_csv(C.PATHS.by_model / "sarimax_exog.csv")
    _log("SARIMAX-exog saved")
    return out


def stage_feature(hourly, train, test):
    train_end = train.index.max()
    _log("selecting feature set on the validation window ...")
    best, val_table = F.select_feature_set(hourly, train_end)
    val_table.to_csv(C.PATHS.metrics / "feature_set_validation.csv", index=False)
    _log(f"validation table:\n{val_table}\nchosen feature set: {best}")

    out = pd.DataFrame(index=test.index)
    for fs in ["base", "measured", "conditional"]:
        model, cols = F.fit_feature_model(hourly, fs, train_end)
        out[f"feature_model_{fs}"] = F.rolling_forecast(model, cols, hourly, fs, test.index)
        _log(f"feature model '{fs}' done")
    out["feature_model"] = out[f"feature_model_{best}"]
    out.to_csv(C.PATHS.by_model / "feature.csv")

    imp = F.feature_importance(hourly, best, train_end)
    imp.to_csv(C.PATHS.metrics / "feature_importance.csv", index=False)
    P.plot_feature_importance(imp, C.PATHS.figures)
    return out


def stage_foundation(hourly, test, model_name=C.CHRONOS_MODEL):
    from .models import foundation as FM
    _log(f"loading {model_name} ...")
    pipe = FM.load_chronos(model_name)
    s = FM.rolling_chronos(pipe, hourly[C.TARGET], test.index)
    out = s.to_frame()
    out.to_csv(C.PATHS.by_model / "foundation.csv")
    return out


# ------------------------------------------------------------------- evaluate
def stage_evaluate(hourly, train, test):
    paths = C.PATHS
    parts = []
    for f in ["benchmarks", "sarimax", "sarimax_exog", "feature", "foundation"]:
        fp = paths.by_model / f"{f}.csv"
        if fp.exists():
            parts.append(pd.read_csv(fp, index_col=0, parse_dates=True).reindex(test.index))
    if not parts:
        raise RuntimeError("No model forecasts found in outputs/forecasts/by_model/")
    fc = pd.concat(parts, axis=1)
    missing = [m for m in MAIN_ORDER if m not in fc.columns]
    if missing:
        _log(f"WARNING: no forecasts yet for {missing}; run those stages and evaluate again")
    actual = test[C.TARGET].rename("actual")
    assert len(fc) == len(actual) == C.TEST_STEPS, "forecast length != test length"

    ordered = [c for c in MAIN_ORDER if c in fc.columns]
    extras = [c for c in fc.columns if c not in ordered]
    fc = fc[ordered + extras]
    pd.concat([actual, fc], axis=1).to_csv(paths.forecasts / "all_forecasts.csv")

    scale = mase_scale(train[C.TARGET])
    metrics = compute_metrics(actual, fc, scale)
    ext = add_skill_vs_benchmark(metrics, BENCH)
    main = metrics[metrics["model"].isin(ordered)].drop(columns="n")
    main.to_csv(paths.metrics / "model_comparison.csv", index=False)
    ext.sort_values("MAE").to_csv(paths.metrics / "model_comparison_extended.csv", index=False)

    # residual tests and Diebold-Mariano vs strongest benchmark
    best_bench = ext["best_benchmark"].iloc[0]
    lb_rows, dm_rows = [], []
    for m in fc.columns:
        r = (actual - fc[m]).dropna()
        lb = ljung_box(r, (24, 48))
        lb["model"] = m
        lb_rows.append(lb)
        if m != best_bench:
            d = diebold_mariano(actual, fc[m], fc[best_bench])
            d.update(model=m, versus=best_bench)
            dm_rows.append(d)
    pd.concat(lb_rows).to_csv(paths.metrics / "ljung_box.csv", index=False)
    pd.DataFrame(dm_rows).to_csv(paths.metrics / "diebold_mariano_vs_best_benchmark.csv", index=False)

    # figures
    P.plot_forecast_comparison(actual, fc[ordered], paths.figures)
    P.plot_metric_bars(metrics, paths.figures)
    diag_models = [m for m in [best_bench, "sarimax", "feature_model", "foundation_model"] if m in fc.columns]
    P.plot_error_diagnostics(actual, fc, diag_models, paths.figures)
    P.plot_residual_acf(actual, fc, diag_models, paths.figures)
    _log("\n" + ext.sort_values("MAE").round(4).to_string(index=False))
    return ext


# ------------------------------------------------------------------------ run
def run(stages=None, extra_zip=None, chronos_model=C.CHRONOS_MODEL, make_eda=True):
    stages = ALL_STAGES if stages is None else stages   # [] means "evaluate only"
    hourly, train, test = stage_data(extra_zip, make_figures=make_eda)
    if "benchmarks" in stages:
        _log("benchmarks ..."); stage_benchmarks(hourly, test)
    if "sarimax" in stages:
        stage_sarimax(hourly, train, test)
    if "sarimax_exog" in stages:
        stage_sarimax_exog(hourly, train, test)
    if "feature" in stages:
        stage_feature(hourly, train, test)
    if "foundation" in stages:
        stage_foundation(hourly, test, chronos_model)
    return stage_evaluate(hourly, train, test)
