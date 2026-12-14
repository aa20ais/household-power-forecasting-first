"""All figures used in the report. Every function saves a PNG and returns the path."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from . import config as C
from .evaluation import acf, error_by_hour, error_by_horizon_step

plt.rcParams.update({"figure.figsize": (12, 5), "axes.grid": True, "grid.alpha": 0.3})


def _save(fig, name: str, out_dir: Path) -> Path:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / name
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return path


# ---------------------------------------------------------------- EDA
def plot_full_series(hourly, out_dir):
    fig, ax = plt.subplots(figsize=(15, 4.5))
    ax.plot(hourly.index, hourly[C.TARGET], lw=0.4)
    ax.set(title="Hourly household global active power", xlabel="Date", ylabel="kW")
    return _save(fig, "eda_full_series.png", out_dir)


def plot_missing(hourly, out_dir):
    miss = hourly[C.TARGET].isna().astype(int).resample("W").sum()
    fig, ax = plt.subplots(figsize=(15, 3.5))
    ax.bar(miss.index, miss.values, width=6)
    ax.set(title="Missing target hours per week (after short-gap interpolation)", ylabel="hours")
    return _save(fig, "eda_missing_hours.png", out_dir)


def plot_seasonal_profiles(hourly, out_dir):
    y = hourly[C.TARGET].dropna()
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))
    y.groupby(y.index.hour).mean().plot(marker="o", ax=axes[0])
    axes[0].set(title="Mean by hour of day", xlabel="hour", ylabel="kW")
    y.groupby(y.index.dayofweek).mean().plot(kind="bar", ax=axes[1], color="steelblue")
    axes[1].set(title="Mean by day of week (0=Mon)", xlabel="day")
    y.groupby(y.index.month).mean().plot(kind="bar", ax=axes[2], color="steelblue")
    axes[2].set(title="Mean by month", xlabel="month")
    return _save(fig, "eda_seasonal_profiles.png", out_dir)


def plot_distribution(hourly, out_dir):
    y = hourly[C.TARGET].dropna()
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.5))
    axes[0].hist(y, bins=50, edgecolor="black")
    axes[0].set(title="Distribution of hourly global active power", xlabel="kW")
    is_we = np.where(y.index.dayofweek >= 5, "Weekend", "Weekday")
    axes[1].boxplot([y[is_we == "Weekday"], y[is_we == "Weekend"]])
    axes[1].set_xticks([1, 2], ["Weekday", "Weekend"])
    axes[1].set(title="Weekday vs weekend", ylabel="kW")
    return _save(fig, "eda_distribution.png", out_dir)


def plot_correlation(hourly, out_dir):
    import seaborn as sns
    fig, ax = plt.subplots(figsize=(9, 6.5))
    sns.heatmap(hourly.corr(), annot=True, fmt=".2f", cmap="coolwarm", ax=ax, linewidths=0.5)
    ax.set_title("Correlation of hourly variables")
    return _save(fig, "eda_correlation.png", out_dir)


def plot_acf_pacf(hourly, out_dir, nlags=48):
    from statsmodels.graphics.tsaplots import plot_acf as _acf, plot_pacf as _pacf
    from .data import longest_contiguous_segment
    # ACF/PACF require equally spaced observations; use one continuous run.
    y = longest_contiguous_segment(hourly[C.TARGET])
    if len(y) <= nlags + 1:
        raise ValueError("Not enough contiguous non-missing hourly observations for ACF/PACF.")
    fig, axes = plt.subplots(2, 1, figsize=(13, 8))
    _acf(y, lags=nlags, ax=axes[0])
    _pacf(y, lags=nlags, ax=axes[1], method="ywm")
    return _save(fig, "eda_acf_pacf.png", out_dir)


# ---------------------------------------------------------------- results
def plot_forecast_comparison(actual, forecasts, out_dir, name="forecast_comparison.png"):
    fig, axes = plt.subplots(2, 1, figsize=(16, 10))
    axes[0].plot(actual.index, actual, color="black", lw=1.8, label="actual")
    for c in forecasts.columns:
        axes[0].plot(forecasts.index, forecasts[c], lw=0.9, alpha=0.8, label=c)
    axes[0].set(title="Test period (28 days): actual vs forecasts", ylabel="kW")
    axes[0].legend(loc="upper left", bbox_to_anchor=(1, 1), fontsize=8)
    last = actual.index[-7 * 24:]
    axes[1].plot(last, actual.loc[last], color="black", lw=2, label="actual")
    for c in forecasts.columns:
        axes[1].plot(last, forecasts.loc[last, c], lw=1.1, alpha=0.85, label=c)
    axes[1].set(title="Zoom: final 7 days", ylabel="kW")
    return _save(fig, name, out_dir)


def plot_metric_bars(metrics, out_dir):
    m = metrics.sort_values("MAE")
    fig, axes = plt.subplots(1, 3, figsize=(17, 5))
    for ax, col in zip(axes, ["MAE", "RMSE", "MASE"]):
        ax.barh(m["model"], m[col], color="steelblue")
        ax.invert_yaxis()
        ax.set_title(col)
    return _save(fig, "metric_comparison.png", out_dir)


def plot_error_diagnostics(actual, forecasts, models, out_dir):
    res = {m: actual - forecasts[m] for m in models}
    fig, axes = plt.subplots(2, 2, figsize=(15, 9))
    for m in models:
        axes[0, 0].plot(res[m].index, res[m], lw=0.7, label=m)
    axes[0, 0].axhline(0, color="red", ls="--")
    axes[0, 0].set(title="Residuals over time (actual - forecast)", ylabel="kW")
    axes[0, 0].legend(fontsize=8)
    axes[0, 1].hist([res[m].dropna() for m in models], bins=30, label=models)
    axes[0, 1].set(title="Residual distribution", xlabel="kW")
    axes[0, 1].legend(fontsize=8)
    eh = error_by_hour(actual, forecasts[models])
    eh.plot(ax=axes[1, 0], marker=".")
    axes[1, 0].set(title="MAE by hour of day", xlabel="hour", ylabel="kW")
    es = error_by_horizon_step(actual, forecasts[models])
    es.plot(ax=axes[1, 1], marker=".")
    axes[1, 1].set(title="MAE by step within the 24 h forecast", xlabel="step (hours ahead)", ylabel="kW")
    return _save(fig, "error_diagnostics.png", out_dir)


def plot_residual_acf(actual, forecasts, models, out_dir, nlags=48):
    n = len(models)
    cols = min(n, 3)
    rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(5.5 * cols, 3.8 * rows), squeeze=False)
    for ax, m in zip(axes.ravel(), models):
        r = (actual - forecasts[m]).dropna().to_numpy()
        a = acf(r, nlags)
        ax.bar(range(nlags + 1), a, width=0.3)
        ci = 1.96 / np.sqrt(len(r))
        ax.axhline(ci, color="red", ls="--", lw=0.8)
        ax.axhline(-ci, color="red", ls="--", lw=0.8)
        ax.set(title=f"Residual ACF: {m}", xlabel="lag (h)")
    for ax in axes.ravel()[n:]:
        ax.axis("off")
    return _save(fig, "residual_acf.png", out_dir)


def plot_feature_importance(imp: pd.DataFrame, out_dir, top=20):
    d = imp.head(top).iloc[::-1]
    fig, ax = plt.subplots(figsize=(9, 7))
    ax.barh(d["feature"], d["importance"], xerr=d["std"], color="steelblue")
    ax.set(title="Permutation importance (validation window, increase in MAE)", xlabel="kW")
    return _save(fig, "feature_importance.png", out_dir)
