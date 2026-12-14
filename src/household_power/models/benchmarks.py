"""Benchmark forecasts: mean, naive, seasonal naive (daily/weekly), drift.

All functions get ONLY the history that ends before the forecast origin.
"""
import numpy as np
import pandas as pd

from .. import config as C

BENCHMARK_NAMES = ["mean", "naive", "seasonal_naive_daily", "seasonal_naive_weekly", "drift"]


def forecast_benchmark(history: pd.Series, future_index: pd.DatetimeIndex, name: str) -> np.ndarray:
    history = history.sort_index()
    valid = history.dropna()
    n = len(future_index)

    if name == "mean":
        return np.repeat(valid.mean(), n)
    if name == "naive":
        return np.repeat(valid.iloc[-1], n)
    if name in ("seasonal_naive_daily", "seasonal_naive_weekly"):
        lag = 24 if name.endswith("daily") else 168
        src = future_index - pd.Timedelta(hours=lag)
        pred = history.reindex(src)
        if pred.isna().any():
            # rare: source hour itself was missing -> fall back to last valid value
            pred = pred.fillna(valid.iloc[-1])
        return pred.to_numpy()
    if name == "drift":
        hours = (valid.index[-1] - valid.index[0]).total_seconds() / 3600
        slope = (valid.iloc[-1] - valid.iloc[0]) / hours
        ahead = (future_index - valid.index[-1]).total_seconds() / 3600
        return valid.iloc[-1] + slope * np.asarray(ahead)
    raise ValueError(f"Unknown benchmark {name!r}")


def rolling_benchmarks(series: pd.Series, test_index: pd.DatetimeIndex,
                       horizon: int = C.HORIZON) -> pd.DataFrame:
    """Rolling-origin 24 h forecasts over the whole test period.

    At each origin the history contains actual data up to the origin only.
    """
    out = {name: [] for name in BENCHMARK_NAMES}
    for s in range(0, len(test_index), horizon):
        fidx = test_index[s:s + horizon]
        history = series.loc[: fidx[0] - pd.Timedelta(hours=1)]
        for name in BENCHMARK_NAMES:
            out[name].extend(forecast_benchmark(history, fidx, name))
    return pd.DataFrame(out, index=test_index)
