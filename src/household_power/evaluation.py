"""Metrics and residual diagnostics (no statsmodels needed here)."""
import numpy as np
import pandas as pd
from scipy import stats

from . import config as C


def mase_scale(train_y: pd.Series, m: int = 1) -> float:
    """Mean absolute in-sample error of the (seasonal) naive forecast."""
    d = (train_y - train_y.shift(m)).abs().dropna()
    return float(d.mean())


def mae(y, p):
    return float(np.mean(np.abs(np.asarray(p) - np.asarray(y))))


def rmse(y, p):
    return float(np.sqrt(np.mean((np.asarray(p) - np.asarray(y)) ** 2)))


def bias(y, p):
    return float(np.mean(np.asarray(p) - np.asarray(y)))


def mase(y, p, scale: float):
    return mae(y, p) / scale


def compute_metrics(actual: pd.Series, forecasts: pd.DataFrame, scale: float) -> pd.DataFrame:
    """One row per model: MAE, RMSE, MASE, Bias. Same test period for all."""
    rows = []
    for col in forecasts.columns:
        p = forecasts[col]
        ok = p.notna() & actual.notna()
        rows.append({
            "model": col,
            "MAE": mae(actual[ok], p[ok]),
            "RMSE": rmse(actual[ok], p[ok]),
            "MASE": mase(actual[ok], p[ok], scale),
            "Bias": bias(actual[ok], p[ok]),
            "n": int(ok.sum()),
        })
    return pd.DataFrame(rows)


def add_skill_vs_benchmark(metrics: pd.DataFrame, benchmark_models: list[str]) -> pd.DataFrame:
    """Add % improvement in MAE / RMSE relative to the strongest benchmark."""
    m = metrics.copy()
    bench = m[m["model"].isin(benchmark_models)]
    best = bench.sort_values("MAE").iloc[0]
    m["best_benchmark"] = best["model"]
    m["MAE_improvement_%"] = 100 * (best["MAE"] - m["MAE"]) / best["MAE"]
    m["RMSE_improvement_%"] = 100 * (best["RMSE"] - m["RMSE"]) / best["RMSE"]
    return m


def acf(x, nlags: int = 48) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    x = x[~np.isnan(x)]
    x = x - x.mean()
    denom = np.sum(x ** 2)
    return np.array([1.0] + [np.sum(x[k:] * x[:-k]) / denom for k in range(1, nlags + 1)])


def ljung_box(resid, lags=(24, 48)) -> pd.DataFrame:
    """Ljung-Box Q test for residual autocorrelation."""
    r = np.asarray(resid, dtype=float)
    r = r[~np.isnan(r)]
    n = len(r)
    rho = acf(r, max(lags))
    out = []
    for h in lags:
        q = n * (n + 2) * np.sum(rho[1:h + 1] ** 2 / (n - np.arange(1, h + 1)))
        out.append({"lag": h, "lb_stat": q, "lb_pvalue": float(stats.chi2.sf(q, h))})
    return pd.DataFrame(out)


def error_by_hour(actual: pd.Series, forecasts: pd.DataFrame) -> pd.DataFrame:
    err = forecasts.sub(actual, axis=0).abs()
    return err.groupby(err.index.hour).mean()


def error_by_horizon_step(actual: pd.Series, forecasts: pd.DataFrame,
                          horizon: int = C.HORIZON) -> pd.DataFrame:
    """MAE as a function of the step (1..24) inside each 24 h forecast block."""
    err = forecasts.sub(actual, axis=0).abs().reset_index(drop=True)
    err["step"] = np.arange(len(err)) % horizon + 1
    return err.groupby("step").mean()


def diebold_mariano(actual, f1, f2, h: int = C.HORIZON) -> dict:
    """DM test (absolute-error loss, Harvey small-sample correction).
    H0: equal accuracy. Negative statistic => f1 more accurate than f2."""
    a, p1, p2 = (np.asarray(v, float) for v in (actual, f1, f2))
    d = np.abs(a - p1) - np.abs(a - p2)
    n = len(d)
    dbar = d.mean()
    gamma = [np.sum((d[k:] - dbar) * (d[:n - k] - dbar)) / n for k in range(h)]
    var = (gamma[0] + 2 * sum(gamma[1:])) / n
    if var <= 0:
        return {"DM": np.nan, "p_value": np.nan}
    dm = dbar / np.sqrt(var)
    dm *= np.sqrt((n + 1 - 2 * h + h * (h - 1) / n) / n)
    return {"DM": float(dm), "p_value": float(2 * stats.t.sf(abs(dm), n - 1))}
