import numpy as np
import pandas as pd

from household_power import evaluation as E


def test_mase_zero_for_perfect_forecast():
    y = pd.Series(np.random.default_rng(1).normal(size=100))
    scale = E.mase_scale(y)
    assert E.mase(y, y, scale) == 0.0


def test_basic_metrics():
    y = np.array([1.0, 2.0, 3.0])
    p = np.array([2.0, 2.0, 5.0])
    assert E.mae(y, p) == 1.0
    assert np.isclose(E.rmse(y, p), np.sqrt((1 + 0 + 4) / 3))
    assert np.isclose(E.bias(y, p), 1.0)      # positive = over-forecast


def test_compute_metrics_columns():
    idx = pd.date_range("2020-01-01", periods=10, freq="h")
    a = pd.Series(np.arange(10.0), index=idx)
    f = pd.DataFrame({"m": a + 1}, index=idx)
    m = E.compute_metrics(a, f, scale=1.0)
    assert {"model", "MAE", "RMSE", "MASE", "Bias"} <= set(m.columns)
    assert m.loc[0, "MAE"] == 1.0


def test_ljung_box_white_noise_not_rejected():
    r = np.random.default_rng(2).normal(size=2000)
    assert E.ljung_box(r, (24,)).loc[0, "lb_pvalue"] > 0.01


def test_ljung_box_detects_autocorrelation():
    x = np.sin(np.arange(1000) / 3.0)
    assert E.ljung_box(x, (24,)).loc[0, "lb_pvalue"] < 1e-6
