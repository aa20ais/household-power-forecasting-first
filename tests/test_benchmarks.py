import numpy as np
import pandas as pd

from household_power.models import benchmarks as B


def make_series(n=24 * 40, seed=0):
    idx = pd.date_range("2010-01-01", periods=n, freq="h")
    rng = np.random.default_rng(seed)
    y = 1 + np.sin(2 * np.pi * idx.hour / 24) + 0.1 * rng.normal(size=n)
    return pd.Series(y, index=idx)


def test_forecast_lengths_match_test_period():
    s = make_series()
    test_index = s.index[-24 * 7:]
    out = B.rolling_benchmarks(s, test_index)
    assert len(out) == len(test_index)
    assert list(out.columns) == B.BENCHMARK_NAMES
    assert out.notna().all().all()


def test_daily_and_weekly_seasonal_naive_use_correct_lags():
    s = make_series()
    test_index = s.index[-24 * 7:]
    out = B.rolling_benchmarks(s, test_index)
    np.testing.assert_allclose(out["seasonal_naive_daily"].to_numpy(),
                               s.shift(24).loc[test_index].to_numpy())
    np.testing.assert_allclose(out["seasonal_naive_weekly"].to_numpy(),
                               s.shift(168).loc[test_index].to_numpy())


def test_benchmarks_do_not_use_future_values():
    s = make_series()
    test_index = s.index[-48:]
    base = B.rolling_benchmarks(s, test_index)
    s2 = s.copy()
    s2.loc[test_index[24]:] += 100          # change values from day 2 of the test onwards
    changed = B.rolling_benchmarks(s2, test_index)
    # the FIRST 24 h block is forecast before those values exist -> must be identical
    pd.testing.assert_frame_equal(base.iloc[:24], changed.iloc[:24])
