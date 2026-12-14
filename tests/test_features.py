import numpy as np
import pandas as pd

from household_power import config as C
from household_power import features as Fe
from household_power.models import feature_models as FM


def make_hourly(n=24 * 30, seed=0):
    idx = pd.date_range("2010-01-01", periods=n, freq="h")
    rng = np.random.default_rng(seed)
    d = pd.DataFrame({C.TARGET: 1 + rng.random(n)}, index=idx)
    for c in C.EXOG_COLUMNS:
        d[c] = rng.random(n)
    return d


def test_lag_features_do_not_use_future_target():
    d = make_hourly()
    X1 = Fe.build_feature_table(d, "base")
    d2 = d.copy()
    t = d.index[300]
    d2.loc[t, C.TARGET] = 999.0
    X2 = Fe.build_feature_table(d2, "base")
    # features AT time t and before must not change when y[t] changes
    pd.testing.assert_frame_equal(X1.loc[:t], X2.loc[:t])
    assert not X1.equals(X2)                 # but later rows do use it (as lags)


def test_rolling_features_shifted_by_one():
    d = make_hourly()
    X = Fe.build_feature_table(d, "base")
    t = d.index[100]
    expected = d[C.TARGET].iloc[100 - 24:100].mean()      # excludes the current hour
    assert np.isclose(X.loc[t, "roll_mean_24"], expected)


def test_measured_covariates_are_lagged_at_least_horizon():
    d = make_hourly()
    X = Fe.build_feature_table(d, "measured")
    t = d.index[100]
    assert C.EXOG_LAG >= C.HORIZON
    assert np.isclose(X.loc[t, f"Voltage_lag{C.EXOG_LAG}"], d["Voltage"].iloc[100 - C.EXOG_LAG])
    assert not any(c.endswith("_now") for c in X.columns)


def test_recursive_dynamic_features_match_vectorised_features():
    d = make_hourly()
    X = Fe.build_feature_table(d, "base")
    y = d[C.TARGET].to_numpy()
    pos = 250
    row = FM._dynamic_row(y.copy(), pos)
    for k, v in row.items():
        assert np.isclose(v, X.iloc[pos][k]), k


def test_recursive_forecast_ignores_future_actuals():
    d = make_hourly()
    train_end = d.index[24 * 20 - 1]
    model, cols = FM.fit_feature_model(d, "base", train_end)
    eval_idx = d.index[24 * 20: 24 * 22]
    p1 = FM.rolling_forecast(model, cols, d, "base", eval_idx)
    d2 = d.copy()
    d2.loc[eval_idx[24]:, C.TARGET] += 50      # tamper with day-2 actuals
    p2 = FM.rolling_forecast(model, cols, d2, "base", eval_idx)
    np.testing.assert_allclose(p1.iloc[:24], p2.iloc[:24])   # day 1 unchanged
