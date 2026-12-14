"""Feature engineering. Every feature uses PAST information only."""
import numpy as np
import pandas as pd

from . import config as C


def add_calendar_features(index: pd.DatetimeIndex) -> pd.DataFrame:
    f = pd.DataFrame(index=index)
    f["hour"] = index.hour
    f["dayofweek"] = index.dayofweek
    f["month"] = index.month
    f["is_weekend"] = (index.dayofweek >= 5).astype(int)
    f["hour_sin"] = np.sin(2 * np.pi * index.hour / 24)
    f["hour_cos"] = np.cos(2 * np.pi * index.hour / 24)
    f["dow_sin"] = np.sin(2 * np.pi * index.dayofweek / 7)
    f["dow_cos"] = np.cos(2 * np.pi * index.dayofweek / 7)
    f["month_sin"] = np.sin(2 * np.pi * (index.month - 1) / 12)
    f["month_cos"] = np.cos(2 * np.pi * (index.month - 1) / 12)
    return f


def add_lag_features(series: pd.Series, lags=C.LAGS) -> pd.DataFrame:
    return pd.DataFrame({f"lag_{k}": series.shift(k) for k in lags}, index=series.index)


def add_rolling_features(series: pd.Series, windows=C.ROLLING_WINDOWS) -> pd.DataFrame:
    shifted = series.shift(1)  # .shift(1) => the current value is never used
    out = {}
    for w in windows:
        out[f"roll_mean_{w}"] = shifted.rolling(w, min_periods=max(2, w // 2)).mean()
        out[f"roll_std_{w}"] = shifted.rolling(w, min_periods=max(2, w // 2)).std()
    return pd.DataFrame(out, index=series.index)


def add_exog_lag_features(exog: pd.DataFrame, lag: int = C.EXOG_LAG) -> pd.DataFrame:
    """Measured covariates lagged by `lag` hours (>= horizon => known at origin)."""
    out = exog.shift(lag)
    out.columns = [f"{c}_lag{lag}" for c in exog.columns]
    return out


def add_exog_current_features(exog: pd.DataFrame) -> pd.DataFrame:
    """Same-hour measured covariates. NOT known in a real forecast:
    only used for the clearly labelled *conditional* experiment."""
    out = exog.copy()
    out.columns = [f"{c}_now" for c in exog.columns]
    return out


def build_feature_table(hourly: pd.DataFrame, feature_set: str = "base") -> pd.DataFrame:
    """Create the model feature table (without target column).

    feature_set:
      'base'        calendar + target lags + rolling stats
      'measured'    base + measured covariates lagged by 24 h (realistic)
      'conditional' base + same-hour measured covariates (uses realised
                    values => conditional forecast, not operationally realistic)
    """
    y = hourly[C.TARGET]
    parts = [add_calendar_features(y.index), add_lag_features(y), add_rolling_features(y)]
    if feature_set in ("measured", "conditional"):
        exog = hourly[C.EXOG_COLUMNS]
        parts.append(add_exog_lag_features(exog))
        # rolling means of the lagged covariates (still only past information)
        roll = exog.shift(C.EXOG_LAG).rolling(24, min_periods=12).mean()
        roll.columns = [f"{c}_lag{C.EXOG_LAG}_roll24" for c in exog.columns]
        parts.append(roll)
    if feature_set == "conditional":
        parts.append(add_exog_current_features(hourly[C.EXOG_COLUMNS]))
    if feature_set not in ("base", "measured", "conditional"):
        raise ValueError(f"unknown feature_set {feature_set!r}")
    return pd.concat(parts, axis=1)
