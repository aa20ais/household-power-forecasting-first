"""SARIMAX with rolling 24 h forecasts (parameters fitted once on the training data).

After every 24 h block the realised values are appended to the state-space model with
`.extend()` (parameters stay fixed, the filter state is updated) so each new forecast
only uses data that was available at its forecast origin.
"""
import numpy as np
import pandas as pd

from .. import config as C


def prepare_exog(hourly: pd.DataFrame, train_index: pd.DatetimeIndex) -> pd.DataFrame:
    """Measured covariates lagged by 24 h (known at origin), standardised with
    TRAINING statistics only, missing values forward-filled then zero-filled."""
    ex = hourly[C.EXOG_COLUMNS].shift(C.EXOG_LAG)
    mu = ex.loc[train_index].mean()
    sd = ex.loc[train_index].std().replace(0, 1)
    ex = (ex - mu) / sd
    ex = ex.ffill().fillna(0.0)
    ex.columns = [f"{c}_lag{C.EXOG_LAG}" for c in C.EXOG_COLUMNS]
    return ex


def fit_sarimax(y_train: pd.Series, exog_train: pd.DataFrame | None = None):
    from statsmodels.tsa.statespace.sarimax import SARIMAX  # imported lazily

    model = SARIMAX(
        y_train.asfreq("h"),
        exog=None if exog_train is None else exog_train.asfreq("h"),
        order=C.SARIMAX_ORDER,
        seasonal_order=C.SARIMAX_SEASONAL_ORDER,
        enforce_stationarity=False,
        enforce_invertibility=False,
    )
    return model.fit(disp=False, maxiter=C.SARIMAX_MAXITER)


def rolling_sarimax(result, y_test: pd.Series, exog_test: pd.DataFrame | None = None,
                    horizon: int = C.HORIZON) -> pd.Series:
    preds = []
    current = result
    for s in range(0, len(y_test), horizon):
        block = y_test.iloc[s:s + horizon].asfreq("h")      # explicit hourly frequency
        ex_block = None if exog_test is None else exog_test.loc[block.index].asfreq("h")
        fc = current.get_forecast(steps=len(block), exog=ex_block)
        preds.extend(fc.predicted_mean.to_numpy())
        current = current.extend(endog=block, exog=ex_block)   # reveal actuals AFTER forecasting
    return pd.Series(preds, index=y_test.index, name="sarimax")
