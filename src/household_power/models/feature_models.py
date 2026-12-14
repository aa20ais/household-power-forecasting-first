"""Feature-based model: HistGradientBoostingRegressor with recursive 24 h forecasts.

Design (important for leakage control):
* static features (calendar, lagged covariates) come from the vectorised table;
* dynamic features (target lags / rolling stats) are recomputed step by step from a
  working array that contains ACTUALS before the forecast origin and the model's own
  PREDICTIONS inside the current 24 h block. Actuals of the block are only inserted
  after the block has been forecast.
"""
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.inspection import permutation_importance

from .. import config as C
from ..evaluation import mae
from ..features import build_feature_table

def make_model() -> HistGradientBoostingRegressor:
    return HistGradientBoostingRegressor(
        max_iter=100, max_leaf_nodes=15, learning_rate=0.08,
        l2_regularization=1.0, random_state=C.RANDOM_STATE,
    )


def fit_feature_model(hourly: pd.DataFrame, feature_set: str, train_end: pd.Timestamp):
    """Fit on rows with timestamp <= train_end (inclusive). Returns (model, columns)."""
    X = build_feature_table(hourly, feature_set)
    y = hourly[C.TARGET]
    mask = (X.index <= train_end) & y.notna().to_numpy()
    model = make_model()
    model.fit(X.loc[mask], y.loc[mask])
    return model, list(X.columns)


def _dynamic_row(y: np.ndarray, pos: int) -> dict:
    row = {}
    for k in C.LAGS:
        row[f"lag_{k}"] = y[pos - k] if pos - k >= 0 else np.nan
    for w in C.ROLLING_WINDOWS:
        win = y[max(0, pos - w):pos]
        win = win[~np.isnan(win)]
        need = max(2, w // 2)
        row[f"roll_mean_{w}"] = win.mean() if len(win) >= need else np.nan
        row[f"roll_std_{w}"] = win.std(ddof=1) if len(win) >= need else np.nan
    return row


def rolling_forecast(model, columns, hourly: pd.DataFrame, feature_set: str,
                     eval_index: pd.DatetimeIndex, horizon: int = C.HORIZON) -> pd.Series:
    """Recursive rolling-origin forecast of `eval_index` in blocks of `horizon` hours."""
    X_static = build_feature_table(hourly, feature_set)
    pos_of = {t: i for i, t in enumerate(hourly.index)}
    actual = hourly[C.TARGET].to_numpy(dtype=float)
    first = pos_of[eval_index[0]]

    work = actual.copy()
    work[first:] = np.nan                      # nothing from the future is visible

    preds = []
    for s in range(0, len(eval_index), horizon):
        block = eval_index[s:s + horizon]
        for t in block:
            pos = pos_of[t]
            row = X_static.loc[t].to_dict()
            row.update(_dynamic_row(work, pos))
            x = pd.DataFrame([row])[columns]
            p = float(model.predict(x)[0])
            preds.append(p)
            work[pos] = p                      # recursive: feed prediction back
        for t in block:                        # block finished -> reveal actuals
            work[pos_of[t]] = actual[pos_of[t]]
    return pd.Series(preds, index=eval_index)


def select_feature_set(hourly: pd.DataFrame, train_end: pd.Timestamp,
                       candidates=("base", "measured"), val_days: int = C.VAL_DAYS):
    """Choose the feature set on a validation window INSIDE the training data."""
    val_len = val_days * C.HORIZON
    train_idx = hourly.index[hourly.index <= train_end]
    val_index = train_idx[-val_len:]
    fit_end = val_index[0] - pd.Timedelta(hours=1)
    rows = []
    for fs in candidates:
        model, cols = fit_feature_model(hourly, fs, fit_end)
        pred = rolling_forecast(model, cols, hourly, fs, val_index)
        ok = hourly[C.TARGET].loc[val_index].notna()
        rows.append({"feature_set": fs,
                     "val_MAE": mae(hourly[C.TARGET].loc[val_index][ok], pred[ok])})
    table = pd.DataFrame(rows).sort_values("val_MAE").reset_index(drop=True)
    return table.loc[0, "feature_set"], table


def feature_importance(hourly: pd.DataFrame, feature_set: str, train_end: pd.Timestamp,
                       val_days: int = C.VAL_DAYS, n_repeats: int = 5) -> pd.DataFrame:
    """Permutation importance on the validation window (one-step features)."""
    val_len = val_days * C.HORIZON
    idx = hourly.index[hourly.index <= train_end]
    val_index = idx[-val_len:]
    fit_end = val_index[0] - pd.Timedelta(hours=1)
    model, cols = fit_feature_model(hourly, feature_set, fit_end)
    X = build_feature_table(hourly, feature_set).loc[val_index]
    y = hourly[C.TARGET].loc[val_index]
    ok = y.notna()
    r = permutation_importance(model, X[ok], y[ok], n_repeats=n_repeats,
                               random_state=C.RANDOM_STATE,
                               scoring="neg_mean_absolute_error")
    return (pd.DataFrame({"feature": cols, "importance": r.importances_mean,
                          "std": r.importances_std})
            .sort_values("importance", ascending=False).reset_index(drop=True))
