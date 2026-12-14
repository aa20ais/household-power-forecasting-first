import numpy as np
import pandas as pd

from household_power import config as C
from household_power import data as D


def test_fill_short_gaps_only_fills_short_gaps():
    idx = pd.date_range("2010-01-01", periods=30, freq="h")
    s = pd.Series(np.arange(30.0), index=idx)
    s.iloc[5:7] = np.nan        # 2-hour gap  -> filled
    s.iloc[15:20] = np.nan      # 5-hour gap  -> kept
    out = D.fill_short_gaps(s)
    assert out.iloc[5:7].notna().all()
    assert out.iloc[15:20].isna().all()


def test_split_is_chronological_and_has_requested_length():
    idx = pd.date_range("2010-01-01", periods=24 * 100, freq="h")
    d = pd.DataFrame({C.TARGET: 1.0}, index=idx)
    train, test = D.train_test_split(d)
    assert len(test) == C.TEST_STEPS
    assert train.index.max() < test.index.min()
    assert len(train) + len(test) == len(d)


def test_processed_test_target_has_no_missing_values():
    f = C.PATHS.processed / "hourly_clean.csv"
    if not f.exists():
        return          # data not generated yet
    d = pd.read_csv(f, index_col=0, parse_dates=True)
    _, test = D.train_test_split(d)
    assert test[C.TARGET].notna().all()


def test_longest_contiguous_segment_preserves_hourly_spacing():
    idx = pd.date_range("2010-01-01", periods=20, freq="h")
    s = pd.Series(np.arange(20.0), index=idx)
    s.iloc[5:8] = np.nan
    s.iloc[14] = np.nan
    out = D.longest_contiguous_segment(s)
    assert out.notna().all()
    assert (out.index.to_series().diff().dropna() == pd.Timedelta(hours=1)).all()
    assert len(out) == 6
