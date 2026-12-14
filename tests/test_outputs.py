import pandas as pd
import pytest

from household_power import config as C


def test_saved_forecasts_have_test_length_and_no_nans():
    f = C.PATHS.forecasts / "all_forecasts.csv"
    if not f.exists():
        pytest.skip("run the pipeline first")
    d = pd.read_csv(f, index_col=0, parse_dates=True)
    assert len(d) == C.TEST_STEPS
    assert d.notna().all().all()
    assert "actual" in d.columns
