"""Download, load, clean and resample the UCI household power data."""
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

from . import config as C


def find_raw_file(raw_dir: Path = C.PATHS.raw, extra_zip: str | None = None) -> Path:
    """Return the path of household_power_consumption.txt.

    Order of attempts:
      1. the .txt already exists in data/raw (searched recursively)
      2. a .zip in data/raw (or `extra_zip`) is extracted
      3. the zip is downloaded from the UCI repository
    """
    raw_dir = Path(raw_dir)
    raw_dir.mkdir(parents=True, exist_ok=True)

    hits = list(raw_dir.rglob(C.RAW_FILENAME))
    if hits:
        return hits[0]

    zips = [Path(extra_zip)] if extra_zip else []
    zips += sorted(raw_dir.glob("*.zip"))
    zips = [z for z in zips if z.exists()]

    if not zips:
        target = raw_dir / "individual_household_electric_power_consumption.zip"
        print(f"Downloading dataset from UCI to {target} ...")
        urllib.request.urlretrieve(C.UCI_URL, target)
        zips = [target]

    with zipfile.ZipFile(zips[0]) as z:
        z.extractall(raw_dir)
    hits = list(raw_dir.rglob(C.RAW_FILENAME))
    if not hits:
        raise FileNotFoundError(f"{C.RAW_FILENAME} not found inside {zips[0]}")
    return hits[0]


def load_minute_data(path: Path) -> pd.DataFrame:
    """Read the one-minute file, parse timestamp, '?' -> NaN."""
    df = pd.read_csv(path, sep=";", na_values=["?", ""], low_memory=False)
    df["datetime"] = pd.to_datetime(
        df["Date"] + " " + df["Time"], format="%d/%m/%Y %H:%M:%S", errors="coerce"
    )
    df = df.drop(columns=["Date", "Time"]).dropna(subset=["datetime"])
    df = df.set_index("datetime").sort_index()
    df = df.apply(pd.to_numeric, errors="coerce")
    df = df[~df.index.duplicated(keep="first")]
    return df


def to_hourly(minute_df: pd.DataFrame) -> pd.DataFrame:
    """Hourly mean of the one-minute data (NaN-aware)."""
    return minute_df.resample("h").mean()


def fill_short_gaps(series: pd.Series, max_gap: int = C.MAX_GAP_HOURS) -> pd.Series:
    """Linear-in-time interpolation of gaps of at most `max_gap` hours only.

    Longer gaps (e.g. holidays / outages) stay NaN so we never invent long
    stretches of data.
    """
    series = series.copy()
    missing = series.isna()
    group_id = missing.ne(missing.shift()).cumsum()
    gap_len = missing.groupby(group_id).transform("sum")
    short = missing & (gap_len <= max_gap)
    interp = series.interpolate(method="time", limit_area="inside")
    series.loc[short] = interp.loc[short]
    return series



def longest_contiguous_segment(series: pd.Series) -> pd.Series:
    """Return the longest non-missing run with uninterrupted hourly timestamps.

    ACF/PACF and stationarity tests assume equally spaced observations. Dropping
    missing rows from the full series would make observations on opposite sides
    of a long outage appear adjacent, so diagnostics use one continuous run.
    """
    s = series.sort_index()
    valid_positions = np.flatnonzero(s.notna().to_numpy())
    if len(valid_positions) == 0:
        return s.iloc[0:0]

    # Split whenever valid observations are separated by a missing row or a
    # timestamp gap other than exactly one hour.
    valid_times = s.index[valid_positions]
    breaks = np.flatnonzero(
        (np.diff(valid_positions) != 1)
        | (np.asarray(valid_times[1:] - valid_times[:-1]) != np.timedelta64(1, "h"))
    ) + 1
    runs = np.split(valid_positions, breaks)
    longest = max(runs, key=len)
    return s.iloc[longest[0]:longest[-1] + 1]

def clean_hourly(hourly: pd.DataFrame) -> pd.DataFrame:
    """Fill short gaps in every column (target AND covariates)."""
    out = hourly.copy()
    for col in out.columns:
        out[col] = fill_short_gaps(out[col])
    return out


def missing_periods(series: pd.Series) -> pd.DataFrame:
    """Table of consecutive missing hours (start, end, length)."""
    idx = series.index[series.isna()]
    if len(idx) == 0:
        return pd.DataFrame(columns=["Start", "End", "Missing Hours"])
    s = pd.Series(idx)
    grp = (s.diff() != pd.Timedelta(hours=1)).cumsum()
    out = s.groupby(grp).agg(["min", "max", "count"])
    out.columns = ["Start", "End", "Missing Hours"]
    return out.reset_index(drop=True)


def train_test_split(hourly: pd.DataFrame, test_steps: int = C.TEST_STEPS):
    """Chronological split: the final `test_steps` hours are the test set."""
    test_start = hourly.index.max() - pd.Timedelta(hours=test_steps - 1)
    train = hourly.loc[hourly.index < test_start].copy()
    test = hourly.loc[hourly.index >= test_start].copy()
    return train, test


def load_hourly_dataset(raw_dir: Path = C.PATHS.raw, extra_zip: str | None = None,
                        cache: bool = True) -> pd.DataFrame:
    """Full data step: raw -> hourly -> short-gap cleaned. Cached as parquet/csv."""
    C.PATHS.make()
    cache_file = C.PATHS.processed / "hourly_clean.csv"
    if cache and cache_file.exists():
        return pd.read_csv(cache_file, index_col=0, parse_dates=True).asfreq("h")
    path = find_raw_file(raw_dir, extra_zip)
    minute = load_minute_data(path)
    hourly = clean_hourly(to_hourly(minute))
    # Always go through the CSV so that a first run and later (cached) runs see
    # bit-identical data => identical model results.
    hourly.to_csv(cache_file)
    return pd.read_csv(cache_file, index_col=0, parse_dates=True).asfreq("h")
