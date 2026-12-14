"""Save the engineered feature table (data/processed/features_<set>.csv) for inspection."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from household_power import config as C, data, features  # noqa: E402

if __name__ == "__main__":
    hourly = data.load_hourly_dataset()
    for fs in ["base", "measured"]:
        X = features.build_feature_table(hourly, fs)
        X.join(hourly[C.TARGET]).to_csv(C.PATHS.processed / f"features_{fs}.csv")
        print(fs, X.shape)
