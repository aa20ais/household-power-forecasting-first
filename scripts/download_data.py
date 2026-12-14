"""Download / unpack the UCI dataset into data/raw/."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from household_power import data  # noqa: E402

if __name__ == "__main__":
    zip_arg = sys.argv[1] if len(sys.argv) > 1 else None
    print("Raw file:", data.find_raw_file(extra_zip=zip_arg))
