"""Re-run only the evaluation + figures from the saved forecasts in outputs/forecasts/by_model/."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from household_power import pipeline  # noqa: E402

if __name__ == "__main__":
    pipeline.run(stages=[], make_eda=False)
