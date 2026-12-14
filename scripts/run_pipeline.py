"""Run the full analysis:  python scripts/run_pipeline.py [options]

Examples
  python scripts/run_pipeline.py                      # everything
  python scripts/run_pipeline.py --stages benchmarks feature   # subset
  python scripts/run_pipeline.py --stages sarimax --no-eda      # target-only SARIMAX
  python scripts/run_pipeline.py --stages sarimax_exog --no-eda # SARIMAX with covariates
  python scripts/run_pipeline.py --stages foundation  # only Chronos (needs GPU/CPU + torch)
  python scripts/run_pipeline.py --stages evaluate    # only recombine saved forecasts
  python scripts/run_pipeline.py --zip /path/to/individual_household_electric_power_consumption.zip
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from household_power import config as C  # noqa: E402
from household_power import pipeline      # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stages", nargs="+", default=pipeline.ALL_STAGES,
                    choices=pipeline.ALL_STAGES + ["evaluate"],
                    help="stages to (re)compute; evaluation always runs at the end")
    ap.add_argument("--zip", default=None, help="path to the UCI zip (otherwise downloaded)")
    ap.add_argument("--chronos-model", default=C.CHRONOS_MODEL)
    ap.add_argument("--no-eda", action="store_true", help="skip EDA figures")
    a = ap.parse_args()
    stages = [s for s in a.stages if s != "evaluate"]
    pipeline.run(stages, a.zip, a.chronos_model, make_eda=not a.no_eda)


if __name__ == "__main__":
    main()
