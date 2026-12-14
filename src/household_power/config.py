"""Central configuration. Change settings here, nowhere else."""
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

UCI_URL = (
    "https://archive.ics.uci.edu/static/public/235/"
    "individual+household+electric+power+consumption.zip"
)
RAW_FILENAME = "household_power_consumption.txt"

RANDOM_STATE = 42
TARGET = "Global_active_power"

# Measured variables that may be used as covariates.
# Sub-metering columns are EXCLUDED on purpose: they are components of the
# total consumption, so they are almost the target itself.
EXOG_COLUMNS = ["Global_reactive_power", "Voltage", "Global_intensity"]

HORIZON = 24            # forecast horizon in hours
TEST_DAYS = 28
TEST_STEPS = TEST_DAYS * HORIZON
VAL_DAYS = 28           # validation window used for model selection (inside train)
MAX_GAP_HOURS = 3       # only gaps <= 3 hours are interpolated

LAGS = [1, 2, 3, 6, 12, 24, 48, 168]
ROLLING_WINDOWS = [3, 6, 12, 24, 168]
# Measured covariates are lagged by at least HORIZON hours so that they are
# genuinely known at the forecast origin for every step of a 24 h block.
EXOG_LAG = 24

SARIMAX_ORDER = (1, 0, 1)
SARIMAX_SEASONAL_ORDER = (1, 1, 1, 24)
SARIMAX_MAXITER = 50

CHRONOS_MODEL = "amazon/chronos-t5-tiny"
CHRONOS_CONTEXT = 512
CHRONOS_NUM_SAMPLES = 20


@dataclass
class Paths:
    root: Path = ROOT
    raw: Path = field(default_factory=lambda: ROOT / "data" / "raw")
    interim: Path = field(default_factory=lambda: ROOT / "data" / "interim")
    processed: Path = field(default_factory=lambda: ROOT / "data" / "processed")
    figures: Path = field(default_factory=lambda: ROOT / "outputs" / "figures")
    forecasts: Path = field(default_factory=lambda: ROOT / "outputs" / "forecasts")
    by_model: Path = field(default_factory=lambda: ROOT / "outputs" / "forecasts" / "by_model")
    metrics: Path = field(default_factory=lambda: ROOT / "outputs" / "metrics")
    models: Path = field(default_factory=lambda: ROOT / "outputs" / "model_objects")

    def make(self):
        for p in vars(self).values():
            if isinstance(p, Path):
                p.mkdir(parents=True, exist_ok=True)
        return self


PATHS = Paths()
