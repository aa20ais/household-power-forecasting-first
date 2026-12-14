"""Forecast the 24 hours after the last observation in the dataset.

Run after the main pipeline:  python scripts/forecast_future.py
It reuses the gradient boosting model ('base' features) and refits it on all data.
The shaded 80 % band uses the saved test-period errors for each hour of day.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import pandas as pd

from household_power import config as C
from household_power import data as D
from household_power.models import feature_models as F


def main():
    hourly = D.load_hourly_dataset()
    index = pd.date_range(hourly.index[-1] + pd.Timedelta(hours=1), periods=C.HORIZON, freq="h")
    model, cols = F.fit_feature_model(hourly, "base", hourly.index[-1])
    point = F.rolling_forecast(model, cols, hourly.reindex(hourly.index.append(index)), "base", index)

    saved = pd.read_csv(C.PATHS.forecasts / "all_forecasts.csv", index_col=0, parse_dates=True)
    err = saved["actual"] - saved["feature_model"]
    q = err.groupby(err.index.hour).quantile([0.1, 0.9]).unstack()

    out = pd.DataFrame({"forecast_kW": point}, index=index)
    out["lower_80"] = (point.to_numpy() + q.loc[index.hour, 0.1].to_numpy()).clip(min=0)
    out["upper_80"] = point.to_numpy() + q.loc[index.hour, 0.9].to_numpy()
    out.index.name = "datetime"
    out.to_csv(C.PATHS.forecasts / "future_24h.csv")

    hist = hourly[C.TARGET].iloc[-72:]
    fig, ax = plt.subplots(figsize=(7, 3))
    ax.plot(hist.index, hist, color="black", lw=1, label="Observed")
    ax.plot(out.index, out["forecast_kW"], color="#d62728", label="Forecast")
    ax.fill_between(out.index, out["lower_80"], out["upper_80"], color="#d62728", alpha=0.2,
                    label="Approx. 80 % band")
    ax.set(xlabel="Date (2010)", ylabel="Active power (kW)",
           ylim=(0, max(hist.max(), out["upper_80"].max()) * 1.25))
    ax.xaxis.set_major_locator(mdates.DayLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%d %b"))
    ax.grid(alpha=0.3)
    ax.legend(ncol=3, loc="upper left", fontsize=8)
    fig.tight_layout()
    fig.savefig(C.PATHS.figures / "future_forecast.png", dpi=220)

    print(out.round(3).to_string())
    print(f"Total: {out['forecast_kW'].sum():.1f} kWh")


if __name__ == "__main__":
    main()
