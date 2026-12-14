"""Zero-shot Chronos forecasts (target-only, no covariates, no fine-tuning).

Chronos receives the most recent `context_len` hourly observations before each forecast
origin and returns the median of its sampled forecasts for the next 24 hours.
"""
import numpy as np
import pandas as pd

from .. import config as C


def load_chronos(model_name: str = C.CHRONOS_MODEL):
    import torch
    from chronos import ChronosPipeline

    use_cuda = torch.cuda.is_available()
    return ChronosPipeline.from_pretrained(
        model_name,
        device_map="cuda" if use_cuda else "cpu",
        torch_dtype=torch.bfloat16 if use_cuda else torch.float32,
    )


def _median_forecast(pipeline, context, horizon: int) -> np.ndarray:
    import torch

    try:   # newer chronos-forecasting versions
        q, _ = pipeline.predict_quantiles(context=context, prediction_length=horizon,
                                          quantile_levels=[0.5])
        return q[0, :, 0].float().cpu().numpy()
    except (AttributeError, TypeError):
        samples = pipeline.predict(context, prediction_length=horizon,
                                   num_samples=C.CHRONOS_NUM_SAMPLES)
        return samples.float().median(dim=1).values[0].cpu().numpy()


def rolling_chronos(pipeline, series: pd.Series, test_index: pd.DatetimeIndex,
                    horizon: int = C.HORIZON, context_len: int = C.CHRONOS_CONTEXT,
                    verbose: bool = True) -> pd.Series:
    import torch

    torch.manual_seed(C.RANDOM_STATE)
    preds = []
    n_blocks = int(np.ceil(len(test_index) / horizon))
    for b, s in enumerate(range(0, len(test_index), horizon), 1):
        fidx = test_index[s:s + horizon]
        history = series.loc[: fidx[0] - pd.Timedelta(hours=1)]
        ctx = torch.tensor(history.iloc[-context_len:].to_numpy(dtype="float32"))
        preds.extend(_median_forecast(pipeline, ctx, len(fidx)))
        if verbose:
            print(f"  Chronos block {b}/{n_blocks}")
    return pd.Series(preds, index=test_index, name="foundation_model")
