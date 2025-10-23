import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from chronos import ChronosPipeline  # <-- official API

def chronos_forecast(series: pd.Series,
                     horizon: int = 28,
                     model_id: str = "amazon/chronos-t5-small", 
                     samples: int = 100) -> pd.Series:
    """
    Forecast future points using Chronos (official pipeline).
    Returns a pd.Series of length=horizon with a daily index.
    """
    # Load pipeline (auto CPU/GPU)
    pipe = ChronosPipeline.from_pretrained(
        model_id,
        device_map="auto",
        torch_dtype="auto",
    )

    # context = 1D float32 numpy array
    context = series.values.astype("float32")

    # predict -> shape: (num_samples, horizon)
    preds = pipe.predict(
        context=context,
        prediction_length=horizon,
        num_samples=samples
    )
    # take mean across samples
    mean_forecast = np.asarray(preds).mean(axis=0)

    # build future date index (daily by default)
    last_idx = series.index[-1]
    freq = series.index.freqstr or "D"
    future_index = pd.date_range(last_idx + pd.tseries.frequencies.to_offset(freq),
                                 periods=horizon, freq=freq)

    return pd.Series(mean_forecast, index=future_index, name="forecast")


def plot_forecast(history: pd.Series, forecast: pd.Series, title: str = "Sales Forecast (Chronos)"):
    plt.figure()
    history.plot(label="history")
    forecast.plot(label="forecast")
    plt.legend()
    plt.title(title)
    plt.xlabel("date")
    plt.ylabel("value")
    plt.tight_layout()
    plt.show()
