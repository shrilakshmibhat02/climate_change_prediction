import pandas as pd
from statsmodels.tsa.arima.model import ARIMA


def fit_arima(series: pd.Series, order=(5, 1, 1)):
    model = ARIMA(series, order=order)
    return model.fit()


def forecast_series(model, steps: int, start_index=None):
    forecast = model.forecast(steps=steps)
    if start_index is not None:
        forecast.index = start_index
    return forecast
