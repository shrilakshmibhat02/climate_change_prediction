import json
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error

from .config import (
    OUTPUT_DIR,
    METRICS_PATH,
    FORECAST_PATH,
    MODEL_PLOT_PATH,
    FEATURE_PLOT_PATH,
    FORECAST_HORIZON,
    ARIMA_ORDER,
)
from .data_loader import load_dataset
from .forecasting import fit_arima, forecast_series
from .preprocessing import preprocess_time_series, train_test_split_series
from .visualize import plot_features, plot_forecast


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    df = load_dataset()
    processed = preprocess_time_series(df)
    plot_features(processed, FEATURE_PLOT_PATH)

    train, test = train_test_split_series(processed["temperature_anomaly"], FORECAST_HORIZON)
    model = fit_arima(train, order=ARIMA_ORDER)
    test_forecast = forecast_series(model, steps=len(test), start_index=test.index)

    mae = mean_absolute_error(test, test_forecast)
    rmse = float(np.sqrt(mean_squared_error(test, test_forecast)))

    full_model = fit_arima(processed["temperature_anomaly"], order=ARIMA_ORDER)
    future_index = pd.date_range(
        start=processed.index[-1] + pd.offsets.MonthBegin(1),
        periods=FORECAST_HORIZON,
        freq="MS",
    )
    future_forecast = forecast_series(full_model, steps=FORECAST_HORIZON, start_index=future_index)

    forecast_df = pd.DataFrame(
        {
            "date": list(test.index) + list(future_forecast.index),
            "forecast": list(test_forecast.values) + list(future_forecast.values),
            "segment": ["test_forecast"] * len(test_forecast) + ["future_forecast"] * len(future_forecast),
        }
    )
    forecast_df.to_csv(FORECAST_PATH, index=False)

    metrics = {
        "arima_order": ARIMA_ORDER,
        "forecast_horizon": FORECAST_HORIZON,
        "mae": mae,
        "rmse": rmse,
        "train_start": str(train.index.min().date()),
        "train_end": str(train.index.max().date()),
        "test_start": str(test.index.min().date()),
        "test_end": str(test.index.max().date()),
    }
    with open(METRICS_PATH, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    plot_forecast(train, test, test_forecast, future_forecast, MODEL_PLOT_PATH)

    print(json.dumps(metrics, indent=2))
    print(f"Saved forecast CSV to: {FORECAST_PATH}")
    print(f"Saved plots to: {FEATURE_PLOT_PATH} and {MODEL_PLOT_PATH}")


if __name__ == "__main__":
    main()
