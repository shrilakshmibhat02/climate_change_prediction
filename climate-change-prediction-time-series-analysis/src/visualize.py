import matplotlib.pyplot as plt
import pandas as pd
from pathlib import Path


def plot_features(df: pd.DataFrame, output_path: Path):
    plt.figure(figsize=(11, 6))
    plt.plot(df.index, df["temperature_anomaly"], label="Temperature anomaly")
    plt.plot(df.index, df["co2_ppm"] / 100, label="CO2 ppm / 100")
    plt.plot(df.index, df["sea_level_mm"] / 10, label="Sea level mm / 10")
    plt.title("Climate Trend Features")
    plt.xlabel("Date")
    plt.ylabel("Scaled Value")
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()


def plot_forecast(train, test, test_forecast, future_forecast, output_path: Path):
    plt.figure(figsize=(12, 6))
    plt.plot(train.index, train.values, label="Train")
    plt.plot(test.index, test.values, label="Test")
    plt.plot(test_forecast.index, test_forecast.values, label="Forecast on test")
    plt.plot(future_forecast.index, future_forecast.values, label="Future forecast")
    plt.title("Temperature Anomaly Forecast")
    plt.xlabel("Date")
    plt.ylabel("Temperature anomaly")
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()
