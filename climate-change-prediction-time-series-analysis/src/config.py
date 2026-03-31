from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "data" / "climate_temperature_anomaly.csv"
OUTPUT_DIR = BASE_DIR / "outputs"
METRICS_PATH = OUTPUT_DIR / "metrics.json"
FORECAST_PATH = OUTPUT_DIR / "forecast.csv"
MODEL_PLOT_PATH = OUTPUT_DIR / "forecast_plot.png"
FEATURE_PLOT_PATH = OUTPUT_DIR / "climate_features.png"
FORECAST_HORIZON = 24
ARIMA_ORDER = (5, 1, 1)
