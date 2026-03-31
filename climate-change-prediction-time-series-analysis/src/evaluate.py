import json
from pathlib import Path
from .config import METRICS_PATH, FORECAST_PATH


def main():
    if METRICS_PATH.exists():
        print(METRICS_PATH.read_text(encoding="utf-8"))
    else:
        print("Metrics file not found. Run training first.")

    if FORECAST_PATH.exists():
        print(f"Forecast file saved at: {FORECAST_PATH}")
    else:
        print("Forecast CSV not found.")


if __name__ == "__main__":
    main()
