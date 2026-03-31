# Climate Change Prediction using Time Series Analysis

A portfolio-ready machine learning project for forecasting long-term climate trends using ARIMA-based time series modeling.

## Features
- Historical climate trend preprocessing with pandas and NumPy
- ARIMA forecasting pipeline for temperature anomaly prediction
- Model evaluation using MAE and RMSE
- Automatic train-test split based on forecast horizon
- Visualization of observed values, test forecasts, and future predictions
- GitHub-ready project structure with sample dataset

## Project Structure
```text
climate-change-prediction-time-series-analysis/
|-- data/
|   `-- climate_temperature_anomaly.csv
|-- outputs/
|-- src/
|   |-- __init__.py
|   |-- config.py
|   |-- data_loader.py
|   |-- preprocessing.py
|   |-- forecasting.py
|   |-- evaluate.py
|   |-- visualize.py
|   `-- train.py
|-- requirements.txt
|-- .gitignore
`-- README.md
```

## Setup
```bash
python -m venv .venv
source .venv/bin/activate  # Linux / Mac
pip install -r requirements.txt
```

## Run forecasting pipeline
```bash
python -m src.train
```

## Evaluate saved metrics
```bash
python -m src.evaluate
```

## Dataset Schema
The sample dataset includes:
- `date`
- `temperature_anomaly`
- `co2_ppm`
- `sea_level_mm`

## Notes
- The included dataset is synthetic but realistic enough for demonstration and pipeline testing.
- Replace `data/climate_temperature_anomaly.csv` with your own historical climate dataset for research-grade results.
