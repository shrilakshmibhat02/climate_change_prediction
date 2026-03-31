import pandas as pd
from .config import DATA_PATH


def load_dataset(path=DATA_PATH):
    df = pd.read_csv(path)
    required_columns = {"date", "temperature_anomaly", "co2_ppm", "sea_level_mm"}
    missing = required_columns - set(df.columns)
    if missing:
        raise ValueError(f"Dataset is missing required columns: {missing}")
    df["date"] = pd.to_datetime(df["date"])
    return df.sort_values("date").reset_index(drop=True)
