import pandas as pd


def preprocess_time_series(df: pd.DataFrame) -> pd.DataFrame:
    processed = df.copy()
    processed = processed.sort_values("date").drop_duplicates(subset=["date"])
    processed = processed.set_index("date").asfreq("MS")
    processed[["temperature_anomaly", "co2_ppm", "sea_level_mm"]] = processed[
        ["temperature_anomaly", "co2_ppm", "sea_level_mm"]
    ].interpolate(method="linear")
    processed = processed.dropna()
    return processed


def train_test_split_series(series: pd.Series, horizon: int):
    if len(series) <= horizon:
        raise ValueError("Series is too short for the requested forecast horizon.")
    train = series.iloc[:-horizon]
    test = series.iloc[-horizon:]
    return train, test
