# %% 1. Import Libraries

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from pathlib import Path

BASE_DIR = Path.cwd()

if BASE_DIR.name == "notebooks":
    BASE_DIR = BASE_DIR.parent

df = pd.read_csv(
    BASE_DIR / "data" / "processed" / "nyc_taxi_cleaned.csv",
    parse_dates=[
        "tpep_pickup_datetime",
        "tpep_dropoff_datetime"
    ]
)

zones = pd.read_csv(
    BASE_DIR / "data" / "raw" / "taxi_zone_lookup.csv"
)

print(df.shape)

# %% 2. Temporal Features

df["pickup_hour"] = (
    df["tpep_pickup_datetime"].dt.hour
)

df["pickup_dayofweek"] = (
    df["tpep_pickup_datetime"].dt.dayofweek
)

df["pickup_day"] = (
    df["tpep_pickup_datetime"].dt.day
)

df["pickup_month"] = (
    df["tpep_pickup_datetime"].dt.month
)


# %% 3. Weekend Feature

df["is_weekend"] = (
    df["pickup_dayofweek"] >= 5
).astype(int)

print(df[[
    "pickup_dayofweek",
    "is_weekend"
]].head())



# %% 4. Rush Hour Feature

morning_rush = df["pickup_hour"].between(7, 9)

evening_rush = df["pickup_hour"].between(16, 19)

df["is_rush_hour"] = (
    (morning_rush | evening_rush)
    & (df["is_weekend"] == 0)
).astype(int)


# %% 5. Cyclical Encoding

df["hour_sin"] = np.sin(
    2 * np.pi * df["pickup_hour"] / 24
)

df["hour_cos"] = np.cos(
    2 * np.pi * df["pickup_hour"] / 24
)

df["day_sin"] = np.sin(
    2 * np.pi * df["pickup_dayofweek"] / 7
)

df["day_cos"] = np.cos(
    2 * np.pi * df["pickup_dayofweek"] / 7
)


# %% 6. Borough Features

borough_mapping = zones.set_index(
    "LocationID"
)["Borough"]

df["pickup_borough"] = (
    df["PULocationID"].map(borough_mapping)
)

df["dropoff_borough"] = (
    df["DOLocationID"].map(borough_mapping)
)


# %% 7. Same Borough Feature

df["same_borough"] = (
    df["pickup_borough"] == df["dropoff_borough"]
).astype(int)


# %% 8. Airport Features

airport_zones = zones.loc[
    zones["Zone"].str.contains(
        "Airport", case=False, na=False
    ),
    "LocationID"
].tolist()

df["pickup_airport"] = (
    df["PULocationID"].isin(airport_zones)
).astype(int)

df["dropoff_airport"] = (
    df["DOLocationID"].isin(airport_zones)
).astype(int)


# %% 9. Temporal Split

pickup = df["tpep_pickup_datetime"]
dropoff = df["tpep_dropoff_datetime"]

history = df[
    (pickup < "2025-01-08")
    & (dropoff < "2025-01-08")
].copy()

train = df[
    (pickup >= "2025-01-08")
    & (pickup < "2025-01-22")
    & (dropoff < "2025-01-22")
].copy()

val = df[
    (pickup >= "2025-01-22")
    & (pickup < "2025-01-26")
    & (dropoff < "2025-01-26")
].copy()

test = df[
    pickup >= "2025-01-26"
].copy()

print("History:", history.shape)
print("Train:", train.shape)
print("Validation:", val.shape)
print("Test:", test.shape)


# %% 10. Historical Route Statistics

history["valid_distance"] = (
    history["trip_distance"]
    .where(history["trip_distance"] > 0)
)

route_stats = history.groupby(
    ["PULocationID", "DOLocationID"]
).agg(
    estimated_distance=("valid_distance", "median"),
    historical_duration=("trip_duration_minutes", "median"),
    route_count=("trip_duration_minutes", "count"),
    distance_count=("valid_distance", "count")
).reset_index()

print(route_stats.head())


# %% 11. Historical Feature Reliability

route_stats.loc[
    route_stats["route_count"] < 5,
    "historical_duration"
] = np.nan

route_stats.loc[
    route_stats["distance_count"] < 5,
    "estimated_distance"
] = np.nan

global_distance = history["valid_distance"].median()

global_duration = history[
    "trip_duration_minutes"
].median()


# %% 12. Apply Historical Features

def add_historical_features(data):

    route_keys = ["PULocationID", "DOLocationID"]
    historical_columns = route_stats.columns.difference(route_keys)

    data = data.drop(columns=historical_columns, errors="ignore")
    data = data.merge(
        route_stats,
        on=route_keys,
        how="left",
        validate="many_to_one"
    )

    data["estimated_distance"] = (
        data["estimated_distance"]
        .fillna(global_distance)
    )

    data["historical_duration"] = (
        data["historical_duration"]
        .fillna(global_duration)
    )

    data["route_count"] = (
        data["route_count"].fillna(0)
    )

    return data


train = add_historical_features(train)
val = add_historical_features(val)
test = add_historical_features(test)


# %% 13. Feature Selection

features = [
    "PULocationID",
    "DOLocationID",
    "pickup_borough",
    "dropoff_borough",
    "hour_sin",
    "hour_cos",
    "day_sin",
    "day_cos",
    "is_weekend",
    "is_rush_hour",
    "same_borough",
    "pickup_airport",
    "dropoff_airport",
    "estimated_distance",
    "historical_duration",
    "route_count"
]

target = "trip_duration_minutes"

metadata = ["tpep_pickup_datetime"]

final_columns = metadata + features + [target]

train_final = train[final_columns].copy()
val_final = val[final_columns].copy()
test_final = test[final_columns].copy()

print(train_final.head())


# %% 14. Export Datasets

PROCESSED_DIR = BASE_DIR / "data" / "processed"

train_final.to_csv(
    PROCESSED_DIR / "train.csv",
    index=False
)

val_final.to_csv(
    PROCESSED_DIR / "validation.csv",
    index=False
)

test_final.to_csv(
    PROCESSED_DIR / "test.csv",
    index=False
)

print("Feature Engineering completed.")

# %% 15. Save Feature Artifacts

import json

FEATURES_DIR = BASE_DIR / "models" / "features"

FEATURES_DIR.mkdir(
    parents=True,
    exist_ok=True
)

route_stats.to_csv(
    FEATURES_DIR / "route_statistics.csv",
    index=False
)

with open(
    FEATURES_DIR / "global_statistics.json", "w"
) as file:

    json.dump({
        "global_distance": float(global_distance),
        "global_duration": float(global_duration)
    }, file, indent=4)