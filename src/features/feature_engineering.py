# ============================================================
# NYC Taxi Trip Duration Prediction
# Feature Engineering Module
# ============================================================


# 1. Import Libraries

import pandas as pd
import numpy as np
import logging

from src.config import (
    PICKUP_DATETIME,
    HOURS_PER_DAY,
    DAYS_PER_WEEK,
    MORNING_RUSH_START,
    MORNING_RUSH_END,
    EVENING_RUSH_START,
    EVENING_RUSH_END,
    TARGET,
    MIN_ROUTE_COUNT
)


# 2. Logger

logger = logging.getLogger(__name__)


# ============================================================
# 3. TEMPORAL FEATURE EXTRACTION
# ============================================================

def extract_temporal_features(
    df: pd.DataFrame
) -> pd.DataFrame:

    """
    Extract hour, day of week and weekend features.
    """

    df = df.copy()

    # Convert datetime

    df[PICKUP_DATETIME] = pd.to_datetime(
        df[PICKUP_DATETIME],
        errors="raise"
    )

    # Validate datetime

    if df[PICKUP_DATETIME].isna().any():

        raise ValueError(
            "Missing pickup datetime"
        )

    # Extract pickup hour

    df["pickup_hour"] = (
        df[PICKUP_DATETIME].dt.hour
    )

    # Extract day of week

    df["pickup_dayofweek"] = (
        df[PICKUP_DATETIME].dt.day_of_week
    )

    # Weekend feature

    df["is_weekend"] = (
        df["pickup_dayofweek"] >= 5
    ).astype(int)

    logger.info("Temporal features created")

    return df


# ============================================================
# 4. CYCLICAL ENCODING
# ============================================================

def create_cyclical_features(
    df: pd.DataFrame
) -> pd.DataFrame:

    """
    Create cyclical hour and day features.
    """

    df = df.copy()

    # Hour sine

    df["hour_sin"] = np.sin(
        2 * np.pi
        * df["pickup_hour"]
        / HOURS_PER_DAY
    )

    # Hour cosine

    df["hour_cos"] = np.cos(
        2 * np.pi
        * df["pickup_hour"]
        / HOURS_PER_DAY
    )

    # Day sine

    df["day_sin"] = np.sin(
        2 * np.pi
        * df["pickup_dayofweek"]
        / DAYS_PER_WEEK
    )

    # Day cosine

    df["day_cos"] = np.cos(
        2 * np.pi
        * df["pickup_dayofweek"]
        / DAYS_PER_WEEK
    )

    logger.info("Cyclical features created")

    return df


# ============================================================
# 5. RUSH HOUR FEATURE
# ============================================================

def create_rush_hour_feature(
    df: pd.DataFrame
) -> pd.DataFrame:

    """
    Identify rush hours during weekdays.
    """

    df = df.copy()

    # Morning rush hours

    morning_rush = df["pickup_hour"].between(
        MORNING_RUSH_START,
        MORNING_RUSH_END
    )

    # Evening rush hours

    evening_rush = df["pickup_hour"].between(
        EVENING_RUSH_START,
        EVENING_RUSH_END
    )

    # Weekday identification

    is_weekday = df["is_weekend"].eq(0)

    # Rush hour feature

    df["is_rush_hour"] = (
        (morning_rush | evening_rush)
        & is_weekday
    ).astype(int)

    logger.info("Rush hour feature created")

    return df
def create_geographical_features(
    df: pd.DataFrame,
    zones: pd.DataFrame
) -> pd.DataFrame:

    """
    Create geographical features using taxi zones.
    """

    df = df.copy()

    # Validate lookup columns

    required_columns = [
        "LocationID",
        "Borough"
    ]

    if not all(
        col in zones.columns
        for col in required_columns
    ):

        raise ValueError(
            "Invalid zone lookup columns"
        )

    # Validate unique LocationID

    if zones["LocationID"].duplicated().any():

        raise ValueError(
            "Duplicate LocationID detected"
        )

    # Create geographical mapping

    borough_mapping = zones.set_index(
        "LocationID"
    )["Borough"]

    # Pickup borough

    df["pickup_borough"] = (
        df["PULocationID"].map(borough_mapping)
    )

    # Dropoff borough

    df["dropoff_borough"] = (
        df["DOLocationID"].map(borough_mapping)
    )

    # Same borough feature

    df["same_borough"] = (
        df["pickup_borough"].notna()
        & df["dropoff_borough"].notna()
        & df["pickup_borough"].eq(
            df["dropoff_borough"]
        )
    ).fillna(False).astype(int)

    logger.info("Geographical features created")

    return df

from src.config import (
    DROPOFF_DATETIME,
    DATA_START_DATE,
    DATA_END_DATE,
    HISTORY_END_DATE,
    TRAIN_END_DATE,
    VALIDATION_END_DATE
)

def split_data_temporally(df: pd.DataFrame):

    """
    Split data into chronological history,
    train, validation and test datasets.
    """

    df = df.copy()

    # Convert datetime columns

    df[PICKUP_DATETIME] = pd.to_datetime(
        df[PICKUP_DATETIME],
        errors="raise"
    )

    df[DROPOFF_DATETIME] = pd.to_datetime(
        df[DROPOFF_DATETIME],
        errors="raise"
    )

    # Sort chronologically

    df = df.sort_values(
        PICKUP_DATETIME,
        kind="stable"
    )

    # Define temporal limits

    start = pd.Timestamp(DATA_START_DATE)

    history_end = pd.Timestamp(HISTORY_END_DATE)

    train_end = pd.Timestamp(TRAIN_END_DATE)

    val_end = pd.Timestamp(VALIDATION_END_DATE)

    end = pd.Timestamp(DATA_END_DATE)

    # History dataset

    history = df.loc[
        df[PICKUP_DATETIME].ge(start)
        & df[PICKUP_DATETIME].lt(history_end)
        & df[DROPOFF_DATETIME].lt(history_end)
    ].copy()

    # Training dataset

    train = df.loc[
        df[PICKUP_DATETIME].ge(history_end)
        & df[PICKUP_DATETIME].lt(train_end)
        & df[DROPOFF_DATETIME].lt(train_end)
    ].copy()

    # Validation dataset

    val = df.loc[
        df[PICKUP_DATETIME].ge(train_end)
        & df[PICKUP_DATETIME].lt(val_end)
        & df[DROPOFF_DATETIME].lt(val_end)
    ].copy()

    # Test dataset

    test = df.loc[
        df[PICKUP_DATETIME].ge(val_end)
        & df[PICKUP_DATETIME].lt(end)
    ].copy()

    logger.info(f"History rows: {len(history)}")

    logger.info(f"Train rows: {len(train)}")

    logger.info(f"Validation rows: {len(val)}")

    logger.info(f"Test rows: {len(test)}")

    return history, train, val, test


# ============================================================
# HISTORICAL ROUTE STATISTICS
# ============================================================

def build_route_statistics(
    history: pd.DataFrame
):

    """
    Calculate route statistics using historical
    taxi trips only.
    """

    history = history.copy()

    if history.empty:

        raise ValueError(
            "Historical dataset is empty"
        )

    # 1. Keep positive distances for statistics

    history["valid_distance"] = (
        history["trip_distance"].where(
            history["trip_distance"].gt(0)
        )
    )

    # 2. Calculate global statistics

    global_stats = {

        "estimated_distance":
            float(history["valid_distance"].median()),

        "historical_duration":
            float(history[TARGET].median())

    }

    if any(pd.isna(v) for v in global_stats.values()):

        raise ValueError(
            "Cannot calculate global statistics"
        )

    # 3. Calculate statistics per route

    route_stats = (

        history.groupby([
            "PULocationID",
            "DOLocationID"
        ])

        .agg(

            estimated_distance=(
                "valid_distance", "median"
            ),

            historical_duration=(
                TARGET, "median"
            ),

            route_count=(
                TARGET, "count"
            ),

            valid_distance_count=(
                "valid_distance", "count"
            )

        )

        .reset_index()

    )

    # 4. Handle insufficient historical distances

    route_stats.loc[

        route_stats["valid_distance_count"].lt(
            MIN_ROUTE_COUNT
        ),

        "estimated_distance"

    ] = global_stats["estimated_distance"]

    # 5. Handle insufficient historical durations

    route_stats.loc[

        route_stats["route_count"].lt(
            MIN_ROUTE_COUNT
        ),

        "historical_duration"

    ] = global_stats["historical_duration"]

    logger.info(
        f"Historical routes created: {len(route_stats)}"
    )

    return route_stats, global_stats
def apply_route_statistics(
    df: pd.DataFrame,
    route_stats: pd.DataFrame,
    global_stats: dict
) -> pd.DataFrame:

    """
    Apply historical route statistics to a dataset.
    """

    df = df.copy()

    # 1. Select historical features

    route_columns = [
        "PULocationID",
        "DOLocationID",
        "estimated_distance",
        "historical_duration",
        "route_count"
    ]

    # 2. Join historical statistics

    df = df.merge(

        route_stats[route_columns],

        on=[
            "PULocationID",
            "DOLocationID"
        ],

        how="left",

        validate="many_to_one"
    )

    # 3. Handle unknown routes

    df["estimated_distance"] = (
        df["estimated_distance"].fillna(
            global_stats["estimated_distance"]
        )
    )

    df["historical_duration"] = (
        df["historical_duration"].fillna(
            global_stats["historical_duration"]
        )
    )

    df["route_count"] = (
        df["route_count"]
        .fillna(0)
        .astype(int)
    )

    logger.info(
        "Historical route statistics applied"
    )

    return df

from src.config import (
    MODEL_FEATURES,
    METADATA_COLUMNS
)


def transform_features(
    df: pd.DataFrame,
    zones: pd.DataFrame,
    route_stats: pd.DataFrame,
    global_stats: dict
) -> pd.DataFrame:

    """
    Apply all feature engineering transformations.
    """

    df = extract_temporal_features(df)

    df = create_cyclical_features(df)

    df = create_rush_hour_feature(df)

    df = create_geographical_features(
        df,
        zones
    )

    df = apply_route_statistics(
        df,
        route_stats,
        global_stats
    )

    logger.info(
        "Feature transformations completed"
    )

    return df


def prepare_datasets(
    df: pd.DataFrame,
    zones: pd.DataFrame
):

    """
    Prepare train, validation and test datasets
    without data leakage.
    """

    logger.info(
        "Feature engineering pipeline started"
    )

    # 1. Temporal splitting

    history, train, val, test = (
        split_data_temporally(df)
    )

    # 2. Build historical statistics

    route_stats, global_stats = (
        build_route_statistics(history)
    )

    # 3. Transform training data

    train = transform_features(
        train,
        zones,
        route_stats,
        global_stats
    )

    # 4. Transform validation data

    val = transform_features(
        val,
        zones,
        route_stats,
        global_stats
    )

    # 5. Transform test data

    test = transform_features(
        test,
        zones,
        route_stats,
        global_stats
    )

    # 6. Select final columns

    selected_columns = (
        METADATA_COLUMNS + MODEL_FEATURES
    )

    train = train[selected_columns].copy()

    val = val[selected_columns].copy()

    test = test[selected_columns].copy()

    logger.info(
        "Feature engineering pipeline completed"
    )

    return (
        train,
        val,
        test,
        route_stats,
        global_stats
    )

import json

from pathlib import Path

from src.data.load_data import load_data

from src.config import (
    CLEANED_PREVIEW_PATH,
    ZONE_LOOKUP_PATH,
    TRAIN_PATH,
    VALIDATION_PATH,
    TEST_PATH,
    ROUTE_STATISTICS_PATH,
    GLOBAL_STATISTICS_PATH
)


def get_preview_path(path: Path) -> Path:

    """
    Create a separate output path for comparison.
    """

    return path.with_name(
        f"{path.stem}_refactored{path.suffix}"
    )


def main():

    # 1. Load cleaned datasets

    df = load_data(CLEANED_PREVIEW_PATH)

    zones = load_data(ZONE_LOOKUP_PATH)

    # 2. Execute feature engineering pipeline

    (
        train,
        val,
        test,
        route_stats,
        global_stats

    ) = prepare_datasets(df, zones)

    # 3. Validate datasets

    for name, dataset in [

        ("Train", train),
        ("Validation", val),
        ("Test", test)

    ]:

        if dataset.empty:

            raise ValueError(
                f"{name} dataset is empty"
            )

    # 4. Save CSV datasets and route statistics

    for dataset, path in [

        (train, TRAIN_PATH),

        (val, VALIDATION_PATH),

        (test, TEST_PATH),

        (route_stats, ROUTE_STATISTICS_PATH)

    ]:

        output_path = get_preview_path(path)

        output_path.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        dataset.to_csv(
            output_path,
            index=False
        )

        logger.info(
            f"File saved: {output_path.name}"
        )

    # 5. Save global statistics

    global_path = get_preview_path(
        GLOBAL_STATISTICS_PATH
    )

    global_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with open(
        global_path,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            global_stats,
            file,
            indent=4,
            allow_nan=False
        )

    # 6. Display summary

    print("\n===== FEATURE ENGINEERING SUMMARY =====")

    print("Cleaned dataset:", df.shape)

    print("Train dataset:", train.shape)

    print("Validation dataset:", val.shape)

    print("Test dataset:", test.shape)

    print("Historical routes:", len(route_stats))

    print("Total model features:", len(MODEL_FEATURES))

    print("\n===== GLOBAL STATISTICS =====")

    print(global_stats)


# ============================================================
# ENTRY POINT
# ============================================================

if __name__ == "__main__":

    logging.basicConfig(

        level=logging.INFO,

        format=(
            "%(asctime)s | "
            "%(levelname)s | "
            "%(message)s"
        )
    )

    main()