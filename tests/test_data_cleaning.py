import pandas as pd
import pytest

from src.data.data_cleaning import (
    remove_duplicates,
    convert_datetime,
    calculate_duration,
    filter_invalid_trips,
    filter_data_period,
    filter_invalid_distances,
    filter_invalid_zones,
    handle_outliers,
    clean_data
)


# ============================================================
# TEST 1 - REMOVE DUPLICATES
# ============================================================

def test_remove_duplicates():

    df = pd.DataFrame({
        "PULocationID": [10, 10, 20],
        "duration": [15, 15, 25]
    })

    result = remove_duplicates(df)

    assert len(result) == 2

    assert result.duplicated().sum() == 0


# ============================================================
# TEST 2 - NO DUPLICATES
# ============================================================

def test_no_duplicates():

    df = pd.DataFrame({
        "PULocationID": [10, 20, 30],
        "duration": [15, 25, 12]
    })

    result = remove_duplicates(df)

    pd.testing.assert_frame_equal(result, df)


# ============================================================
# TEST 3 - CONVERT DATETIME
# ============================================================

def test_convert_datetime():

    df = pd.DataFrame({
        "tpep_pickup_datetime": [
            "2025-01-15 08:30:00"
        ],
        "tpep_dropoff_datetime": [
            "2025-01-15 09:00:00"
        ]
    })

    result = convert_datetime(df)

    assert pd.api.types.is_datetime64_any_dtype(
        result["tpep_pickup_datetime"]
    )

    assert pd.api.types.is_datetime64_any_dtype(
        result["tpep_dropoff_datetime"]
    )


# ============================================================
# TEST 4 - INVALID DATETIME
# ============================================================

def test_invalid_datetime():

    df = pd.DataFrame({
        "tpep_pickup_datetime": [
            "invalid_date"
        ],
        "tpep_dropoff_datetime": [
            "2025-01-15 09:00:00"
        ]
    })

    result = convert_datetime(df)

    assert pd.isna(
        result["tpep_pickup_datetime"].iloc[0]
    )


# ============================================================
# TEST 5 - CALCULATE DURATION
# ============================================================

def test_calculate_duration():

    df = pd.DataFrame({
        "tpep_pickup_datetime": [
            "2025-01-15 08:30:00"
        ],
        "tpep_dropoff_datetime": [
            "2025-01-15 08:55:00"
        ]
    })

    df = convert_datetime(df)

    result = calculate_duration(df)

    assert result[
        "trip_duration_minutes"
    ].iloc[0] == 25


# ============================================================
# TEST 6 - DURATION ACROSS MIDNIGHT
# ============================================================

def test_duration_across_midnight():

    df = pd.DataFrame({
        "tpep_pickup_datetime": [
            "2025-01-15 23:50:00"
        ],
        "tpep_dropoff_datetime": [
            "2025-01-16 00:20:00"
        ]
    })

    df = convert_datetime(df)

    result = calculate_duration(df)

    assert result[
        "trip_duration_minutes"
    ].iloc[0] == 30


# ============================================================
# TEST 7 - INVALID TRIPS
# ============================================================

def test_filter_invalid_trips():

    df = pd.DataFrame({

        "tpep_pickup_datetime": [
            "2025-01-15 08:30:00",
            "2025-01-15 08:30:00",
            "2025-01-15 08:30:00",
            "invalid_date"
        ],

        "tpep_dropoff_datetime": [
            "2025-01-15 08:55:00",
            "2025-01-15 08:30:00",
            "2025-01-15 08:20:00",
            "2025-01-15 08:55:00"
        ]
    })

    df = convert_datetime(df)

    df = calculate_duration(df)

    result = filter_invalid_trips(df)

    assert len(result) == 1

    assert result[
        "trip_duration_minutes"
    ].iloc[0] == 25


# ============================================================
# TEST 8 - KEEP VALID TRIPS
# ============================================================

def test_keep_valid_trips():

    df = pd.DataFrame({
        "tpep_pickup_datetime": [
            "2025-01-15 08:30:00"
        ],
        "tpep_dropoff_datetime": [
            "2025-01-15 08:55:00"
        ]
    })

    df = convert_datetime(df)

    df = calculate_duration(df)

    result = filter_invalid_trips(df)

    pd.testing.assert_frame_equal(result, df)


# ============================================================
# TEST 9 - FILTER DATA PERIOD
# ============================================================

def test_filter_data_period():

    df = pd.DataFrame({

        "tpep_pickup_datetime": pd.to_datetime([
            "2024-12-31 23:59:59",
            "2025-01-01 00:00:00",
            "2025-01-15 10:00:00",
            "2025-01-31 23:59:59",
            "2025-02-01 00:00:00"
        ])

    })

    result = filter_data_period(df)

    assert len(result) == 3

    assert result.index.tolist() == [1, 2, 3]


# ============================================================
# TEST 10 - FILTER INVALID DISTANCES
# ============================================================

def test_filter_invalid_distances():

    df = pd.DataFrame({
        "trip_distance": [
            5.0,
            -2.0,
            0.0,
            None
        ]
    })

    result = filter_invalid_distances(df)

    assert len(result) == 3

    assert result.index.tolist() == [0, 2, 3]

    assert result[
        "trip_distance"
    ].dropna().ge(0).all()


# ============================================================
# TEST 11 - FILTER INVALID ZONES
# ============================================================

def test_filter_invalid_zones():

    df = pd.DataFrame({
        "PULocationID": [10, 999, 20],
        "DOLocationID": [20, 10, 999]
    })

    zones = pd.DataFrame({
        "LocationID": [10, 20, 30]
    })

    result = filter_invalid_zones(df, zones)

    assert len(result) == 1

    assert result.index.tolist() == [0]


# ============================================================
# TEST 12 - INVALID ZONE LOOKUP
# ============================================================

def test_invalid_zone_lookup():

    df = pd.DataFrame({
        "PULocationID": [10],
        "DOLocationID": [20]
    })

    zones = pd.DataFrame({
        "WrongColumn": [10, 20]
    })

    with pytest.raises(ValueError):

        filter_invalid_zones(df, zones)


# ============================================================
# TEST 13 - HANDLE OUTLIERS
# ============================================================

def test_handle_outliers():

    df = pd.DataFrame({
        "trip_duration_minutes": [
            0.5,
            1,
            15,
            45,
            180,
            181,
            1436
        ]
    })

    result = handle_outliers(df)

    assert len(result) == 4

    assert result[
        "trip_duration_minutes"
    ].tolist() == [1, 15, 45, 180]


# ============================================================
# TEST 14 - COMPLETE CLEANING PIPELINE
# ============================================================

def test_clean_data_pipeline():

    df = pd.DataFrame({

        "tpep_pickup_datetime": [
            "2025-01-15 08:30:00",
            "2025-01-15 08:30:00",
            "2025-01-15 08:30:00",
            "2024-12-31 10:00:00",
            "2025-01-15 08:30:00",
            "2025-01-15 08:30:00",
            "2025-01-15 08:30:00",
            "2025-01-15 09:00:00"
        ],

        "tpep_dropoff_datetime": [
            "2025-01-15 08:55:00",
            "2025-01-15 08:55:00",
            "2025-01-15 08:25:00",
            "2024-12-31 10:20:00",
            "2025-01-15 08:55:00",
            "2025-01-15 08:55:00",
            "2025-01-15 14:00:00",
            "2025-01-15 09:30:00"
        ],

        "trip_distance": [
            5, 5, 5, 5, -2, 5, 5, 6
        ],

        "PULocationID": [
            10, 10, 10, 10, 10, 999, 10, 20
        ],

        "DOLocationID": [
            20, 20, 20, 20, 20, 20, 20, 10
        ]
    })

    zones = pd.DataFrame({
        "LocationID": [10, 20, 30]
    })

    original_df = df.copy()

    result, report, excluded = clean_data(df, zones)

    assert len(result) == 2

    assert result[
        "trip_duration_minutes"
    ].tolist() == [25, 30]

    assert report["Rows_Removed"].tolist() == [1, 1, 1, 1, 1, 1]
    assert len(excluded) == 6
    assert excluded["exclusion_reason"].tolist() == report["Rule"].tolist()

    pd.testing.assert_frame_equal(df, original_df)
