import pandas as pd
import numpy as np
import pytest

from src.config import MODEL_FEATURES

from src.features.feature_engineering import (
    extract_temporal_features,
    create_cyclical_features,
    create_rush_hour_feature,
    create_geographical_features,
    split_data_temporally,
    build_route_statistics,
    apply_route_statistics,
    prepare_datasets
)


# ============================================================
# TEST 1 - TEMPORAL FEATURE EXTRACTION
# ============================================================

def test_extract_temporal_features():

    df = pd.DataFrame({
        "tpep_pickup_datetime": [
            "2025-01-06 08:30:00",
            "2025-01-11 23:15:00"
        ]
    })

    result = extract_temporal_features(df)

    assert result["pickup_hour"].tolist() == [8, 23]

    assert result["pickup_dayofweek"].tolist() == [0, 5]

    assert result["is_weekend"].tolist() == [0, 1]


# ============================================================
# TEST 2 - MISSING PICKUP DATETIME
# ============================================================

def test_missing_pickup_datetime():

    df = pd.DataFrame({
        "tpep_pickup_datetime": [None]
    })

    with pytest.raises(ValueError):

        extract_temporal_features(df)


# ============================================================
# TEST 3 - HOUR CYCLICAL ENCODING
# ============================================================

def test_hour_cyclical_encoding():

    df = pd.DataFrame({
        "pickup_hour": [0, 6, 12, 18],
        "pickup_dayofweek": [0, 0, 0, 0]
    })

    result = create_cyclical_features(df)

    np.testing.assert_allclose(
        result["hour_sin"],
        [0, 1, 0, -1],
        atol=1e-10
    )

    np.testing.assert_allclose(
        result["hour_cos"],
        [1, 0, -1, 0],
        atol=1e-10
    )


# ============================================================
# TEST 4 - DAY CYCLICAL ENCODING
# ============================================================

def test_day_cyclical_encoding():

    df = pd.DataFrame({
        "pickup_hour": [0, 0, 0],
        "pickup_dayofweek": [0, 3, 6]
    })

    result = create_cyclical_features(df)

    np.testing.assert_allclose(
        result["day_sin"] ** 2
        + result["day_cos"] ** 2,
        [1, 1, 1],
        atol=1e-10
    )

    assert result["day_sin"].iloc[0] == 0

    assert result["day_cos"].iloc[0] == 1


# ============================================================
# TEST 5 - WEEKDAY RUSH HOURS
# ============================================================

def test_weekday_rush_hours():

    df = pd.DataFrame({

        "pickup_hour": [
            6, 7, 9, 10, 16, 19, 20
        ],

        "is_weekend": [
            0, 0, 0, 0, 0, 0, 0
        ]
    })

    result = create_rush_hour_feature(df)

    assert result["is_rush_hour"].tolist() == [
        0, 1, 1, 0, 1, 1, 0
    ]


# ============================================================
# TEST 6 - WEEKEND RUSH HOURS
# ============================================================

def test_weekend_rush_hours():

    df = pd.DataFrame({
        "pickup_hour": [8, 17],
        "is_weekend": [1, 1]
    })

    result = create_rush_hour_feature(df)

    assert result["is_rush_hour"].tolist() == [
        0, 0
    ]


# ============================================================
# TEST 7 - GEOGRAPHICAL FEATURES
# ============================================================

def test_geographical_features():

    df = pd.DataFrame({

        "PULocationID": [10, 10, 20],

        "DOLocationID": [30, 20, 30]

    })

    zones = pd.DataFrame({

        "LocationID": [10, 20, 30],

        "Borough": [
            "Manhattan",
            "Brooklyn",
            "Manhattan"
        ]

    })

    result = create_geographical_features(
        df,
        zones
    )

    assert result["same_borough"].tolist() == [
        1, 0, 0
    ]

    assert len(result) == len(df)


# ============================================================
# TEST 8 - DUPLICATE LOCATION ID
# ============================================================

def test_duplicate_location_id():

    df = pd.DataFrame({

        "PULocationID": [10],

        "DOLocationID": [20]

    })

    zones = pd.DataFrame({

        "LocationID": [10, 10, 20],

        "Borough": [
            "Manhattan",
            "Brooklyn",
            "Queens"
        ]

    })

    with pytest.raises(ValueError):

        create_geographical_features(
            df,
            zones
        )

def test_temporal_split():

    df = pd.DataFrame({

        "tpep_pickup_datetime": [
            "2025-01-01 10:00:00",
            "2025-01-08 10:00:00",
            "2025-01-22 10:00:00",
            "2025-01-26 10:00:00"
        ],

        "tpep_dropoff_datetime": [
            "2025-01-01 10:20:00",
            "2025-01-08 10:20:00",
            "2025-01-22 10:20:00",
            "2025-01-26 10:20:00"
        ]
    })

    history, train, val, test = split_data_temporally(df)

    assert len(history) == 1

    assert len(train) == 1

    assert len(val) == 1

    assert len(test) == 1

    assert history.index.tolist() == [0]

    assert train.index.tolist() == [1]

    assert val.index.tolist() == [2]

    assert test.index.tolist() == [3]


def test_history_no_data_leakage():

    df = pd.DataFrame({

        "tpep_pickup_datetime": [
            "2025-01-07 22:00:00",
            "2025-01-07 23:50:00"
        ],

        "tpep_dropoff_datetime": [
            "2025-01-07 22:30:00",
            "2025-01-08 00:20:00"
        ]
    })

    history, train, val, test = split_data_temporally(df)

    assert len(history) == 1

    assert history.index.tolist() == [0]


# ============================================================
# HISTORICAL ROUTE STATISTICS TESTS
# ============================================================

def test_build_route_statistics():

    history = pd.DataFrame({

        "PULocationID": [
            10, 10, 10, 10, 10, 30
        ],

        "DOLocationID": [
            20, 20, 20, 20, 20, 40
        ],

        "trip_distance": [
            1, 2, 3, 4, 5, 10
        ],

        "trip_duration_minutes": [
            10, 20, 30, 40, 50, 100
        ]

    })

    routes, global_stats = build_route_statistics(
        history
    )

    routes = routes.set_index([
        "PULocationID",
        "DOLocationID"
    ])

    # Route with enough observations

    assert routes.loc[(10, 20), "route_count"] == 5

    assert routes.loc[
        (10, 20), "estimated_distance"
    ] == 3

    assert routes.loc[
        (10, 20), "historical_duration"
    ] == 30

    # Rare route - global fallback

    assert routes.loc[(30, 40), "route_count"] == 1

    assert routes.loc[
        (30, 40), "estimated_distance"
    ] == global_stats["estimated_distance"]

    assert routes.loc[
        (30, 40), "historical_duration"
    ] == global_stats["historical_duration"]


def test_insufficient_valid_distances():

    history = pd.DataFrame({

        "PULocationID": [
            10, 10, 10, 10, 10, 30, 30
        ],

        "DOLocationID": [
            20, 20, 20, 20, 20, 40, 40
        ],

        "trip_distance": [
            1, 2, 3, 0, None, 9, 11
        ],

        "trip_duration_minutes": [
            10, 20, 30, 40, 50, 60, 70
        ]

    })

    routes, global_stats = build_route_statistics(
        history
    )

    routes = routes.set_index([
        "PULocationID",
        "DOLocationID"
    ])

    assert routes.loc[
        (10, 20), "valid_distance_count"
    ] == 3

    assert routes.loc[
        (10, 20), "estimated_distance"
    ] == global_stats["estimated_distance"]

    assert routes.loc[
        (10, 20), "historical_duration"
    ] == 30




def test_apply_route_statistics():

    df = pd.DataFrame({

        "PULocationID": [10, 50],

        "DOLocationID": [20, 60]

    })

    route_stats = pd.DataFrame({

        "PULocationID": [10],

        "DOLocationID": [20],

        "estimated_distance": [3.0],

        "historical_duration": [16.0],

        "route_count": [5]

    })

    global_stats = {

        "estimated_distance": 4.0,

        "historical_duration": 18.0

    }

    result = apply_route_statistics(
        df,
        route_stats,
        global_stats
    )

    assert len(result) == 2

    assert result["estimated_distance"].tolist() == [
        3.0, 4.0
    ]

    assert result["historical_duration"].tolist() == [
        16.0, 18.0
    ]

    assert result["route_count"].tolist() == [
        5, 0
    ]


def test_duplicate_route_statistics():

    df = pd.DataFrame({

        "PULocationID": [10],

        "DOLocationID": [20]

    })

    route_stats = pd.DataFrame({

        "PULocationID": [10, 10],

        "DOLocationID": [20, 20],

        "estimated_distance": [3.0, 4.0],

        "historical_duration": [16.0, 20.0],

        "route_count": [5, 6]

    })

    global_stats = {

        "estimated_distance": 4.0,

        "historical_duration": 18.0

    }

    with pytest.raises(pd.errors.MergeError):

        apply_route_statistics(
            df,
            route_stats,
            global_stats
        )


def test_feature_engineering_pipeline():

    def make_trip(date, distance, duration):

        pickup = pd.Timestamp(date)

        return {
            "tpep_pickup_datetime": pickup,

            "tpep_dropoff_datetime": (
                pickup
                + pd.Timedelta(minutes=duration)
            ),

            "trip_distance": distance,

            "trip_duration_minutes": duration,

            "PULocationID": 10,

            "DOLocationID": 20
        }

    df = pd.DataFrame([

        # History

        make_trip("2025-01-01 08:00", 1, 20),

        make_trip("2025-01-02 08:00", 2, 20),

        make_trip("2025-01-03 08:00", 3, 20),

        make_trip("2025-01-04 08:00", 4, 20),

        make_trip("2025-01-05 08:00", 5, 20),

        # Train

        make_trip("2025-01-08 08:00", 100, 60),

        # Validation

        make_trip("2025-01-22 08:00", 100, 80),

        # Test

        make_trip("2025-01-26 08:00", 100, 90)

    ])

    zones = pd.DataFrame({

        "LocationID": [10, 20],

        "Borough": ["Manhattan", "Brooklyn"]

    })

    (
        train,
        val,
        test,
        route_stats,
        global_stats

    ) = prepare_datasets(df, zones)

    # Dataset sizes

    assert len(train) == 1

    assert len(val) == 1

    assert len(test) == 1

    # Historical features

    for dataset in [train, val, test]:

        assert dataset[
            "estimated_distance"
        ].iloc[0] == 3

        assert dataset[
            "historical_duration"
        ].iloc[0] == 20

        assert dataset[
            "route_count"
        ].iloc[0] == 5

        # Check final features

        assert all(
            col in dataset.columns
            for col in MODEL_FEATURES
        )

        # Prevent data leakage

        assert "trip_distance" not in dataset.columns

        assert (
            "tpep_dropoff_datetime"
            not in dataset.columns
        )
