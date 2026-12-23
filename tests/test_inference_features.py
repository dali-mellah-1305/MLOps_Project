import pandas as pd
import numpy as np
import pytest

from src.config import (
    MODEL_FEATURES,
    MORNING_RUSH_START
)

from src.features.inference_features import (
    build_inference_features
)


# ============================================================
# 1. FIXTURES
# ============================================================

@pytest.fixture
def artifacts():

    zones = pd.DataFrame({
        "LocationID": [101, 102, 103],
        "Borough": [
            "Manhattan",
            "Manhattan",
            "Queens"
        ]
    })

    route_stats = pd.DataFrame({
        "PULocationID": [101],
        "DOLocationID": [102],
        "estimated_distance": [3.5],
        "historical_duration": [18.0],
        "route_count": [20]
    })

    global_stats = {
        "estimated_distance": 1.75,
        "historical_duration": 11.72
    }

    return {
        "zones": zones,
        "route_stats": route_stats,
        "global_stats": global_stats
    }


# ============================================================
# 2. HELPER FUNCTION
# ============================================================

def make_features(
    artifacts,
    pickup=101,
    dropoff=102,
    datetime="2025-01-22 08:30:00"
):

    return build_inference_features(
        pickup_location_id=pickup,
        dropoff_location_id=dropoff,
        pickup_datetime=datetime,
        **artifacts
    )


# ============================================================
# 3. FEATURE SCHEMA
# ============================================================

def test_feature_schema(artifacts):

    result = make_features(artifacts)

    assert result.shape == (1, 12)

    assert list(result.columns) == list(
        MODEL_FEATURES
    )


# ============================================================
# 4. KNOWN ROUTE
# ============================================================

def test_known_route(artifacts):

    result = make_features(artifacts)

    assert result["estimated_distance"].iloc[0] == 3.5

    assert result["historical_duration"].iloc[0] == 18.0

    assert result["route_count"].iloc[0] == 20


# ============================================================
# 5. UNKNOWN ROUTE
# ============================================================

def test_unknown_route(artifacts):

    result = make_features(
        artifacts,
        pickup=101,
        dropoff=103
    )

    assert result["estimated_distance"].iloc[0] == 1.75

    assert result["historical_duration"].iloc[0] == 11.72

    assert result["route_count"].iloc[0] == 0


# ============================================================
# 6. SAME BOROUGH
# ============================================================

@pytest.mark.parametrize(
    "dropoff, expected",
    [
        (102, 1),
        (103, 0)
    ]
)
def test_same_borough(
    artifacts,
    dropoff,
    expected
):

    result = make_features(
        artifacts,
        dropoff=dropoff
    )

    assert result["same_borough"].iloc[0] == expected


# ============================================================
# 7. CYCLICAL ENCODING
# ============================================================

def test_cyclical_features(artifacts):

    result = make_features(artifacts)

    expected_sin = np.sin(
        2 * np.pi * 8 / 24
    )

    expected_cos = np.cos(
        2 * np.pi * 8 / 24
    )

    assert np.isclose(
        result["hour_sin"].iloc[0],
        expected_sin
    )

    assert np.isclose(
        result["hour_cos"].iloc[0],
        expected_cos
    )

    # Wednesday = day 2

    assert np.isclose(
        result["day_sin"].iloc[0],
        np.sin(2 * np.pi * 2 / 7)
    )

    assert result["is_weekend"].iloc[0] == 0


# ============================================================
# 8. RUSH HOUR
# ============================================================

def test_rush_hour(artifacts):

    hour = int(MORNING_RUSH_START)

    weekday = pd.Timestamp(
        "2025-01-22"
    ).replace(hour=hour)

    weekend = pd.Timestamp(
        "2025-01-25"
    ).replace(hour=hour)

    weekday_result = make_features(
        artifacts,
        datetime=weekday
    )

    weekend_result = make_features(
        artifacts,
        datetime=weekend
    )

    assert weekday_result["is_rush_hour"].iloc[0] == 1

    assert weekend_result["is_rush_hour"].iloc[0] == 0

    assert weekend_result["is_weekend"].iloc[0] == 1


# ============================================================
# 9. INVALID TAXI ZONES
# ============================================================

@pytest.mark.parametrize(
    "pickup, dropoff",
    [
        (999, 102),
        (101, 999)
    ]
)
def test_invalid_location(
    artifacts,
    pickup,
    dropoff
):

    with pytest.raises(ValueError):

        make_features(
            artifacts,
            pickup=pickup,
            dropoff=dropoff
        )


# ============================================================
# 10. INVALID INPUT TYPE
# ============================================================

def test_invalid_location_type(artifacts):

    with pytest.raises(ValueError):

        make_features(
            artifacts,
            pickup="101"
        )


# ============================================================
# 11. INVALID DATETIME
# ============================================================

def test_invalid_datetime(artifacts):

    with pytest.raises(ValueError):

        make_features(
            artifacts,
            datetime="invalid-date"
        )


# ============================================================
# 12. TIMEZONE CONSISTENCY
# ============================================================

def test_timezone_consistency(artifacts):

    local_result = make_features(
        artifacts,
        datetime="2025-01-22 08:30:00"
    )

    utc_result = make_features(
        artifacts,
        datetime="2025-01-22T13:30:00Z"
    )

    pd.testing.assert_frame_equal(
        local_result,
        utc_result
    )