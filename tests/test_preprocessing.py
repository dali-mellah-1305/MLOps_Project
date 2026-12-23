import pandas as pd

from sklearn.compose import ColumnTransformer

from src.features.preprocessing import (
    build_preprocessor
)


def test_build_preprocessor():

    preprocessor = build_preprocessor()

    assert isinstance(
        preprocessor,
        ColumnTransformer
    )


def test_preprocessor_transformation():

    df = pd.DataFrame({

        "hour_sin": [0.5, 0.8],

        "hour_cos": [0.8, 0.5],

        "day_sin": [0.3, 0.7],

        "day_cos": [0.7, 0.3],

        "estimated_distance": [2, 5],

        "historical_duration": [15, 30],

        "route_count": [10, 20],

        "PULocationID": [1, 2],

        "DOLocationID": [3, 4],

        "is_weekend": [0, 1],

        "is_rush_hour": [1, 0],

        "same_borough": [1, 0]

    })

    preprocessor = build_preprocessor()

    result = preprocessor.fit_transform(df)

    assert result.shape == (2, 40)