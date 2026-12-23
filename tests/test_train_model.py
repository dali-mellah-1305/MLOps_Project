import numpy as np
import joblib
import pandas as pd

from src.models.train_model import (
    prepare_xy,
    train_model
)

from src.config import (
    MODEL_FEATURES,
    TARGET
)


def make_training_data():

    return pd.DataFrame({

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

        "same_borough": [1, 0],

        TARGET: [15, 30]

    })


# TEST 1 - Prepare X and Y

def test_prepare_xy():

    df = make_training_data()

    X, y = prepare_xy(df)

    assert X.shape == (2, 12)

    assert X.columns.tolist() == MODEL_FEATURES

    assert TARGET not in X.columns

    assert y.tolist() == [15, 30]


# TEST 2 - Train and predict

def test_train_model():

    df = make_training_data()

    model = train_model(df)

    X, y = prepare_xy(df)

    predictions = model.predict(X)

    assert len(predictions) == 2

    assert np.isfinite(predictions).all()



def test_model_serialization(tmp_path):

    # 1. Prepare training data

    df = make_training_data()

    X, y = prepare_xy(df)

    # 2. Train model

    model = train_model(df)

    # 3. Predictions before serialization

    predictions_before = model.predict(X)

    # 4. Save model

    model_path = tmp_path / "test_model.joblib"

    joblib.dump(model, model_path)

    # 5. Load model

    loaded_model = joblib.load(model_path)

    # 6. Predictions after serialization

    predictions_after = loaded_model.predict(X)

    # 7. Compare predictions

    np.testing.assert_allclose(
        predictions_before,
        predictions_after,
        atol=1e-10
    )

    assert model_path.exists()