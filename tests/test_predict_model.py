import numpy as np
import pandas as pd
import pytest

from unittest.mock import Mock

from src.config import MODEL_FEATURES

from src.models.predict_model import (
    validate_features,
    predict_duration
)


# ==========================================
# 1. FIXTURE
# ==========================================

@pytest.fixture
def valid_features():

    return pd.DataFrame({
        feature: [1, 2, 3]
        for feature in MODEL_FEATURES
    })


# ==========================================
# 2. FEATURE VALIDATION TESTS
# ==========================================

def test_validate_features(valid_features):

    features = valid_features.copy()

    features["extra_column"] = 100

    result = validate_features(features)

    assert result.shape == (3, len(MODEL_FEATURES))

    assert list(result.columns) == list(MODEL_FEATURES)


def test_missing_features(valid_features):

    features = valid_features.drop(
        columns=[MODEL_FEATURES[0]]
    )

    with pytest.raises(
        ValueError,
        match="Missing features"
    ):

        validate_features(features)


def test_empty_dataframe():

    df = pd.DataFrame(columns=MODEL_FEATURES)

    with pytest.raises(
        ValueError,
        match="Input dataset is empty"
    ):

        validate_features(df)


def test_invalid_input_type():

    with pytest.raises(TypeError):

        validate_features([1, 2, 3])


def test_duplicate_features(valid_features):

    df = pd.concat(
        [
            valid_features,
            valid_features[[MODEL_FEATURES[0]]]
        ],
        axis=1
    )

    with pytest.raises(
        ValueError,
        match="Duplicate feature names"
    ):

        validate_features(df)


# ==========================================
# 3. PREDICTION TESTS
# ==========================================

def test_positive_predictions(valid_features):

    model = Mock()

    model.predict.return_value = np.array([
        5.0,
        15.0,
        25.0
    ])

    result = predict_duration(
        model,
        valid_features
    )

    assert len(result) == 3

    assert np.allclose(
        result["predicted_duration_minutes"],
        [5.0, 15.0, 25.0]
    )

    assert not result["prediction_corrected"].any()

    model.predict.assert_called_once()


def test_correct_invalid_durations(valid_features):

    model = Mock()

    model.predict.return_value = np.array([
        -5.0,
        0.5,
        15.0
    ])

    result = predict_duration(
        model,
        valid_features
    )

    assert np.allclose(
        result["raw_prediction"],
        [-5.0, 0.5, 15.0]
    )

    assert np.allclose(
        result["predicted_duration_minutes"],
        [1.0, 1.0, 15.0]
    )

    assert result["prediction_corrected"].tolist() == [
        True,
        True,
        False
    ]


@pytest.mark.parametrize(
    "invalid_value",
    [np.nan, np.inf, -np.inf]
)
def test_invalid_predictions(
    valid_features,
    invalid_value
):

    model = Mock()

    model.predict.return_value = np.array([
        10.0,
        invalid_value,
        20.0
    ])

    with pytest.raises(
        ValueError,
        match="Invalid model predictions"
    ):

        predict_duration(
            model,
            valid_features
        )