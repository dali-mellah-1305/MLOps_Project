import pytest

from src.models.evaluate_model import (
    evaluate_predictions,
    check_business_criteria
)


# TEST 1 - Regression metrics

def test_evaluate_predictions():

    y_true = [10, 20, 30]

    y_pred = [10, 18, 33]

    metrics = evaluate_predictions(
        y_true,
        y_pred
    )

    assert metrics["MAE"] == pytest.approx(
        5 / 3
    )

    assert metrics["MSE"] == pytest.approx(
        13 / 3
    )

    assert metrics["RMSE"] == pytest.approx(
        (13 / 3) ** 0.5
    )

    assert metrics["R2"] == pytest.approx(
        0.935
    )

    assert metrics["Negative_Predictions"] == 0


# TEST 2 - Negative predictions

def test_negative_predictions():

    metrics = evaluate_predictions(

        [1, 5],

        [-1, 3]

    )

    assert metrics["Negative_Predictions"] == 1

    assert (
        metrics["Negative_Prediction_Rate"]
        == 50.0
    )


# TEST 3 - Business criteria

def test_business_criteria():

    metrics = {

        "MAE": 4.5,

        "RMSE": 7.0,

        "R2": 0.62

    }

    result = check_business_criteria(metrics)

    assert result["Passed"].tolist() == [
        True,
        True,
        False
    ]