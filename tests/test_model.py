from sklearn.pipeline import Pipeline

from sklearn.linear_model import Ridge

from src.models.model import build_model

from src.config import (
    POLYNOMIAL_DEGREE,
    RIDGE_ALPHA
)


# TEST 1 - Build model

def test_build_model():

    pipeline = build_model()

    assert isinstance(
        pipeline,
        Pipeline
    )

    assert isinstance(
        pipeline.named_steps["model"],
        Ridge
    )

    assert "preprocessing" in pipeline.named_steps


# TEST 2 - Default model parameters

def test_model_parameters():

    pipeline = build_model()

    params = pipeline.get_params()

    assert params["model__alpha"] == RIDGE_ALPHA

    assert params[
        "preprocessing__num__poly__degree"
    ] == POLYNOMIAL_DEGREE