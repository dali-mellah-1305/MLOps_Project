from sklearn.pipeline import Pipeline

from sklearn.linear_model import Ridge

from src.features.preprocessing import (
    build_preprocessor
)

from src.config import (
    POLYNOMIAL_DEGREE,
    RIDGE_ALPHA
)


def build_model(
    degree: int = POLYNOMIAL_DEGREE,
    alpha: float = RIDGE_ALPHA
) -> Pipeline:

    """
    Build the Polynomial Ridge Regression pipeline.
    """

    preprocessor = build_preprocessor(
        degree=degree
    )

    model = Ridge(
        alpha=alpha
    )

    pipeline = Pipeline([

        ("preprocessing", preprocessor),

        ("model", model)

    ])

    return pipeline