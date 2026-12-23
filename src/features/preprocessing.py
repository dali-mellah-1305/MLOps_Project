from sklearn.impute import SimpleImputer

from sklearn.preprocessing import (
    StandardScaler,
    OneHotEncoder,
    PolynomialFeatures
)

from sklearn.compose import ColumnTransformer

from sklearn.pipeline import Pipeline

from src.config import (
    NUMERICAL_FEATURES,
    CATEGORICAL_FEATURES,
    BINARY_FEATURES,
    NUMERICAL_IMPUTATION,
    CATEGORICAL_IMPUTATION,
    BINARY_IMPUTATION,
    HANDLE_UNKNOWN,
    ENCODER_DROP,
    POLYNOMIAL_DEGREE,
    POLYNOMIAL_INCLUDE_BIAS
)


def build_preprocessor(
    degree: int = POLYNOMIAL_DEGREE
) -> ColumnTransformer:

    """
    Build preprocessing pipeline.
    """

    # 1. Numerical pipeline

    numerical_pipeline = Pipeline([

        ("imputer", SimpleImputer(
            strategy=NUMERICAL_IMPUTATION
        )),

        ("scaler", StandardScaler()),

        ("poly", PolynomialFeatures(
            degree=degree,
            include_bias=POLYNOMIAL_INCLUDE_BIAS
        ))

    ])

    # 2. Categorical pipeline

    categorical_pipeline = Pipeline([

        ("imputer", SimpleImputer(
            strategy=CATEGORICAL_IMPUTATION
        )),

        ("encoder", OneHotEncoder(
            handle_unknown=HANDLE_UNKNOWN,
            drop=ENCODER_DROP
        ))

    ])

    # 3. Binary pipeline

    binary_pipeline = Pipeline([

        ("imputer", SimpleImputer(
            strategy=BINARY_IMPUTATION
        ))

    ])

    # 4. ColumnTransformer

    preprocessor = ColumnTransformer([

        (
            "num",
            numerical_pipeline,
            NUMERICAL_FEATURES
        ),

        (
            "cat",
            categorical_pipeline,
            CATEGORICAL_FEATURES
        ),

        (
            "bin",
            binary_pipeline,
            BINARY_FEATURES
        )

    ])

    return preprocessor