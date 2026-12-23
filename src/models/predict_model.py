import logging

import numpy as np
import pandas as pd
import mlflow
import mlflow.sklearn

from mlflow import MlflowClient

from src.config import (
    MLFLOW_TRACKING_URI,
    REGISTERED_MODEL_NAME,
    MODEL_ALIAS,
    MODEL_FEATURES,
    VALIDATION_PATH
)

from src.data.load_data import load_data

from src.features.feature_engineering import (
    get_preview_path
)

from src.models.train_model import prepare_xy


# 1. Logging configuration

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s"
)

logger = logging.getLogger(__name__)


# 2. Load model from MLflow Registry

def load_model():

    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)

    client = MlflowClient()

    model_version = client.get_model_version_by_alias(
        name=REGISTERED_MODEL_NAME,
        alias=MODEL_ALIAS
    )

    version = model_version.version

    model_uri = (
        f"models:/{REGISTERED_MODEL_NAME}/{version}"
    )

    logger.info(f"Loading model: {model_uri}")

    model = mlflow.sklearn.load_model(
        model_uri
    )

    logger.info("Model loaded successfully")

    return model, version


# 3. Validate input features

def validate_features(
    features: pd.DataFrame
) -> pd.DataFrame:

    if not isinstance(features, pd.DataFrame):

        raise TypeError(
            "Input must be a pandas DataFrame"
        )

    if features.empty:

        raise ValueError(
            "Input dataset is empty"
        )

    if features.columns.duplicated().any():

        raise ValueError(
            "Duplicate feature names detected"
        )

    missing_features = [
        feature
        for feature in MODEL_FEATURES
        if feature not in features.columns
    ]

    if missing_features:

        raise ValueError(
            f"Missing features: {missing_features}"
        )

    return features.loc[:, MODEL_FEATURES].copy()


# 4. Predict trip duration

def predict_duration(
    model,
    features: pd.DataFrame
) -> pd.DataFrame:

    validated_features = validate_features(
        features
    )

    raw_predictions = np.asarray(
        model.predict(validated_features),
        dtype=float
    )

    if not np.isfinite(raw_predictions).all():

        raise ValueError(
            "Invalid model predictions detected"
        )

    # Handle unrealistic predictions

    predictions = np.maximum(
        raw_predictions,
        1.0
    )

    corrected = raw_predictions < 1.0

    logger.info(
        f"Predictions generated: {len(predictions)}"
    )

    logger.info(
        f"Corrected predictions: {corrected.sum()}"
    )

    return pd.DataFrame({
        "raw_prediction": raw_predictions,
        "predicted_duration_minutes": predictions,
        "prediction_corrected": corrected
    })


# 5. Inference smoke test

def main():

    logger.info("Starting inference pipeline")

    model, version = load_model()

    validation = load_data(
        get_preview_path(VALIDATION_PATH)
    )

    X_val, y_val = prepare_xy(validation)

    sample = X_val.head(5)

    results = predict_duration(
        model,
        sample
    )

    results.insert(
        0,
        "actual_duration",
        y_val.head(5).to_numpy()
    )

    print("\n===== INFERENCE SUMMARY =====")

    print(f"Model: {REGISTERED_MODEL_NAME}")
    print(f"Version: {version}")
    print(f"Alias: {MODEL_ALIAS}")
    print(f"Input features: {sample.shape[1]}")
    print(f"Predictions: {len(results)}")

    print("\n===== PREDICTIONS =====")

    print(
        results.round(2).to_string(index=False)
    )

    logger.info(
        "Inference pipeline completed"
    )


if __name__ == "__main__":

    main()