import json
import logging

from pathlib import Path
from tempfile import TemporaryDirectory
from numbers import Integral

import pandas as pd
import mlflow

from mlflow import MlflowClient

from src.config import (
    MLFLOW_TRACKING_URI,
    REGISTERED_MODEL_NAME,
    PICKUP_DATETIME,
    MODEL_FEATURES,
    ZONE_LOOKUP_PATH,
    ROUTE_STATISTICS_PATH,
    GLOBAL_STATISTICS_PATH,
    VALIDATION_PATH
)

from src.features.feature_engineering import (
    transform_features,
    get_preview_path
)

from src.data.load_data import load_data

from src.models.predict_model import (
    load_model,
    predict_duration
)


# ============================================================
# 1. LOGGING
# ============================================================

logger = logging.getLogger(__name__)


# ============================================================
# 2. LOAD FEATURE ARTIFACTS
# ============================================================

def load_feature_artifacts(version):

    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)

    client = MlflowClient()

    registered_version = client.get_model_version(
        name=REGISTERED_MODEL_NAME,
        version=str(version)
    )

    run_id = registered_version.run_id

    # Resolve source run for MLflow 3 logged models

    if not run_id:

        model_id = getattr(
            registered_version,
            "model_id",
            None
        )

        if model_id:

            logged_model = mlflow.get_logged_model(
                model_id
            )

            run_id = logged_model.source_run_id

    if not run_id:

        raise ValueError(
            "Cannot identify the model source run"
        )

    # Download the corresponding artifacts

    with TemporaryDirectory() as temp_dir:

        artifact_dir = Path(
            client.download_artifacts(
                run_id=run_id,
                path="feature_artifacts",
                dst_path=temp_dir
            )
        )

        zones = load_data(
            artifact_dir / ZONE_LOOKUP_PATH.name
        )

        route_stats = load_data(
            artifact_dir
            / get_preview_path(
                ROUTE_STATISTICS_PATH
            ).name
        )

        global_path = (
            artifact_dir
            / get_preview_path(
                GLOBAL_STATISTICS_PATH
            ).name
        )

        with open(
            global_path,
            "r",
            encoding="utf-8"
        ) as file:

            global_stats = json.load(file)

    logger.info(
        f"Feature artifacts loaded from run: {run_id}"
    )

    return zones, route_stats, global_stats


# ============================================================
# 3. VALIDATE RAW INPUT
# ============================================================

def validate_trip_input(
    pickup_location_id,
    dropoff_location_id,
    pickup_datetime,
    zones
):

    valid_ids = set(zones["LocationID"])

    for name, location_id in [
        ("Pickup", pickup_location_id),
        ("Dropoff", dropoff_location_id)
    ]:

        if (
            isinstance(location_id, bool)
            or not isinstance(location_id, Integral)
        ):

            raise ValueError(
                f"{name} LocationID must be an integer"
            )

        if location_id not in valid_ids:

            raise ValueError(
                f"Invalid {name} LocationID"
            )

    # Validate datetime

    timestamp = pd.Timestamp(pickup_datetime)

    if pd.isna(timestamp):

        raise ValueError(
            "Missing pickup datetime"
        )

    # Training data uses New York local time

    if timestamp.tzinfo is not None:

        timestamp = (
            timestamp
            .tz_convert("America/New_York")
            .tz_localize(None)
        )

    return timestamp


# ============================================================
# 4. BUILD INFERENCE FEATURES
# ============================================================

def build_inference_features(
    pickup_location_id,
    dropoff_location_id,
    pickup_datetime,
    zones,
    route_stats,
    global_stats
):

    # Validate trip

    timestamp = validate_trip_input(
        pickup_location_id,
        dropoff_location_id,
        pickup_datetime,
        zones
    )

    # Create raw DataFrame

    raw_trip = pd.DataFrame({
        "PULocationID": [pickup_location_id],
        "DOLocationID": [dropoff_location_id],
        PICKUP_DATETIME: [timestamp]
    })

    # Reuse training transformations

    features = transform_features(
        df=raw_trip,
        zones=zones,
        route_stats=route_stats,
        global_stats=global_stats
    )

    # Select model features

    features = features.loc[
        :,
        MODEL_FEATURES
    ].copy()

    logger.info(
        "Inference features generated successfully"
    )

    return features


# ============================================================
# 5. MAIN - INTEGRATION SMOKE TEST
# ============================================================

def main():

    # Load registered model

    model, version = load_model()

    # Load associated artifacts

    zones, route_stats, global_stats = (
        load_feature_artifacts(version)
    )

    # Select one reference trip

    validation = load_data(
        get_preview_path(VALIDATION_PATH)
    )

    reference = validation.iloc[0]

    pickup_id = int(reference["PULocationID"])

    dropoff_id = int(reference["DOLocationID"])

    pickup_datetime = reference[PICKUP_DATETIME]

    # Build features from raw input

    features = build_inference_features(
        pickup_location_id=pickup_id,
        dropoff_location_id=dropoff_id,
        pickup_datetime=pickup_datetime,
        zones=zones,
        route_stats=route_stats,
        global_stats=global_stats
    )

    # Verify training-serving consistency

    expected_features = validation.loc[
        :,
        MODEL_FEATURES
    ].head(1).reset_index(drop=True)

    pd.testing.assert_frame_equal(
        features.reset_index(drop=True),
        expected_features,
        check_dtype=False,
        rtol=1e-9,
        atol=1e-10
    )

    print("\nFeature Consistency: PASSED")

    # Generate prediction

    results = predict_duration(
        model,
        features
    )

    # Display results

    print("\n===== RAW TRIP INPUT =====")

    print("Pickup Location:", pickup_id)

    print("Dropoff Location:", dropoff_id)

    print("Pickup Datetime:", pickup_datetime)

    print("\n===== GENERATED FEATURES =====")

    print(features.T)

    print("\n===== INFERENCE SUMMARY =====")

    print("Model Version:", version)

    print("Historical Routes:", len(route_stats))

    print("Number of Features:", features.shape[1])

    print(results.to_string(index=False))

    print("\nInference Pipeline: SUCCESS")


if __name__ == "__main__":

    main()