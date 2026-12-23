import argparse

import mlflow

from mlflow import MlflowClient

from src.config import (
    MLFLOW_TRACKING_URI,
    REGISTERED_MODEL_NAME,
    MODEL_ALIAS
)


def register_best_model(model_uri: str):

    # 1. Configure MLflow

    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)

    client = MlflowClient()

    # 2. Validate the source model

    if not model_uri.startswith("models:/m-"):

        raise ValueError(
            "Expected the logged model URI "
            "returned by compare_experiments.py"
        )

    model_id = model_uri.removeprefix("models:/")

    logged_model = mlflow.get_logged_model(model_id)

    run = client.get_run(logged_model.source_run_id)

    if run.info.status != "FINISHED":

        raise ValueError(
            "The training run did not finish successfully."
        )

    if run.data.tags.get("selected_in_grid") != "true":

        raise ValueError(
            "This model is not the selected candidate."
        )

    # 3. Register model

    model_version = mlflow.register_model(
        model_uri=model_uri,
        name=REGISTERED_MODEL_NAME
    )

    version = model_version.version

    # 4. Assign model alias

    client.set_registered_model_alias(
        name=REGISTERED_MODEL_NAME,
        alias=MODEL_ALIAS,
        version=version
    )

    # 5. Add version tags

    client.set_model_version_tag(
        name=REGISTERED_MODEL_NAME,
        version=version,
        key="validation_status",
        value="pending"
    )

    client.set_model_version_tag(
        name=REGISTERED_MODEL_NAME,
        version=version,
        key="project",
        value="NYC Taxi Trip Duration"
    )

    # 6. Display registration results

    print("\n===== MODEL REGISTRY SUMMARY =====")

    print(f"Model Name: {REGISTERED_MODEL_NAME}")

    print(f"Model Version: {version}")

    print(f"Model Alias: {MODEL_ALIAS}")

    print(f"Source Model URI: {model_uri}")

    print("Validation Status: PENDING")

    print("Registration Status: SUCCESS")

    print(
        f"Registered Model URI: "
        f"models:/{REGISTERED_MODEL_NAME}@{MODEL_ALIAS}"
    )

    return model_version


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--model-uri",
        required=True
    )

    args = parser.parse_args()

    register_best_model(args.model_uri)