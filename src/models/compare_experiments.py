from itertools import product
from time import perf_counter
from uuid import uuid4

import pandas as pd
import mlflow
import mlflow.sklearn

from mlflow.models import infer_signature

from src.config import (
    MLFLOW_TRACKING_URI,
    MLFLOW_EXPERIMENT_NAME,
    TRAIN_PATH,
    VALIDATION_PATH,
    ROUTE_STATISTICS_PATH,
    GLOBAL_STATISTICS_PATH,
    ZONE_LOOKUP_PATH,
    DEGREE_GRID,
    ALPHA_GRID
)

from src.data.load_data import load_data

from src.features.feature_engineering import (
    get_preview_path
)

from src.models.model import build_model
from src.models.train_model import prepare_xy
from src.models.evaluate_model import evaluate_predictions


def compare_experiments():

    # 1. Configure MLflow

    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)

    mlflow.set_experiment(MLFLOW_EXPERIMENT_NAME)

    search_id = uuid4().hex[:8]

    # 2. Load datasets

    train = load_data(get_preview_path(TRAIN_PATH))

    validation = load_data(
        get_preview_path(VALIDATION_PATH)
    )

    X_train, y_train = prepare_xy(train)

    X_val, y_val = prepare_xy(validation)

    # 3. Initialize experiment results

    results = []

    best_mae = float("inf")
    best_model = None
    best_run_id = None

    # 4. Generate hyperparameter combinations

    combinations = list(
        product(DEGREE_GRID, ALPHA_GRID)
    )

    print(f"Total experiments: {len(combinations)}")

    # 5. Execute experiments

    for degree, alpha in combinations:

        run_name = f"Ridge-d{degree}-a{alpha}"

        with mlflow.start_run(
            run_name=run_name
        ) as run:

            print(f"\nRunning: {run_name}")

            # Log parameters

            mlflow.log_params({
                "model": "Polynomial Ridge",
                "degree": degree,
                "alpha": alpha,
                "training_rows": len(X_train),
                "validation_rows": len(X_val),
                "n_features": X_train.shape[1]
            })

            mlflow.set_tags({
                "search_id": search_id,
                "stage": "grid_comparison",
                "selection_metric": "val_mae",
                "selected_in_grid": "false"
            })

            # Build model

            model = build_model(
                degree=degree,
                alpha=alpha
            )

            # Train model

            start_time = perf_counter()

            model.fit(X_train, y_train)

            training_time = (
                perf_counter() - start_time
            )

            # Make predictions

            predictions = model.predict(X_val)

            # Evaluate model

            metrics = evaluate_predictions(
                y_val,
                predictions
            )

            # Log metrics

            mlflow.log_metrics({
                "val_mae": metrics["MAE"],
                "val_mse": metrics["MSE"],
                "val_rmse": metrics["RMSE"],
                "val_r2": metrics["R2"],
                "negative_predictions": metrics[
                    "Negative_Predictions"
                ],
                "training_time": training_time
            })

            # Store experiment results

            results.append({
                "Run_ID": run.info.run_id,
                "Degree": degree,
                "Alpha": alpha,
                "MAE": metrics["MAE"],
                "RMSE": metrics["RMSE"],
                "R2": metrics["R2"],
                "Training_Time": training_time
            })

            # Find best candidate

            if metrics["MAE"] < best_mae:

                best_mae = metrics["MAE"]
                best_model = model
                best_run_id = run.info.run_id

            print(
                f"MAE: {metrics['MAE']:.4f}"
            )

            print(
                f"RMSE: {metrics['RMSE']:.4f}"
            )

            print(
                f"R2: {metrics['R2']:.4f}"
            )

    # 6. Compare results

    results_df = pd.DataFrame(results)

    results_df = results_df.sort_values(
        by="MAE",
        ascending=True
    )

    print("\n===== EXPERIMENT COMPARISON =====")

    print(results_df.to_string(index=False))

    # 7. Log best model

    with mlflow.start_run(run_id=best_run_id):

        mlflow.set_tag(
            "selected_in_grid",
            "true"
        )

        input_example = X_train.head(5)

        signature = infer_signature(
            input_example,
            best_model.predict(input_example)
        )

        model_info = mlflow.sklearn.log_model(
            sk_model=best_model,
            name="taxi_duration_model",
            serialization_format="skops",
            skops_trusted_types=["numpy.dtype"],
            signature=signature,
            input_example=input_example
        )

        # Log feature engineering artifacts

        artifact_paths = [
            get_preview_path(
                ROUTE_STATISTICS_PATH
            ),
            get_preview_path(
                GLOBAL_STATISTICS_PATH
            ),
            ZONE_LOOKUP_PATH
        ]

        for path in artifact_paths:

            mlflow.log_artifact(
                str(path),
                artifact_path="feature_artifacts"
            )

    # 8. Display best experiment

    print("\n===== BEST EXPERIMENT =====")

    print(results_df.iloc[0])

    print(f"\nSearch ID: {search_id}")

    print(f"Best Run ID: {best_run_id}")

    print(f"Best Model URI: {model_info.model_uri}")

    print(f"Best MAE: {best_mae:.4f}")

    print("\nExperiment comparison completed.")


if __name__ == "__main__":

    compare_experiments()
