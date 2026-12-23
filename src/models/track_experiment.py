import mlflow
import mlflow.sklearn

from mlflow.models import infer_signature

from time import perf_counter

from src.config import (
    TRAIN_PATH,
    VALIDATION_PATH,
    MODEL_FEATURES,
    MODEL_NAME,
    POLYNOMIAL_DEGREE,
    RIDGE_ALPHA,
    MLFLOW_TRACKING_URI,
    MLFLOW_EXPERIMENT_NAME,
    ROUTE_STATISTICS_PATH,
    GLOBAL_STATISTICS_PATH,
    ZONE_LOOKUP_PATH
)

from src.data.load_data import load_data

from src.models.train_model import (
    train_model,
    prepare_xy
)

from src.models.evaluate_model import evaluate_model

from src.features.feature_engineering import (
    get_preview_path
)


def main():

    # 1. Configure MLflow

    mlflow.set_tracking_uri(
        MLFLOW_TRACKING_URI
    )

    mlflow.set_experiment(
        MLFLOW_EXPERIMENT_NAME
    )

    # 2. Load datasets

    train = load_data(
        get_preview_path(TRAIN_PATH)
    )

    val = load_data(
        get_preview_path(VALIDATION_PATH)
    )

    # 3. Start run

    with mlflow.start_run(
        run_name="Polynomial-Ridge-With-Artifacts"
    ) as run:

        # 4. Log parameters

        mlflow.log_params({

            "model": MODEL_NAME,

            "degree": POLYNOMIAL_DEGREE,

            "alpha": RIDGE_ALPHA,

            "number_of_features": len(MODEL_FEATURES),

            "training_rows": len(train),

            "validation_rows": len(val)

        })

        # 5. Train model

        start_time = perf_counter()

        model = train_model(train)

        training_time = (
            perf_counter() - start_time
        )

        # 6. Evaluate model

        metrics = evaluate_model(
            model,
            val
        )

        # 7. Log metrics

        mlflow.log_metrics({

            "val_mae": metrics["MAE"],

            "val_mse": metrics["MSE"],

            "val_rmse": metrics["RMSE"],

            "val_r2": metrics["R2"],

            "negative_predictions":
                metrics["Negative_Predictions"],

            "training_time": training_time

        })

        # 8. Prepare model signature

        X_train, y_train = prepare_xy(train)

        input_example = X_train.head(5)

        signature = infer_signature(

            input_example,

            model.predict(input_example)

        )

        # 9. Log trained model

        model_info = mlflow.sklearn.log_model(

            sk_model=model,

            name="taxi_duration_model",
            serialization_format="skops",
            skops_trusted_types=["numpy.dtype"],

            signature=signature,

            input_example=input_example

        )

        # 10. Log feature artifacts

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

        # 11. Log tags

        mlflow.set_tags({

            "project": "NYC Taxi",

            "task": "Regression",

            "stage": "Candidate"

        })

        # 12. Display results

        print("\n===== MLFLOW RUN SUMMARY =====")

        print("Run ID:", run.info.run_id)

        print("Model URI:", model_info.model_uri)

        print("Validation MAE:", metrics["MAE"])

        print("Validation RMSE:", metrics["RMSE"])

        print("Validation R2:", metrics["R2"])

        print("Training time:", training_time)

        print("Model and artifacts logged successfully")


if __name__ == "__main__":

    main()
