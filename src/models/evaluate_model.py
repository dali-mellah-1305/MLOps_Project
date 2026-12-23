import joblib
import pandas as pd
import numpy as np

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

from src.config import (
    MODEL_PATH,
    VALIDATION_PATH,
    TEST_PATH,
    MAE_THRESHOLD,
    RMSE_THRESHOLD,
    R2_THRESHOLD,
    FINAL_METRICS_PATH,
    BUSINESS_CRITERIA_PATH
)

from src.data.load_data import load_data

from src.models.train_model import prepare_xy

from src.features.feature_engineering import (
    get_preview_path
)


# ============================================================
# 1. EVALUATION METRICS
# ============================================================

def evaluate_predictions(y_true, y_pred) -> dict:

    """
    Calculate regression metrics.
    """

    mse = mean_squared_error(
        y_true,
        y_pred
    )

    y_pred = np.asarray(y_pred)

    metrics = {

        "MAE": mean_absolute_error(
            y_true,
            y_pred
        ),

        "MSE": mse,

        "RMSE": np.sqrt(mse),

        "R2": r2_score(
            y_true,
            y_pred
        ),

        "Negative_Predictions": int(
            (y_pred < 0).sum()
        ),

        "Negative_Prediction_Rate": float(
            (y_pred < 0).mean() * 100
        )

    }

    return metrics


# ============================================================
# 2. EVALUATE MODEL
# ============================================================

def evaluate_model(model, df):

    """
    Evaluate a trained model on a dataset.
    """

    X, y = prepare_xy(df)

    predictions = model.predict(X)

    metrics = evaluate_predictions(
        y,
        predictions
    )

    return metrics


# ============================================================
# 3. BUSINESS SUCCESS CRITERIA
# ============================================================

def check_business_criteria(metrics: dict):

    """
    Compare metrics with business objectives.
    """

    report = pd.DataFrame([

        {
            "Metric": "MAE",

            "Objective": f"< {MAE_THRESHOLD}",

            "Actual": metrics["MAE"],

            "Passed": (
                metrics["MAE"] < MAE_THRESHOLD
            )
        },

        {
            "Metric": "RMSE",

            "Objective": f"< {RMSE_THRESHOLD}",

            "Actual": metrics["RMSE"],

            "Passed": (
                metrics["RMSE"] < RMSE_THRESHOLD
            )
        },

        {
            "Metric": "R2",

            "Objective": f"> {R2_THRESHOLD}",

            "Actual": metrics["R2"],

            "Passed": (
                metrics["R2"] > R2_THRESHOLD
            )
        }

    ])

    return report


# ============================================================
# 4. MAIN FUNCTION
# ============================================================

def main():

    # Load trained candidate model

    model = joblib.load(
        get_preview_path(MODEL_PATH)
    )

    # Load evaluation datasets

    validation = load_data(
        get_preview_path(VALIDATION_PATH)
    )

    test = load_data(
        get_preview_path(TEST_PATH)
    )

    # Validation evaluation

    validation_metrics = evaluate_model(
        model,
        validation
    )

    print("\n===== VALIDATION RESULTS =====")

    print(pd.Series(validation_metrics))

    # Test evaluation

    test_metrics = evaluate_model(
        model,
        test
    )

    print("\n===== FINAL TEST RESULTS =====")

    print(pd.Series(test_metrics))

    # Business objectives

    business_report = check_business_criteria(
        test_metrics
    )

    print("\n===== BUSINESS SUCCESS CRITERIA =====")

    print(business_report.to_string(index=False))

    # Save metrics and evaluation reports

    for report, path in [

        (
            pd.DataFrame([test_metrics]),
            FINAL_METRICS_PATH
        ),

        (
            business_report,
            BUSINESS_CRITERIA_PATH
        )

    ]:

        output_path = get_preview_path(path)

        output_path.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        report.to_csv(
            output_path,
            index=False
        )

    print("\nEvaluation reports saved successfully")


# ============================================================
# 5. ENTRY POINT
# ============================================================

if __name__ == "__main__":

    main()