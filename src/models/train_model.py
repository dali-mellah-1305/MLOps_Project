import logging
import joblib
import pandas as pd

from time import perf_counter

from sklearn.pipeline import Pipeline

from src.config import (
    TRAIN_PATH,
    MODEL_PATH,
    MODEL_NAME,
    MODEL_FEATURES,
    TARGET
)

from src.data.load_data import load_data

from src.models.model import build_model

from src.features.feature_engineering import (
    get_preview_path
)


# 1. Logger

logger = logging.getLogger(__name__)


# ============================================================
# 2. PREPARE X AND Y
# ============================================================

def prepare_xy(df: pd.DataFrame):

    """
    Separate model features and target.
    """

    required_columns = MODEL_FEATURES + [TARGET]

    missing_columns = [

        col for col in required_columns

        if col not in df.columns

    ]

    if missing_columns:

        raise ValueError(
            f"Missing columns: {missing_columns}"
        )

    X = df[MODEL_FEATURES].copy()

    y = df[TARGET].copy()

    if y.isna().any():

        raise ValueError(
            "Missing target values"
        )

    return X, y


# ============================================================
# 3. TRAIN MODEL
# ============================================================

def train_model(df: pd.DataFrame) -> Pipeline:

    """
    Train the Polynomial Ridge pipeline.
    """

    X_train, y_train = prepare_xy(df)

    model = build_model()

    logger.info(
        f"Training model: {MODEL_NAME}"
    )

    start_time = perf_counter()

    model.fit(
        X_train,
        y_train
    )

    training_time = (
        perf_counter() - start_time
    )

    logger.info(
        f"Training time: {training_time:.4f} seconds"
    )

    logger.info(
        "Model training completed"
    )

    return model


# ============================================================
# 4. MAIN FUNCTION
# ============================================================

def main():

    # Load refactored training dataset

    train = load_data(
        get_preview_path(TRAIN_PATH)
    )

    # Train candidate model

    model = train_model(train)

    # Save candidate without replacing the old model

    candidate_path = get_preview_path(MODEL_PATH)

    candidate_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    joblib.dump(
        model,
        candidate_path
    )

    # Display results

    print("\n===== TRAINING SUMMARY =====")

    print("Model:", MODEL_NAME)

    print("Training rows:", len(train))

    print("Total features:", len(MODEL_FEATURES))

    print("Training status: SUCCESS")

    print("Saved candidate:", candidate_path)


# ============================================================
# 5. ENTRY POINT
# ============================================================

if __name__ == "__main__":

    logging.basicConfig(

        level=logging.INFO,

        format="%(asctime)s | %(levelname)s | %(message)s"

    )

    main()