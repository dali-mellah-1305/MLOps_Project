# ============================================================
# NYC Taxi Trip Duration Prediction
# Centralized Project Configuration
# ============================================================

from pathlib import Path


# ============================================================
# 1. PROJECT PATHS
# ============================================================

BASE_DIR = Path(__file__).resolve().parents[1]

SRC_DIR = BASE_DIR / "src"
DATA_DIR = BASE_DIR / "Data"
NOTEBOOKS_DIR = BASE_DIR / "notebooks"
REPORTS_DIR = BASE_DIR / "reports"
MODELS_DIR = BASE_DIR / "models"
CONFIGS_DIR = BASE_DIR / "configs"
TESTS_DIR = BASE_DIR / "tests"


# ============================================================
# 2. DATA DIRECTORIES
# ============================================================

RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"


# ============================================================
# 3. DATASET PATHS
# ============================================================

RAW_DATA_PATH = (
    RAW_DATA_DIR / "nyc_yellow_taxi_2025_01_sample.csv"
)

ZONE_LOOKUP_PATH = (
    RAW_DATA_DIR / "taxi_zone_lookup.csv"
)

CLEANED_DATA_PATH = (
    PROCESSED_DATA_DIR / "nyc_taxi_cleaned.csv"
)

TRAIN_PATH = PROCESSED_DATA_DIR / "train.csv"

VALIDATION_PATH = PROCESSED_DATA_DIR / "validation.csv"

TEST_PATH = PROCESSED_DATA_DIR / "test.csv"

ROUTE_STATISTICS_PATH = (
    PROCESSED_DATA_DIR / "route_statistics.csv"
)

GLOBAL_STATISTICS_PATH = (
    PROCESSED_DATA_DIR / "global_statistics.json"
)


# ============================================================
# 4. TARGET AND METADATA
# ============================================================

TARGET = "trip_duration_minutes"

PICKUP_DATETIME = "tpep_pickup_datetime"

DROPOFF_DATETIME = "tpep_dropoff_datetime"

METADATA_COLUMNS = [
    TARGET,
    PICKUP_DATETIME
]


# ============================================================
# 5. DATA CLEANING RULES
# ============================================================

MIN_TRIP_DURATION = 1

MAX_TRIP_DURATION = 180

MIN_TRIP_DISTANCE = 0


# ============================================================
# 6. FEATURE ENGINEERING
# ============================================================

HOURS_PER_DAY = 24

DAYS_PER_WEEK = 7

MIN_ROUTE_COUNT = 5


# ============================================================
# 7. FEATURE GROUPS
# ============================================================

NUMERICAL_FEATURES = [
    "hour_sin",
    "hour_cos",
    "day_sin",
    "day_cos",
    "estimated_distance",
    "historical_duration",
    "route_count"
]

CATEGORICAL_FEATURES = [
    "PULocationID",
    "DOLocationID"
]

BINARY_FEATURES = [
    "is_weekend",
    "is_rush_hour",
    "same_borough"
]

MODEL_FEATURES = (
    NUMERICAL_FEATURES
    + CATEGORICAL_FEATURES
    + BINARY_FEATURES
)


# ============================================================
# 8. PREPROCESSING PARAMETERS
# ============================================================

NUMERICAL_IMPUTATION = "median"

CATEGORICAL_IMPUTATION = "most_frequent"

BINARY_IMPUTATION = "most_frequent"

HANDLE_UNKNOWN = "ignore"

ENCODER_DROP = "first"

VIF_THRESHOLD = 5.0


# ============================================================
# 9. MODEL CONFIGURATION
# ============================================================

MODEL_NAME = "Polynomial Ridge Tuned"

POLYNOMIAL_DEGREE = 2

RIDGE_ALPHA = 10.0

POLYNOMIAL_INCLUDE_BIAS = False


# ============================================================
# 10. HYPERPARAMETER TUNING
# ============================================================

DEGREE_GRID = [1, 2, 3]

ALPHA_GRID = [0.1, 1.0, 10.0, 100.0]

CV_SPLITS = 3

SCORING = "neg_mean_absolute_error"


# ============================================================
# 11. BUSINESS SUCCESS CRITERIA
# ============================================================

MAE_THRESHOLD = 5.0

RMSE_THRESHOLD = 8.0

R2_THRESHOLD = 0.70


# ============================================================
# 12. MODEL ARTIFACTS
# ============================================================

MODEL_PATH = (
    MODELS_DIR / "taxi_duration_model.joblib"
)


# ============================================================
# 13. REPORT PATHS
# ============================================================

DATA_QUALITY_REPORT_PATH = (
    REPORTS_DIR / "data_quality_report.csv"
)

DATA_CLEANING_REPORT_PATH = (
    REPORTS_DIR / "data_cleaning_report.csv"
)

EDA_REPORT_PATH = (
    REPORTS_DIR / "eda_statistical_summary.csv"
)

CORRELATION_REPORT_PATH = (
    REPORTS_DIR / "correlation_matrix.csv"
)

TEMPORAL_REPORT_PATH = (
    REPORTS_DIR / "temporal_analysis.csv"
)

MODEL_COMPARISON_PATH = (
    REPORTS_DIR / "model_comparison.csv"
)

FINAL_METRICS_PATH = (
    REPORTS_DIR / "final_test_metrics.csv"
)

BUSINESS_CRITERIA_PATH = (
    REPORTS_DIR / "business_success_criteria.csv"
)


# ============================================================
# 14. CONFIGURATION CHECK
# ============================================================

if __name__ == "__main__":

    print("===== PROJECT CONFIGURATION =====")

    print("Project root:", BASE_DIR)

    print("Target:", TARGET)

    print("Model:", MODEL_NAME)

    print("Total features:", len(MODEL_FEATURES))

    print("Polynomial degree:", POLYNOMIAL_DEGREE)

    print("Ridge alpha:", RIDGE_ALPHA)

    print("\n===== DATASET CHECK =====")

    print("Raw dataset:", RAW_DATA_PATH.exists())

    print("Cleaned dataset:", CLEANED_DATA_PATH.exists())

    print("Train dataset:", TRAIN_PATH.exists())

    print("Validation dataset:", VALIDATION_PATH.exists())

    print("Test dataset:", TEST_PATH.exists())

    print("Saved model:", MODEL_PATH.exists())

    # Data period

DATA_START_DATE = "2025-01-01"
DATA_END_DATE = "2025-02-01"

# Excluded trips

EXCLUDED_TRIPS_PATH = (
    REPORTS_DIR / "excluded_trips.csv"
)

CLEANED_PREVIEW_PATH = (
    PROCESSED_DATA_DIR / "nyc_taxi_cleaned_refactored.csv"
)
MORNING_RUSH_START = 7

MORNING_RUSH_END = 9

EVENING_RUSH_START = 16

EVENING_RUSH_END = 19


HISTORY_END_DATE = "2025-01-08"

TRAIN_END_DATE = "2025-01-22"

VALIDATION_END_DATE = "2025-01-26"


import os

MLFLOW_TRACKING_URI = os.getenv(
    "MLFLOW_TRACKING_URI",
    "http://127.0.0.1:5000"
)

MLFLOW_EXPERIMENT_NAME = "NYC-Taxi-Trip-Duration"


# MLflow Model Registry

REGISTERED_MODEL_NAME = "NYC-Taxi-Duration-Model"

MODEL_ALIAS = "candidate"
