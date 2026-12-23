import argparse
import logging

import pandas as pd

from pathlib import Path

from src.config import (
    RAW_DATA_PATH,
    ZONE_LOOKUP_PATH,
    CLEANED_DATA_PATH,
    DATA_CLEANING_REPORT_PATH,
    EXCLUDED_TRIPS_PATH,
    TARGET,
    PICKUP_DATETIME,
    DROPOFF_DATETIME,
    MIN_TRIP_DURATION,
    MAX_TRIP_DURATION,
    MIN_TRIP_DISTANCE,
    DATA_START_DATE,
    DATA_END_DATE
)


# ============================================================
# 1. LOGGER
# ============================================================

logger = logging.getLogger(__name__)


# ============================================================
# 2. LOAD DATA
# ============================================================

def load_data(path: Path) -> pd.DataFrame:
    """
    Load a CSV dataset.
    """

    if not path.is_file():
        raise FileNotFoundError(
            f"File not found: {path}"
        )

    df = pd.read_csv(path)

    logger.info(
        "Loaded %s: %s rows",
        path.name,
        len(df)
    )

    return df


# ============================================================
# 3. VALIDATE REQUIRED COLUMNS
# ============================================================

def validate_columns(df: pd.DataFrame) -> None:
    """
    Check whether all required columns exist.
    """

    required_columns = [
        PICKUP_DATETIME,
        DROPOFF_DATETIME,
        "trip_distance",
        "PULocationID",
        "DOLocationID"
    ]

    missing_columns = [
        col for col in required_columns
        if col not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing columns: {missing_columns}"
        )

    logger.info("Column validation passed")


# ============================================================
# 4. GENERIC CLEANING RULE
# ============================================================

def apply_cleaning_rule(
    df: pd.DataFrame,
    valid_mask: pd.Series,
    rule_name: str,
    report: list | None = None,
    excluded: list | None = None
) -> pd.DataFrame:
    """
    Apply a cleaning rule and record audit information when requested.
    """

    rows_before = len(df)

    valid_mask = valid_mask.fillna(False)

    cleaned_df = df.loc[valid_mask].copy()

    rows_after = len(cleaned_df)
    rows_removed = rows_before - rows_after

    if excluded is not None and rows_removed > 0:
        removed_rows = df.loc[~valid_mask].copy()
        removed_rows["exclusion_reason"] = rule_name
        excluded.append(removed_rows)

    if report is not None:
        report.append({
            "Rule": rule_name,
            "Rows_Before": rows_before,
            "Rows_Removed": rows_removed,
            "Rows_After": rows_after
        })

    logger.info(
        "%s | Rows removed: %s",
        rule_name,
        rows_removed
    )

    return cleaned_df


# ============================================================
# 5. REMOVE DUPLICATES
# ============================================================

def remove_duplicates(df, report=None, excluded=None):

    valid_mask = ~df.duplicated()

    return apply_cleaning_rule(
        df,
        valid_mask,
        "Duplicate rows",
        report,
        excluded
    )


# ============================================================
# 6. CONVERT DATETIME
# ============================================================

def convert_datetime(df: pd.DataFrame) -> pd.DataFrame:

    df = df.copy()

    df[PICKUP_DATETIME] = pd.to_datetime(
        df[PICKUP_DATETIME],
        errors="coerce"
    )

    df[DROPOFF_DATETIME] = pd.to_datetime(
        df[DROPOFF_DATETIME],
        errors="coerce"
    )

    return df


# ============================================================
# 7. CALCULATE TARGET
# ============================================================

def calculate_duration(df: pd.DataFrame) -> pd.DataFrame:

    df = df.copy()

    df[TARGET] = (
        df[DROPOFF_DATETIME]
        - df[PICKUP_DATETIME]
    ).dt.total_seconds() / 60

    logger.info("Trip duration calculated")

    return df


# ============================================================
# 8. REMOVE INVALID TRIPS
# ============================================================

def filter_invalid_trips(df, report=None, excluded=None):

    valid_mask = (
        df[PICKUP_DATETIME].notna()
        & df[DROPOFF_DATETIME].notna()
        & df[TARGET].gt(0)
    )

    return apply_cleaning_rule(
        df,
        valid_mask,
        "Invalid trips",
        report,
        excluded
    )


# ============================================================
# 9. FILTER DATA PERIOD
# ============================================================

def filter_data_period(df, report=None, excluded=None):

    valid_mask = (
        df[PICKUP_DATETIME].ge(
            pd.Timestamp(DATA_START_DATE)
        )
        & df[PICKUP_DATETIME].lt(
            pd.Timestamp(DATA_END_DATE)
        )
    )

    return apply_cleaning_rule(
        df,
        valid_mask,
        "Out of period",
        report,
        excluded
    )


# ============================================================
# 10. FILTER INVALID DISTANCES
# ============================================================

def filter_invalid_distances(df, report=None, excluded=None):

    df = df.copy()

    df["trip_distance"] = pd.to_numeric(
        df["trip_distance"],
        errors="coerce"
    )

    valid_mask = (
        df["trip_distance"].ge(MIN_TRIP_DISTANCE)
        | df["trip_distance"].isna()
    )

    return apply_cleaning_rule(
        df,
        valid_mask,
        "Invalid distances",
        report,
        excluded
    )


# ============================================================
# 11. FILTER INVALID ZONES
# ============================================================

def filter_invalid_zones(
    df,
    zone_lookup,
    report=None,
    excluded=None
):

    if "LocationID" not in zone_lookup.columns:

        raise ValueError(
            "LocationID missing from zone lookup"
        )

    valid_zones = zone_lookup["LocationID"]

    valid_mask = (
        df["PULocationID"].isin(valid_zones)
        & df["DOLocationID"].isin(valid_zones)
    )

    return apply_cleaning_rule(
        df,
        valid_mask,
        "Invalid taxi zones",
        report,
        excluded
    )


# ============================================================
# 12. OUTLIER TREATMENT
# ============================================================

def handle_outliers(df, report=None, excluded=None):

    valid_mask = df[TARGET].between(
        MIN_TRIP_DURATION,
        MAX_TRIP_DURATION
    )

    return apply_cleaning_rule(
        df,
        valid_mask,
        "Duration outliers",
        report,
        excluded
    )


# ============================================================
# 13. VALIDATE CLEANED DATA
# ============================================================

def validate_cleaned_data(
    df: pd.DataFrame
) -> None:

    if df.empty:

        raise ValueError(
            "Cleaned dataset is empty"
        )

    if df[TARGET].isna().any():

        raise ValueError(
            "Missing values in target"
        )

    if not df[TARGET].between(
        MIN_TRIP_DURATION,
        MAX_TRIP_DURATION
    ).all():

        raise ValueError(
            "Invalid trip durations detected"
        )

    logger.info(
        "Cleaned data validation passed"
    )


# ============================================================
# 14. DATA CLEANING PIPELINE
# ============================================================

def clean_data(
    df: pd.DataFrame,
    zones: pd.DataFrame
):

    report = []

    excluded = []

    validate_columns(df)

    df = remove_duplicates(
        df, report, excluded
    )

    df = convert_datetime(df)

    df = calculate_duration(df)

    df = filter_invalid_trips(
        df, report, excluded
    )

    df = filter_data_period(
        df, report, excluded
    )

    df = filter_invalid_distances(
        df, report, excluded
    )

    df = filter_invalid_zones(
        df, zones, report, excluded
    )

    df = handle_outliers(
        df, report, excluded
    )

    validate_cleaned_data(df)

    report_df = pd.DataFrame(report)

    if excluded:

        excluded_df = pd.concat(
            excluded,
            ignore_index=True
        )

    else:

        excluded_df = pd.DataFrame(
            columns=list(df.columns)
            + ["exclusion_reason"]
        )

    return df, report_df, excluded_df


# ============================================================
# 15. SAVE RESULTS
# ============================================================

def save_data(
    df: pd.DataFrame,
    path: Path
) -> None:

    path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    df.to_csv(
        path,
        index=False
    )

    logger.info(
        "File saved: %s",
        path
    )


def get_output_path(
    path: Path,
    publish: bool
) -> Path:

    if publish:
        return path

    return path.with_name(
        f"{path.stem}_refactored{path.suffix}"
    )


# ============================================================
# 16. MAIN FUNCTION
# ============================================================

def main(publish: bool = False):

    logger.info(
        "Data cleaning pipeline started"
    )

    df = load_data(RAW_DATA_PATH)

    zones = load_data(ZONE_LOOKUP_PATH)

    original_rows = len(df)

    cleaned_df, report_df, excluded_df = clean_data(
        df,
        zones
    )

    save_data(
        cleaned_df,
        get_output_path(
            CLEANED_DATA_PATH,
            publish
        )
    )

    save_data(
        report_df,
        get_output_path(
            DATA_CLEANING_REPORT_PATH,
            publish
        )
    )

    save_data(
        excluded_df,
        get_output_path(
            EXCLUDED_TRIPS_PATH,
            publish
        )
    )

    print("\n===== CLEANING SUMMARY =====")

    print("Original rows:", original_rows)

    print("Cleaned rows:", len(cleaned_df))

    print(
        "Removed rows:",
        original_rows - len(cleaned_df)
    )

    print("\n===== CLEANING REPORT =====")

    print(report_df.to_string(index=False))

    print("\n===== TARGET STATISTICS =====")

    print(cleaned_df[TARGET].describe())

    logger.info(
        "Data cleaning pipeline completed"
    )


# ============================================================
# 17. EXECUTION
# ============================================================

if __name__ == "__main__":

    logging.basicConfig(
        level=logging.INFO,
        format=(
            "%(asctime)s | "
            "%(levelname)s | "
            "%(message)s"
        )
    )

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--publish",
        action="store_true",
        help="Replace the existing cleaned data and reports"
    )

    args = parser.parse_args()

    main(publish=args.publish)


    
