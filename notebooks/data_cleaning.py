
# %% 1. Import Libraries

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from pathlib import Path

sns.set_theme(style="whitegrid")


# %% 2. Path Configuration

BASE_DIR = Path.cwd()

if BASE_DIR.name == "notebooks":
    BASE_DIR = BASE_DIR.parent

RAW_DIR = BASE_DIR / "data" / "raw"
PROCESSED_DIR = BASE_DIR / "data" / "processed"
REPORTS_DIR = BASE_DIR / "reports"

PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
REPORTS_DIR.mkdir(parents=True, exist_ok=True)


# %% 3. Load Datasets

df = pd.read_csv(
    RAW_DIR / "nyc_yellow_taxi_2025_01_sample.csv"
)

zones = pd.read_csv(
    RAW_DIR / "taxi_zone_lookup.csv"
)

print("Original dataset:", df.shape)


# %% 4. Copy Dataset

df_clean = df.copy()

initial_rows = len(df_clean)

cleaning_log = []
rejected_rows = []


# %% 5. Cleaning Utility Function

def apply_cleaning_rule(data, valid_mask, rule_name):

    before = len(data)

    valid_mask = valid_mask.fillna(False)

    excluded = data.loc[~valid_mask].copy()

    excluded["rejection_reason"] = rule_name

    rejected_rows.append(excluded)

    cleaned = data.loc[valid_mask].copy()

    after = len(cleaned)

    cleaning_log.append({
        "Cleaning_Step": rule_name,
        "Rows_Before": before,
        "Rows_Removed": before - after,
        "Rows_After": after
    })

    print(f"{rule_name}: {before - after} rows removed")

    return cleaned


# %% 6. Remove Duplicates

df_clean = apply_cleaning_rule(
    df_clean,
    ~df_clean.duplicated(),
    "Duplicate Removal"
)


# %% 7. Data Type Conversion

date_columns = [
    "tpep_pickup_datetime",
    "tpep_dropoff_datetime"
]

for col in date_columns:

    df_clean[col] = pd.to_datetime(
        df_clean[col],
        errors="coerce"
    )

df_clean["trip_distance"] = pd.to_numeric(
    df_clean["trip_distance"],
    errors="coerce"
)

print(df_clean.dtypes)


# %% 8. Handle Critical Missing Values

critical_columns = [
    "tpep_pickup_datetime",
    "tpep_dropoff_datetime",
    "PULocationID",
    "DOLocationID"
]

valid_mask = (
    df_clean[critical_columns]
    .notna()
    .all(axis=1)
)

df_clean = apply_cleaning_rule(
    df_clean,
    valid_mask,
    "Critical Missing Values"
)


# %% 9. Create Target Variable

df_clean["trip_duration_minutes"] = (
    df_clean["tpep_dropoff_datetime"]
    - df_clean["tpep_pickup_datetime"]
).dt.total_seconds() / 60

print("\nTarget Statistics:")
print(df_clean["trip_duration_minutes"].describe())


# %% 10. Remove Invalid Durations

valid_duration = (
    df_clean["trip_duration_minutes"].gt(0)
    & np.isfinite(df_clean["trip_duration_minutes"])
)

df_clean = apply_cleaning_rule(
    df_clean,
    valid_duration,
    "Invalid Duration"
)


# %% 11. Validate Monthly Data

valid_period = (
    (df_clean["tpep_pickup_datetime"] >= "2025-01-01")
    &
    (df_clean["tpep_pickup_datetime"] < "2025-02-01")
)

df_clean = apply_cleaning_rule(
    df_clean,
    valid_period,
    "Invalid Monthly Period"
)


# %% 12. Validate Distance

valid_distance = (
    df_clean["trip_distance"].isna()
    |
    (
        df_clean["trip_distance"].ge(0)
        & np.isfinite(df_clean["trip_distance"])
    )
)

df_clean = apply_cleaning_rule(
    df_clean,
    valid_distance,
    "Invalid Distance"
)


# %% 13. Validate Location IDs

valid_zones = zones["LocationID"]

valid_locations = (
    df_clean["PULocationID"].isin(valid_zones)
    &
    df_clean["DOLocationID"].isin(valid_zones)
)

df_clean = apply_cleaning_rule(
    df_clean,
    valid_locations,
    "Invalid Location"
)


# %% 14. Save Data Before Outlier Treatment

df_before_outlier = df_clean.copy()

print("\nBefore Outlier Treatment:")

print(
    df_before_outlier[
        "trip_duration_minutes"
    ].describe()
)


# %% 15. IQR Outlier Detection

Q1 = df_clean[
    "trip_duration_minutes"
].quantile(0.25)

Q3 = df_clean[
    "trip_duration_minutes"
].quantile(0.75)

IQR = Q3 - Q1

lower_bound = Q1 - 1.5 * IQR

upper_bound = Q3 + 1.5 * IQR

iqr_outliers = df_clean[
    (df_clean["trip_duration_minutes"] < lower_bound)
    |
    (df_clean["trip_duration_minutes"] > upper_bound)
]

print("\nIQR Analysis:")
print("Q1:", Q1)
print("Q3:", Q3)
print("IQR:", IQR)
print("Lower Bound:", lower_bound)
print("Upper Bound:", upper_bound)
print("Potential IQR Outliers:", len(iqr_outliers))


# %% 16. Extreme Duration Analysis

print("\nExtreme Duration Analysis:")

for limit in [60, 120, 180, 360, 720, 1440]:

    count = (
        df_clean["trip_duration_minutes"] > limit
    ).sum()

    percentage = count / len(df_clean) * 100

    print(
        f"Trips above {limit} minutes: "
        f"{count} ({percentage:.3f}%)"
    )


# %% 17. Business Rule - Outlier Treatment

MIN_DURATION = 1
MAX_DURATION = 180

valid_duration = (
    df_clean["trip_duration_minutes"]
    .between(MIN_DURATION, MAX_DURATION)
)

df_clean = apply_cleaning_rule(
    df_clean,
    valid_duration,
    "Duration Outside Business Scope"
)


# %% 18. Boxplot Before and After Treatment

fig, axes = plt.subplots(
    1, 2,
    figsize=(14, 5)
)

sns.boxplot(
    x=df_before_outlier["trip_duration_minutes"],
    ax=axes[0],
    color="salmon"
)

axes[0].set_title("Before Outlier Treatment")
axes[0].set_xlabel("Duration (minutes)")

sns.boxplot(
    x=df_clean["trip_duration_minutes"],
    ax=axes[1],
    color="seagreen"
)

axes[1].set_title("After Outlier Treatment")
axes[1].set_xlabel("Duration (minutes)")

plt.suptitle(
    "Data Cleaning - Trip Duration Analysis",
    fontsize=15,
    fontweight="bold"
)

plt.tight_layout()

plt.savefig(
    REPORTS_DIR / "outlier_treatment_boxplot.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()


# %% 19. Target Distribution After Cleaning

plt.figure(figsize=(12, 5))

sns.histplot(
    df_clean["trip_duration_minutes"],
    bins=60,
    kde=True,
    color="seagreen"
)

plt.axvline(
    df_clean["trip_duration_minutes"].mean(),
    color="red",
    linestyle="--",
    label="Mean"
)

plt.axvline(
    df_clean["trip_duration_minutes"].median(),
    color="orange",
    linestyle="--",
    label="Median"
)

plt.title(
    "Trip Duration Distribution After Cleaning",
    fontweight="bold"
)

plt.xlabel("Duration (minutes)")
plt.ylabel("Frequency")
plt.legend()

plt.tight_layout()

plt.savefig(
    REPORTS_DIR / "cleaned_target_distribution.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()


# %% 20. Final Data Validation

assert df_clean[critical_columns].notna().all().all()

assert df_clean[
    "trip_duration_minutes"
].between(
    MIN_DURATION,
    MAX_DURATION
).all()

assert df_clean["PULocationID"].isin(valid_zones).all()

assert df_clean["DOLocationID"].isin(valid_zones).all()

assert (
    df_clean["trip_distance"].isna()
    |
    df_clean["trip_distance"].ge(0)
).all()

print("\nFinal Validation: PASSED")


# %% 21. Cleaning Summary

final_rows = len(df_clean)

removed_rows = initial_rows - final_rows

retention_rate = final_rows / initial_rows * 100

print("\n===== CLEANING SUMMARY =====")

print("Initial Rows:", initial_rows)
print("Final Rows:", final_rows)
print("Removed Rows:", removed_rows)
print("Retention Rate:", round(retention_rate, 2), "%")

print("\nFinal Target Statistics:")

print(df_clean["trip_duration_minutes"].describe())

print("\nRemaining Missing Values:")

print(df_clean.isna().sum())


# %% 22. Create Cleaning Report

cleaning_report = pd.DataFrame(cleaning_log)

print("\nCleaning Report:")

print(cleaning_report.to_string(index=False))

cleaning_report.to_csv(
    REPORTS_DIR / "data_cleaning_report.csv",
    index=False
)


# %% 23. Export Rejected Rows

excluded_trips = pd.concat(
    rejected_rows,
    ignore_index=True
)

excluded_trips.to_csv(
    PROCESSED_DIR / "excluded_trips.csv",
    index=False
)


# %% 24. Export Clean Dataset

df_clean = df_clean.reset_index(drop=True)

df_clean.to_csv(
    PROCESSED_DIR / "nyc_taxi_cleaned.csv",
    index=False
)

print("\nClean dataset exported successfully.")
print("Final dataset shape:", df_clean.shape)
