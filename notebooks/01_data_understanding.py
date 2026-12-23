import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px


from pathlib import Path

pd.set_option("display.max_columns", None)

sns.set_theme(style="whitegrid")


BASE_DIR = Path.cwd()

if BASE_DIR.name == "notebooks":
    BASE_DIR = BASE_DIR.parent

RAW_DATA_DIR = BASE_DIR / "data" / "raw"

print(RAW_DATA_DIR)


df = pd.read_csv(
    RAW_DATA_DIR / "nyc_yellow_taxi_2025_01_sample.csv"
)

zones = pd.read_csv(
    RAW_DATA_DIR / "taxi_zone_lookup.csv"
)

print("Taxi dataset:", df.shape)
print("Zones dataset:", zones.shape)


# %% 5. First Observations

print(df.head())
print(zones.head())

# %% 9. Missing Values

print(df.isna().sum())
print(zones.isna().sum())

quality_report = pd.DataFrame({
    "Data_Type": df.dtypes.astype(str),
    "Missing_Count": df.isna().sum(),
    "Unique_Values": df.nunique()
    })


print(quality_report)


# %% 11. Missing Values Visualization

missing = df.isna().mean() * 100
missing = missing[missing > 0].sort_values(
    ascending=False
)

plt.figure(figsize=(10, 5))

sns.barplot(
    x=missing.values,
    y=missing.index,
    color="steelblue"
)

plt.title("Missing Values Percentage")
plt.xlabel("Percentage (%)")
plt.ylabel("Features")
plt.tight_layout()
plt.show()


duplicates = df.duplicated().sum()

print("Total duplicates:", duplicates)


# %% 13. Date Conversion

df["tpep_pickup_datetime"] = pd.to_datetime(
    df["tpep_pickup_datetime"],
    errors="coerce"
)

df["tpep_dropoff_datetime"] = pd.to_datetime(
    df["tpep_dropoff_datetime"],
    errors="coerce"
)

print(df.dtypes)


# %% 14. Temporal Consistency

invalid_dates = df[
    df["tpep_dropoff_datetime"]
    < df["tpep_pickup_datetime"]
]

print("Invalid trips:", len(invalid_dates))
print(invalid_dates.head())




# %% 15. Numerical Validity

print("Negative distances:",
      (df["trip_distance"] < 0).sum())

print("Zero distances:",
      (df["trip_distance"] == 0).sum())

print("Negative fares:",
      (df["fare_amount"] < 0).sum())

print("Zero passengers:",
      (df["passenger_count"] == 0).sum())

print("Negative passengers:",
      (df["passenger_count"] < 0).sum())



# %% 16. Referential Integrity

valid_zones = zones["LocationID"]

invalid_pickup = (
    ~df["PULocationID"].isin(valid_zones)
).sum()

invalid_dropoff = (
    ~df["DOLocationID"].isin(valid_zones)
).sum()

print("Invalid Pickup Zones:", invalid_pickup)
print("Invalid Dropoff Zones:", invalid_dropoff)


# %% 17. Export Quality Report

REPORTS_DIR = BASE_DIR / "reports"

REPORTS_DIR.mkdir(
    parents=True,
    exist_ok=True
)

quality_report.to_csv(
    REPORTS_DIR / "data_quality_report.csv"
)

print("Quality report exported successfully.")