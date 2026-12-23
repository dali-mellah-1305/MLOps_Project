import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from pathlib import Path

sns.set_theme(style="whitegrid")

BASE_DIR = Path(__file__).resolve().parent.parent

df = pd.read_csv(
    BASE_DIR / "data" / "processed" / "nyc_taxi_cleaned.csv",
    parse_dates=[
        "tpep_pickup_datetime",
        "tpep_dropoff_datetime"
    ]
)

zones = pd.read_csv(
    BASE_DIR / "data" / "raw" / "taxi_zone_lookup.csv"
)

print(df.shape)


# %% 2. Target Statistical Analysis

print(df["trip_duration_minutes"].describe())

print("Skewness:",
      df["trip_duration_minutes"].skew())

print("Kurtosis:",
      df["trip_duration_minutes"].kurt())


# %% 3. Target Distribution

target = df["trip_duration_minutes"]

# Filter extreme values for visualization
p99 = target.quantile(0.99)
target_filtered = target[target <= p99]

# Visualization
sns.set_theme(style="whitegrid")

plt.figure(figsize=(12, 6))

sns.histplot(
    target_filtered,
    bins=60,
    kde=True,
    color="steelblue",
    edgecolor="white",
    alpha=0.75
)

# Mean
plt.axvline(
    target_filtered.mean(),
    color="red",
    linestyle="--",
    linewidth=2,
    label=f"Mean: {target_filtered.mean():.2f} min"
)

# Median
plt.axvline(
    target_filtered.median(),
    color="green",
    linestyle="--",
    linewidth=2,
    label=f"Median: {target_filtered.median():.2f} min"
)

plt.title("Trip Duration Distribution (Below P99)",
          fontsize=16, fontweight="bold")

plt.xlabel("Trip Duration (minutes)", fontsize=12)
plt.ylabel("Frequency", fontsize=12)

plt.xlim(0, p99)
plt.legend()
plt.tight_layout()
plt.show()


# %% 4. Numerical Variables Distribution

numerical_columns = [
    "trip_distance",
    "passenger_count",
    "fare_amount",
    "total_amount"
]

df[numerical_columns].hist(
    bins=40,
    figsize=(12, 8),
    color="steelblue",
    edgecolor="white"
)

plt.suptitle("Numerical Features Distribution")
plt.tight_layout()
plt.show()



# %% 5. Categorical Analysis

fig, axes = plt.subplots(1, 2, figsize=(12, 4))

sns.countplot(
    data=df,
    x="VendorID",
    ax=axes[0],
    color="steelblue"
)

sns.countplot(
    data=df,
    x="payment_type",
    ax=axes[1],
    color="seagreen"
)

axes[0].set_title("Trips by Vendor")
axes[1].set_title("Payment Type Distribution")

plt.tight_layout()
plt.show()


# %% 6. Distance vs Trip Duration

sample = df.sample(
    n=min(5000, len(df)),
    random_state=42
)

plt.figure(figsize=(10, 5))

sns.scatterplot(
    data=sample,
    x="trip_distance",
    y="trip_duration_minutes",
    alpha=0.4
)

plt.title("Trip Distance vs Trip Duration")
plt.xlabel("Distance (miles)")
plt.ylabel("Duration (minutes)")
plt.show()

# %% 7. Regression Plot

plt.figure(figsize=(10, 5))

sns.regplot(
    data=sample,
    x="trip_distance",
    y="trip_duration_minutes",
    scatter_kws={"alpha": 0.3},
    line_kws={"color": "red"},
    ci=None
)

plt.title("Linear Relationship: Distance vs Duration")
plt.show()


# %% 8. Passengers vs Duration

plt.figure(figsize=(10, 5))

sns.boxplot(
    data=df,
    x="passenger_count",
    y="trip_duration_minutes",
    showfliers=False
)

plt.title("Trip Duration by Passenger Count")
plt.show()


# %% 9. Correlation Matrix

correlation_columns = [
    "trip_distance",
    "passenger_count",
    "fare_amount",
    "tip_amount",
    "total_amount",
    "trip_duration_minutes"
]

corr = df[correlation_columns].corr()

plt.figure(figsize=(10, 7))

sns.heatmap(
    corr,
    annot=True,
    fmt=".2f",
    cmap="coolwarm",
    center=0,
    vmin=-1,
    vmax=1
)

plt.title("Correlation Matrix")
plt.tight_layout()
plt.show()


# %% 10. Temporal Features for EDA

df["pickup_hour"] = (
    df["tpep_pickup_datetime"].dt.hour
)

df["pickup_day"] = (
    df["tpep_pickup_datetime"].dt.day_name()
)

df["pickup_date"] = (
    df["tpep_pickup_datetime"].dt.date
)


# %% 11. Trips by Hour

hourly_trips = (
    df.groupby("pickup_hour")
    .size()
    .reindex(range(24), fill_value=0)
)

plt.figure(figsize=(12, 5))

sns.lineplot(
    x=hourly_trips.index,
    y=hourly_trips.values,
    marker="o"
)

plt.xticks(range(24))
plt.title("Number of Trips by Hour")
plt.xlabel("Pickup Hour")
plt.ylabel("Number of Trips")
plt.show()


# %% 12. Average Duration by Hour

hourly_duration = (
    df.groupby("pickup_hour")["trip_duration_minutes"]
    .mean()
)

plt.figure(figsize=(12, 5))

sns.lineplot(
    x=hourly_duration.index,
    y=hourly_duration.values,
    marker="o",
    color="darkorange"
)

plt.xticks(range(24))
plt.title("Average Trip Duration by Hour")
plt.xlabel("Pickup Hour")
plt.ylabel("Average Duration (minutes)")
plt.show()


# %% 13. Duration by Day of Week

day_order = [
    "Monday", "Tuesday", "Wednesday",
    "Thursday", "Friday",
    "Saturday", "Sunday"
]

daily_duration = (
    df.groupby("pickup_day")["trip_duration_minutes"]
    .mean()
    .reindex(day_order)
)

plt.figure(figsize=(10, 5))

sns.barplot(
    x=daily_duration.index,
    y=daily_duration.values,
    color="steelblue"
)

plt.title("Average Duration by Day of Week")
plt.ylabel("Average Duration (minutes)")
plt.xticks(rotation=30)
plt.tight_layout()
plt.show()


# %% 14. Temporal Heatmap

heatmap_data = df.pivot_table(
    index="pickup_day",
    columns="pickup_hour",
    values="trip_duration_minutes",
    aggfunc="mean"
).reindex(day_order)

plt.figure(figsize=(16, 6))

sns.heatmap(
    heatmap_data,
    cmap="YlOrRd",
    annot=True,
    fmt=".0f"
)

plt.title("Average Trip Duration by Day and Hour")
plt.xlabel("Hour")
plt.ylabel("Day")
plt.tight_layout()
plt.show()


# %% 15. Merge Pickup Zones

pickup_zones = zones.rename(columns={
    "LocationID": "PULocationID",
    "Borough": "Pickup_Borough",
    "Zone": "Pickup_Zone"
})

df = df.merge(
    pickup_zones[
        ["PULocationID", "Pickup_Borough", "Pickup_Zone"]
    ],
    on="PULocationID",
    how="left",
    validate="many_to_one"
)

print(df[[
    "PULocationID",
    "Pickup_Borough",
    "Pickup_Zone"
]].head())

# %% 16. Merge Dropoff Zones

dropoff_zones = zones.rename(columns={
    "LocationID": "DOLocationID",
    "Borough": "Dropoff_Borough",
    "Zone": "Dropoff_Zone"
})

df = df.merge(
    dropoff_zones[
        ["DOLocationID", "Dropoff_Borough", "Dropoff_Zone"]
    ],
    on="DOLocationID",
    how="left",
    validate="many_to_one"
)

# %% 17. Average Duration by Borough

plt.figure(figsize=(10, 5))

sns.barplot(
    data=df,
    x="Pickup_Borough",
    y="trip_duration_minutes",
    color="steelblue",
    errorbar=None
)

plt.title("Average Trip Duration by Pickup Borough")
plt.xticks(rotation=30)
plt.tight_layout()
plt.show()

# %% 18. Top 10 Pickup Zones

top_zones = df["Pickup_Zone"].value_counts().head(10)

plt.figure(figsize=(10, 6))

sns.barplot(
    x=top_zones.values,
    y=top_zones.index,
    color="steelblue"
)

plt.title("Top 10 Pickup Zones")
plt.xlabel("Number of Trips")
plt.show()

# %% 19. Export EDA Summary

REPORTS_DIR = BASE_DIR / "reports"

REPORTS_DIR.mkdir(exist_ok=True)

df.describe().T.to_csv(
    REPORTS_DIR / "eda_statistical_summary.csv"
)

corr.to_csv(
    REPORTS_DIR / "correlation_matrix.csv"
)

heatmap_data.to_csv(
    REPORTS_DIR / "temporal_analysis.csv"
)

print("EDA reports saved successfully.")