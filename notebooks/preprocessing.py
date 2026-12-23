# %% 1. Import Libraries

import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt

from pathlib import Path

from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder
from sklearn.preprocessing import StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression
from sklearn.base import clone

from statsmodels.stats.outliers_influence import (
    variance_inflation_factor
)

import statsmodels.api as sm 


# %% 2. Load Datasets

BASE_DIR = Path.cwd()

if BASE_DIR.name == "notebooks":
    BASE_DIR = BASE_DIR.parent

DATA_DIR = BASE_DIR / "data" / "processed"

train = pd.read_csv(DATA_DIR / "train.csv")
val = pd.read_csv(DATA_DIR / "validation.csv")
test = pd.read_csv(DATA_DIR / "test.csv")

print("Train:", train.shape)
print("Validation:", val.shape)
print("Test:", test.shape)


# %% 3. Separate X and y

target = "trip_duration_minutes"

excluded_columns = [
    target,
    "tpep_pickup_datetime"
]

X_train = train.drop(columns=excluded_columns)
y_train = train[target]

X_val = val.drop(columns=excluded_columns)
y_val = val[target]

X_test = test.drop(columns=excluded_columns)
y_test = test[target]

print("X_train:", X_train.shape)
print("y_train:", y_train.shape)


# %% 4. Feature Groups

numerical_features = [
    "hour_sin",
    "hour_cos",
    "day_sin",
    "day_cos",
    "estimated_distance",
    "historical_duration",
    "route_count"
]

categorical_features = [
    "PULocationID",
    "DOLocationID"
]

binary_features = [
    "is_weekend",
    "is_rush_hour",
    "same_borough"
]

# %% 5. VIF Analysis

vif_features = numerical_features + binary_features

X_vif = X_train[vif_features].copy()

X_vif = X_vif.fillna(X_vif.median())

# Remove constant columns
X_vif = X_vif.loc[:, X_vif.nunique() > 1]

X_vif = sm.add_constant(
    X_vif.astype(float)
)

vif_report = pd.DataFrame({
    "Feature": X_vif.columns,
    "VIF": [
        variance_inflation_factor(
            X_vif.values, i
        )
        for i in range(X_vif.shape[1])
    ]
})

vif_report = vif_report[
    vif_report["Feature"] != "const"
]

vif_report = vif_report.sort_values(
    "VIF", ascending=False
)

print(vif_report)


# %% 6. VIF Visualization

vif_plot = vif_report.replace(
    [np.inf, -np.inf], np.nan
).dropna(subset=["VIF"])

plt.figure(figsize=(10, 6))

sns.barplot(
    data=vif_plot,
    x="VIF",
    y="Feature",
    color="steelblue"
)

plt.axvline(
    5,
    color="orange",
    linestyle="--",
    label="VIF = 5"
)

plt.axvline(
    10,
    color="red",
    linestyle="--",
    label="VIF = 10"
)

plt.title("Multicollinearity Analysis")
plt.legend()
plt.tight_layout()
plt.show()

print("Infinite VIF:")
print(vif_report[np.isinf(vif_report["VIF"])])


# %% 7. Numerical Preprocessing

numerical_pipeline = Pipeline(
    steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ]
)


# %% 8. Categorical Preprocessing

categorical_pipeline = Pipeline(
    steps=[
        (
            "imputer",
            SimpleImputer(strategy="most_frequent")
        ),
        (
            "encoder",
            OneHotEncoder(
                handle_unknown="ignore",
                drop="first"
            )
        )
    ]
)


# %% 9. Binary Preprocessing

binary_pipeline = Pipeline(
    steps=[
        (
            "imputer",
            SimpleImputer(strategy="most_frequent")
        )
    ]
)


# %% 10. ColumnTransformer

preprocessor = ColumnTransformer(
    transformers=[
        (
            "num",
            numerical_pipeline,
            numerical_features
        ),
        (
            "cat",
            categorical_pipeline,
            categorical_features
        ),
        (
            "bin",
            binary_pipeline,
            binary_features
        )
    ],
    remainder="drop"
)


# %% 11. Verify Preprocessing

preview = clone(preprocessor)

X_train_transformed = preview.fit_transform(
    X_train
)

X_val_transformed = preview.transform(
    X_val
)

print("Before:", X_train.shape)

print("Train after:",
      X_train_transformed.shape)

print("Validation after:",
      X_val_transformed.shape)


# %% 12. Feature Names

feature_names = preview.get_feature_names_out()

print("Number of transformed features:",
      len(feature_names))

print(feature_names[:20])


# %% 13. ML Pipeline

ml_pipeline = Pipeline(
    steps=[
        ("preprocessing", preprocessor),
        ("model", LinearRegression())
    ]
)

print(ml_pipeline)


ml_pipeline.fit(X_train, y_train)
predictions = ml_pipeline.predict(X_val)


# %% 14. Save Reports

REPORTS_DIR = BASE_DIR / "reports"

REPORTS_DIR.mkdir(exist_ok=True)

vif_report.to_csv(
    REPORTS_DIR / "vif_report.csv",
    index=False
)

print("VIF report saved.")