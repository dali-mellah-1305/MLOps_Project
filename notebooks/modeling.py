# %% 1. Import Libraries

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from pathlib import Path
from time import perf_counter

from sklearn.dummy import DummyRegressor

from sklearn.linear_model import (
    LinearRegression,
    Ridge,
    Lasso,
    ElasticNet
)

from sklearn.preprocessing import (
    StandardScaler,
    OneHotEncoder,
    PolynomialFeatures
)

from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.base import clone

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)


# %% 2. Load Datasets

BASE_DIR = Path.cwd()

if BASE_DIR.name == "notebooks":
    BASE_DIR = BASE_DIR.parent

DATA_DIR = BASE_DIR / "data" / "processed"

train = pd.read_csv(DATA_DIR / "train.csv")
val = pd.read_csv(DATA_DIR / "validation.csv")

target = "trip_duration_minutes"

metadata = [
    target,
    "tpep_pickup_datetime"
]

X_train = train.drop(columns=metadata)
y_train = train[target]

X_val = val.drop(columns=metadata)
y_val = val[target]

print("X_train:", X_train.shape)
print("X_val:", X_val.shape)


# %% 3. Feature Groups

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


# %% 4. Build Preprocessor

numerical_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

categorical_pipeline = Pipeline([
    ("imputer", SimpleImputer(
        strategy="most_frequent"
    )),
    ("encoder", OneHotEncoder(
        handle_unknown="ignore",
        drop="first"
    ))
])

binary_pipeline = Pipeline([
    ("imputer", SimpleImputer(
        strategy="most_frequent"
    ))
])

preprocessor = ColumnTransformer([
    ("num", numerical_pipeline, numerical_features),
    ("cat", categorical_pipeline, categorical_features),
    ("bin", binary_pipeline, binary_features)
])


# %% 5. Evaluation Function

results = []

def evaluate_model(name, model):

    start_time = perf_counter()

    model.fit(X_train, y_train)

    training_time = perf_counter() - start_time

    y_pred_train = model.predict(X_train)
    y_pred_val = model.predict(X_val)

    mse = mean_squared_error(
        y_val, y_pred_val
    )

    metrics = {
        "Model": name,

        "MAE": mean_absolute_error(
            y_val, y_pred_val
        ),

        "MSE": mse,

        "RMSE": np.sqrt(mse),

        "R2_Train": r2_score(
            y_train, y_pred_train
        ),

        "R2_Validation": r2_score(
            y_val, y_pred_val
        ),

        "Training_Time": training_time
    }

    results.append(metrics)

    print(pd.Series(metrics))

    return model


# %% 6. Dummy Regressor

baseline = Pipeline([
    ("preprocessing", clone(preprocessor)),
    ("model", DummyRegressor(strategy="median"))
])

baseline = evaluate_model(
    "Dummy Regressor",
    baseline
)

# %% 7. Simple Linear Regression

simple_preprocessor = ColumnTransformer([
    (
        "distance",
        SimpleImputer(strategy="median"),
        ["estimated_distance"]
    )
])

slr = Pipeline([
    ("preprocessing", simple_preprocessor),
    ("model", LinearRegression())
])

slr = evaluate_model(
    "Simple Linear Regression",
    slr
)


# %% 8. SLR Interpretation

model = slr.named_steps["model"]

print("Intercept:", model.intercept_)
print("Slope:", model.coef_[0])


# %% SLR Error Analysis

predictions = slr.predict(X_val)

error_analysis = pd.DataFrame({
    "Actual": y_val,
    "Predicted": predictions
})

error_analysis["Residual"] = (
    error_analysis["Actual"]
    - error_analysis["Predicted"]
)

error_analysis["Absolute_Error"] = (
    error_analysis["Residual"].abs()
)

print(
    error_analysis.sort_values(
        by="Absolute_Error",
        ascending=False
    ).head(10)
)


# %% 9. Multiple Linear Regression

mlr = Pipeline([
    ("preprocessing", clone(preprocessor)),
    ("model", LinearRegression())
])

mlr = evaluate_model(
    "Multiple Linear Regression",
    mlr
)


# %% 10. MLR Coefficients

feature_names = (
    mlr.named_steps["preprocessing"]
    .get_feature_names_out()
)

coefficients = mlr.named_steps["model"].coef_

coef_df = pd.DataFrame({
    "Feature": feature_names,
    "Coefficient": coefficients
})

coef_df["Absolute_Coefficient"] = (
    coef_df["Coefficient"].abs()
)

coef_df = coef_df.sort_values(
    "Absolute_Coefficient",
    ascending=False
)

print(coef_df.head(15))


# %% 11. Polynomial Preprocessing

polynomial_numerical_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),

    ("poly", PolynomialFeatures(
        degree=2,
        include_bias=False
    )),

    ("scaler", StandardScaler())
])

polynomial_preprocessor = ColumnTransformer([
    (
        "num",
        polynomial_numerical_pipeline,
        numerical_features
    ),
    (
        "cat",
        clone(categorical_pipeline),
        categorical_features
    ),
    (
        "bin",
        clone(binary_pipeline),
        binary_features
    )
])

# %% 12. Polynomial Regression

polynomial_model = Pipeline([
    ("preprocessing", polynomial_preprocessor),
    ("model", LinearRegression())
])

polynomial_model = evaluate_model(
    "Polynomial Regression",
    polynomial_model
)

# %% 13. Ridge Regression

ridge = Pipeline([
    ("preprocessing", clone(preprocessor)),

    ("model", Ridge(
        alpha=1.0,
        solver="lsqr"
    ))
])

ridge = evaluate_model(
    "Ridge Regression",
    ridge
)


# %% 14. Lasso Regression

lasso = Pipeline([
    ("preprocessing", clone(preprocessor)),

    ("model", Lasso(
        alpha=0.01,
        max_iter=10000
    ))
])

lasso = evaluate_model(
    "Lasso Regression",
    lasso
)


# %% 15. Lasso Feature Selection

lasso_features = (
    lasso.named_steps["preprocessing"]
    .get_feature_names_out()
)

lasso_coefficients = (
    lasso.named_steps["model"].coef_
)

lasso_report = pd.DataFrame({
    "Feature": lasso_features,
    "Coefficient": lasso_coefficients
})

selected_features = lasso_report[
    lasso_report["Coefficient"].abs() > 1e-8
]

removed_features = lasso_report[
    lasso_report["Coefficient"].abs() <= 1e-8
]

print("Total features:", len(lasso_report))

print("Selected features:", len(selected_features))

print("Zero or near-zero coefficients:",
      len(removed_features))

print(removed_features.head(10))


# %% 16. Elastic Net

elastic_net = Pipeline([
    ("preprocessing", clone(preprocessor)),

    ("model", ElasticNet(
        alpha=0.01,
        l1_ratio=0.5,
        max_iter=10000
    ))
])

elastic_net = evaluate_model(
    "Elastic Net",
    elastic_net
)



# %% 17. Model Comparison

results_df = pd.DataFrame(results)

results_df = results_df.drop_duplicates(
    subset="Model",
    keep="last"
)

results_df["Generalization_Gap"] = (
    results_df["R2_Train"]
    - results_df["R2_Validation"]
)

results_df = results_df.sort_values(
    by="MAE",
    ascending=True
)

print("\n===== MODEL COMPARISON =====")

print(
    results_df.round(4).to_string(index=False)
)


# %% 18. MAE Comparison

plt.figure(figsize=(12, 6))

sns.barplot(
    data=results_df,
    x="MAE",
    y="Model",
    color="steelblue"
)

plt.title(
    "Model Comparison - Validation MAE",
    fontsize=15,
    fontweight="bold"
)

plt.xlabel("MAE (minutes)")
plt.ylabel("Model")

plt.tight_layout()
plt.show()


# %% 19. R2 Comparison

r2_comparison = results_df.melt(
    id_vars="Model",
    value_vars=[
        "R2_Train",
        "R2_Validation"
    ],
    var_name="Dataset",
    value_name="R2"
)

plt.figure(figsize=(12, 6))

sns.barplot(
    data=r2_comparison,
    x="R2",
    y="Model",
    hue="Dataset"
)

plt.title("Training vs Validation R²")

plt.tight_layout()
plt.show()


# %% 20. Export Model Results

REPORTS_DIR = BASE_DIR / "reports"

REPORTS_DIR.mkdir(exist_ok=True)

results_df.to_csv(
    REPORTS_DIR / "model_comparison.csv",
    index=False
)

lasso_report.to_csv(
    REPORTS_DIR / "lasso_coefficients.csv",
    index=False
)

coef_df.to_csv(
    REPORTS_DIR / "mlr_coefficients.csv",
    index=False
)

print("Model reports exported successfully.")


# %% 21. Best Candidate

best_result = results_df.iloc[0]

print("\n===== BEST CANDIDATE =====")

print("Model:", best_result["Model"])
print("MAE:", best_result["MAE"])
print("RMSE:", best_result["RMSE"])
print("R2:", best_result["R2_Validation"])


print("Train max duration:",
      y_train.max())

print("Validation max duration:",
      y_val.max())

print("Train above 180:",
      (y_train > 180).sum())

print("Validation above 180:",
      (y_val > 180).sum())

# %% 22. Cross Validation Imports

from sklearn.model_selection import (
    TimeSeriesSplit,
    GridSearchCV
)


# %% 23. Temporal Cross Validation

pickup = pd.to_datetime(
    train["tpep_pickup_datetime"]
)

completion = pickup + pd.to_timedelta(
    y_train, unit="m"
)

trip_days = pickup.dt.normalize()

days = pd.DatetimeIndex(
    trip_days.unique()
).sort_values()

tscv = TimeSeriesSplit(n_splits=3)

cv_folds = []

for train_days, val_days in tscv.split(days):

    validation_start = days[val_days[0]]

    train_mask = (
        trip_days.isin(days[train_days])
        & (completion < validation_start)
    )

    val_mask = trip_days.isin(days[val_days])

    train_idx = np.flatnonzero(train_mask)

    val_idx = np.flatnonzero(val_mask)

    cv_folds.append((train_idx, val_idx))

    print(
        "Fold:",
        len(train_idx),
        "train /",
        len(val_idx),
        "validation"
    )


    # %% 24. Polynomial Ridge Pipeline

poly_ridge = Pipeline([
    (
        "preprocessing",
        clone(polynomial_preprocessor)
    ),
    (
        "model",
        Ridge(solver="lsqr")
    )
])

poly_param_grid = {
    "preprocessing__num__poly__degree": [
        1, 2, 3
    ],

    "model__alpha": [
        0.1, 1.0, 10.0, 100.0
    ]
}


# %% 25. Polynomial Ridge Grid Search

poly_search = GridSearchCV(
    estimator=poly_ridge,
    param_grid=poly_param_grid,
    cv=cv_folds,
    scoring="neg_mean_absolute_error",
    n_jobs=2,
    verbose=1,
    refit=True
)

poly_search.fit(X_train, y_train)

print("Best Parameters:")

print(poly_search.best_params_)

print("Best CV MAE:",
      -poly_search.best_score_)


# %% 26. Evaluation of Tuned Polynomial Ridge

best_poly = poly_search.best_estimator_

predictions = best_poly.predict(X_val)

print("Validation MAE:",
      mean_absolute_error(y_val, predictions))

print("Validation RMSE:",
      np.sqrt(
          mean_squared_error(y_val, predictions)
      ))

print("Validation R2:",
      r2_score(y_val, predictions))


# %% 27. Ridge Hyperparameter Tuning

ridge_pipeline = Pipeline([
    ("preprocessing", clone(preprocessor)),
    ("model", Ridge(solver="lsqr"))
])

ridge_param_grid = {
    "model__alpha": [
        0.01, 0.1, 1, 10, 100
    ]
}

ridge_search = GridSearchCV(
    estimator=ridge_pipeline,
    param_grid=ridge_param_grid,
    cv=cv_folds,
    scoring="neg_mean_absolute_error",
    n_jobs=2,
    refit=True
)

ridge_search.fit(X_train, y_train)

print("Best Alpha:", ridge_search.best_params_)

print("Best CV MAE:",
      -ridge_search.best_score_)

ridge_predictions = (
    ridge_search.best_estimator_.predict(X_val)
)

print("Validation MAE:",
      mean_absolute_error(
          y_val, ridge_predictions
      ))



# %% 28. Save Hyperparameter Search Results

poly_cv_report = pd.DataFrame(
    poly_search.cv_results_
)

ridge_cv_report = pd.DataFrame(
    ridge_search.cv_results_
)

poly_cv_report.to_csv(
    REPORTS_DIR / "polynomial_cv_results.csv",
    index=False
)

ridge_cv_report.to_csv(
    REPORTS_DIR / "ridge_cv_results.csv",
    index=False
)

print("Cross-validation reports saved.")

print("Best Parameters:")
print(poly_search.best_params_)

print("Best CV MAE:")
print(-poly_search.best_score_)

print("CV Standard Deviation:")
print(
    poly_search.cv_results_["std_test_score"][
        poly_search.best_index_
    ]
)

# %% 29. Hyperparameter Heatmap

cv_results = pd.DataFrame(
    poly_search.cv_results_
)

cv_results["CV_MAE"] = (
    -cv_results["mean_test_score"]
)

heatmap_data = cv_results.pivot_table(
    index="param_preprocessing__num__poly__degree",
    columns="param_model__alpha",
    values="CV_MAE"
)

plt.figure(figsize=(10, 5))

sns.heatmap(
    heatmap_data,
    annot=True,
    fmt=".3f",
    cmap="RdYlGn_r"
)

plt.title("Hyperparameter Tuning - CV MAE")

plt.xlabel("Ridge Alpha")
plt.ylabel("Polynomial Degree")

plt.tight_layout()
plt.show()


# %% 30. Tuned Models Comparison

tuned_results = []

searches = {
    "Polynomial Ridge Tuned": poly_search,
    "Ridge Tuned": ridge_search
}

for name, search in searches.items():

    estimator = search.best_estimator_

    y_pred = estimator.predict(X_val)

    tuned_results.append({
        "Model": name,
        "CV_MAE": -search.best_score_,
        "MAE": mean_absolute_error(y_val, y_pred),
        "RMSE": np.sqrt(
            mean_squared_error(y_val, y_pred)
        ),
        "R2": r2_score(y_val, y_pred)
    })

tuned_df = pd.DataFrame(tuned_results)

print(tuned_df.round(4).to_string(index=False))


# %% 31. Final Model Selection

candidate_models = {
    "Polynomial Regression": polynomial_model,

    "Polynomial Ridge Tuned":
        poly_search.best_estimator_,

    "Ridge Tuned":
        ridge_search.best_estimator_
}

candidate_results = []

for name, model in candidate_models.items():

    predictions = model.predict(X_val)

    candidate_results.append({
        "Model": name,

        "MAE": mean_absolute_error(
            y_val, predictions
        ),

        "RMSE": np.sqrt(
            mean_squared_error(y_val, predictions)
        ),

        "R2": r2_score(y_val, predictions)
    })

final_comparison = pd.DataFrame(
    candidate_results
).sort_values("MAE")

best_model_name = final_comparison.iloc[0]["Model"]

final_model = candidate_models[best_model_name]

print(final_comparison.round(4))

print("\nSelected Model:", best_model_name)


# %% 32. Calculate Residuals

y_pred_val = final_model.predict(X_val)

residuals = y_val - y_pred_val

print(residuals.describe())

print("Mean Residual:", residuals.mean())

print("Residual Std:", residuals.std())


# %% 33. Actual vs Predicted

plt.figure(figsize=(8, 6))

sns.scatterplot(
    x=y_val,
    y=y_pred_val,
    alpha=0.3
)

min_value = min(
    y_val.min(),
    y_pred_val.min()
)

max_value = max(
    y_val.max(),
    y_pred_val.max()
)

plt.plot(
    [min_value, max_value],
    [min_value, max_value],
    color="red",
    linestyle="--",
    label="Perfect Prediction"
)

plt.xlabel("Actual Duration (minutes)")
plt.ylabel("Predicted Duration (minutes)")
plt.title("Actual vs Predicted Duration")
plt.legend()
plt.tight_layout()
plt.show()


# %% 35. Residual Plot

plt.figure(figsize=(10, 5))

sns.scatterplot(
    x=y_pred_val,
    y=residuals,
    alpha=0.3
)

plt.axhline(
    0,
    color="red",
    linestyle="--"
)

plt.xlabel("Predicted Duration")
plt.ylabel("Residuals")
plt.title("Residuals vs Predicted Values")
plt.tight_layout()
plt.show()


# %% 36. QQ Plot

from scipy import stats

plt.figure(figsize=(7, 6))

stats.probplot(
    residuals,
    dist="norm",
    plot=plt
)

plt.title("Q-Q Plot of Residuals")
plt.tight_layout()
plt.show()


# %% 37. Temporal Residual Analysis

residual_report = pd.DataFrame({
    "Pickup": pd.to_datetime(
        val["tpep_pickup_datetime"]
    ),

    "Actual": y_val,

    "Predicted": y_pred_val,

    "Residual": residuals,

    "Absolute_Error": np.abs(residuals)
})

residual_report["Date"] = (
    residual_report["Pickup"].dt.date
)

daily_mae = (
    residual_report.groupby("Date")
    ["Absolute_Error"].mean()
)

plt.figure(figsize=(10, 5))

daily_mae.plot(
    marker="o",
    color="steelblue"
)

plt.title("Daily Validation MAE")
plt.ylabel("MAE (minutes)")
plt.xlabel("Date")
plt.tight_layout()
plt.show()


# %% 38. Load Final Test Dataset

test = pd.read_csv(
    DATA_DIR / "test.csv"
)

assert test[target].between(1, 180).all()

X_test = test.drop(columns=metadata)

y_test = test[target]

print("Test Shape:", X_test.shape)

print("Selected Model:", best_model_name)



# %% 39. Final Test Evaluation

y_pred_test = final_model.predict(X_test)

test_mse = mean_squared_error(
    y_test,
    y_pred_test
)

test_metrics = {
    "Model": best_model_name,

    "Test_MAE": mean_absolute_error(
        y_test, y_pred_test
    ),

    "Test_MSE": test_mse,

    "Test_RMSE": np.sqrt(test_mse),

    "Test_R2": r2_score(
        y_test, y_pred_test
    )
}

print("\n===== FINAL TEST RESULTS =====")

print(pd.Series(test_metrics))

negative_predictions = (
    y_pred_test < 0
).sum()

print("Negative predictions:",
      negative_predictions)



# %% 40. Business Success Criteria

business_report = pd.DataFrame({
    "Metric": ["MAE", "RMSE", "R2"],

    "Objective": [
        "< 5 minutes",
        "< 8 minutes",
        "> 0.70"
    ],

    "Actual": [
        test_metrics["Test_MAE"],
        test_metrics["Test_RMSE"],
        test_metrics["Test_R2"]
    ],

    "Passed": [
        test_metrics["Test_MAE"] < 5,
        test_metrics["Test_RMSE"] < 8,
        test_metrics["Test_R2"] > 0.70
    ]
})

print(business_report)


# %% 41. Save Evaluation Reports

final_comparison.to_csv(
    REPORTS_DIR / "final_model_comparison.csv",
    index=False
)

residual_report.to_csv(
    REPORTS_DIR / "validation_residuals.csv",
    index=False
)

pd.DataFrame([test_metrics]).to_csv(
    REPORTS_DIR / "final_test_metrics.csv",
    index=False
)

business_report.to_csv(
    REPORTS_DIR / "business_success_criteria.csv",
    index=False
)

print("Evaluation reports saved.")


# %% 42. Save Final Model

import joblib

MODELS_DIR = BASE_DIR / "models"

MODELS_DIR.mkdir(exist_ok=True)

joblib.dump(
    final_model,
    MODELS_DIR / "taxi_duration_model.joblib"
)

print("Model saved successfully.")


# %% 43. Verify Saved Model

loaded_model = joblib.load(
    MODELS_DIR / "taxi_duration_model.joblib"
)

loaded_predictions = loaded_model.predict(
    X_val.head(5)
)

original_predictions = final_model.predict(
    X_val.head(5)
)

assert np.allclose(
    loaded_predictions,
    original_predictions
)

print("Model Serialization: PASSED")

print(loaded_predictions)

# %% 44. Prediction Validity

negative_count = (y_pred_test < 0).sum()

negative_percentage = (
    negative_count / len(y_pred_test)
) * 100

print("Negative Predictions:", negative_count)

print(
    "Negative Prediction Rate:",
    round(negative_percentage, 4),
    "%"
)

def predict_duration(model, X):

    raw_predictions = model.predict(X)

    predictions = np.maximum(
        raw_predictions,
        1.0
    )

    return predictions