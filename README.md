# NYC Taxi Trip Duration Prediction — End-to-End ML & MLOps

Predict the duration of a New York City yellow taxi trip **before departure**, using the pickup zone, destination zone and pickup date/time. This project takes a regression model from exploratory data analysis to a reproducible ML pipeline, experiment tracking, model registration and a containerized inference API.

![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-Regression-F7931E?logo=scikitlearn&logoColor=white)
![DVC](https://img.shields.io/badge/DVC-Data%20%26%20Pipeline-945DD6?logo=dvc&logoColor=white)
![MLflow](https://img.shields.io/badge/MLflow-Tracking%20%26%20Registry-0194E2?logo=mlflow&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-Inference-009688?logo=fastapi&logoColor=white)
![Docker](https://img.shields.io/badge/Docker-Compose-2496ED?logo=docker&logoColor=white)

> **Project status:** local inference API and Docker Compose health check validated. GitHub Actions CI is configured; its first successful remote run, artifact publication, production deployment and live monitoring remain to be completed. The registered model is a **candidate**, not a production-approved model.

## Contents

- [Business objective](#business-objective)
- [Results](#results)
- [Architecture](#architecture)
- [Data and methodology](#data-and-methodology)
- [Project structure](#project-structure)
- [Getting started](#getting-started)
- [API reference](#api-reference)
- [Testing and CI](#testing-and-ci)
- [Limitations and roadmap](#limitations-and-roadmap)

## Business objective

An estimated travel time can help passengers plan a reservation and set realistic arrival expectations. The task is supervised regression: each historical trip has an observed duration, while the model predicts a continuous duration in minutes for a new request.

`trip_duration_minutes = (dropoff_datetime - pickup_datetime).total_seconds() / 60`

The real drop-off time, actual distance traveled, final fare and other post-trip observations are not supplied to the inference model. Historical route medians are fitted on a separate earlier period to avoid using outcomes from future trips.

## Results

### Final holdout evaluation — refactored Polynomial Ridge model

| Metric | Business target | Observed test result | Status |
|:--|--:|--:|:--:|
| MAE | < 5 min | **4.5544 min** | Pass |
| RMSE | < 8 min | **7.0096 min** | Pass |
| R² | > 0.70 | **0.6222** | Not met |

The average absolute error is approximately **4.55 minutes** on the recorded test split. The model meets two of the three defined business criteria. These are historical test results for the refactored, tuned model, not a claim that every future trip will be predicted within five minutes or that every registered candidate has identical metrics.

### Model selection

The following validation scores were recorded during the data science comparison after correcting duration outliers. Lower MAE is better.

| Model | Validation MAE (min) | Validation RMSE (min) | Validation R² |
|:--|--:|--:|--:|
| Polynomial Regression | 4.561 | 7.118 | 0.565 |
| Ridge Regression | 4.808 | 7.325 | 0.540 |
| Multiple Linear Regression | 4.815 | 7.361 | 0.535 |
| Lasso Regression | 4.865 | 7.396 | 0.531 |
| Elastic Net | 4.873 | 7.413 | 0.528 |
| Simple Linear Regression | 6.155 | 9.322 | 0.254 |
| Dummy Regressor | 7.239 | 11.283 | −0.092 |

Temporal cross-validation compared polynomial degrees `{1, 2, 3}` and Ridge regularization values `{0.1, 1, 10, 100}`. The selected configuration in the original tuning stage was degree **2**, alpha **10**, with a mean CV MAE of approximately **4.458 min**. The separate MLflow grid comparison records 12 validation-based runs and selects its candidate using the lowest validation MAE. The test split is not used to choose hyperparameters.

## Architecture

```mermaid
flowchart TD
    subgraph TRAIN[Training and evaluation]
        RAW[NYC TLC sample and zone lookup] --> CLEAN[Data cleaning]
        CLEAN --> FE[Temporal split and feature engineering]
        HISTORY[Earlier history partition] --> STATS[Route and global statistics]
        FE --> HISTORY
        STATS --> TRAINSET[Train and validation features]
        FE --> TRAINSET
        FE --> TEST[Holdout test features]
        TRAINSET --> MODEL[Scikit-learn Polynomial Ridge pipeline]
        MODEL --> EVAL[Test evaluation]
        TEST --> EVAL
    end
    DVC[DVC: data and pipeline versioning] -.-> TRAIN
    MODEL --> TRACK[MLflow Tracking: parameters, metrics, model and artifacts]
    STATS --> TRACK
    TRACK --> REG[Model Registry: candidate alias]
    subgraph SERVE[Inference service]
        USER[Pickup zone, dropoff zone, datetime] --> API[FastAPI /predict]
        API --> INF[Shared feature transformations]
        INF --> PIPE[Loaded preprocessing and Ridge model]
        PIPE --> GUARD[Minimum-duration rule]
        GUARD --> RESP[JSON prediction and model version]
    end
    REG --> PIPE
    TRACK --> INF
    COMPOSE[Docker Compose] -.-> SERVE
    CI[GitHub Actions: tests and image build] -.-> SERVE
```

**Design decisions:**

- CRISP-DM structures the data science work; MLOps extends it with reproducibility and operational practices.
- Git tracks source code and configuration. DVC tracks data and stage dependencies. MLflow tracks runs, logged models and registered versions.
- Training and serving share `transform_features()` rather than implementing different transformations.
- FastAPI loads the selected model and its linked feature artifacts once at startup, resolving the `candidate` alias to a concrete version.
- The Docker image contains serving code and dependencies, not the training data or model binaries. The current Compose service retrieves its model from MLflow running on the host.

## Data and methodology

### Dataset

Source: [NYC Taxi & Limousine Commission — Trip Record Data](https://www.nyc.gov/site/tlc/about/tlc-trip-record-data.page), January 2025 yellow taxi trip records and the taxi zone lookup. The project uses a prepared 100,000-row CSV sample, not the entire monthly dataset.

| Data preparation outcome | Rows |
|:--|--:|
| Original sample | 100,000 |
| Invalid trips removed | 48 |
| Duration outliers removed | 1,079 |
| Cleaned records | **98,873** |
| Training split | 45,995 |
| Validation split | 14,849 |
| Test split | 20,021 |

An earlier history partition supplies route statistics. It is not part of the reported training/validation/test counts. Trips crossing certain temporal boundaries are excluded to prevent unavailable information from entering earlier splits. The three modeling splits therefore do not sum to the full cleaned dataset. The feature engineering run produced 3,755 historical routes.

The cleaned target has a recorded mean of 14.66 minutes, median of 11.77 minutes and maximum of 163.03 minutes. Duration cleaning is applied consistently; evaluation describes the resulting cleaned population, not all extreme or erroneous raw trips.

### Feature engineering

The API receives three inputs and constructs 12 model features:

| Group | Features |
|:--|:--|
| Geographic | `PULocationID`, `DOLocationID`, `same_borough` |
| Cyclical time | `hour_sin`, `hour_cos`, `day_sin`, `day_cos` |
| Calendar | `is_weekend`, `is_rush_hour` |
| Historical route | `estimated_distance`, `historical_duration`, `route_count` |

The historical distance and duration are route medians, not real-time measurements. Unknown routes use the linked global medians and route count zero. The recorded fallback values were 1.75 miles and 11.7167 minutes; each model version uses its own saved statistics.

A `ColumnTransformer` and scikit-learn `Pipeline` combine imputation, numerical scaling, polynomial features, one-hot encoding of taxi zones and Ridge regression. Preprocessing is fitted only on the training portion. VIF and correlation analysis were used during exploratory feature assessment.

## Project structure

```text
MLOps_Project/
├── .github/workflows/ci.yml
├── .dvc/
├── Data/
│   ├── raw.dvc
│   ├── raw/                            # local, DVC-managed
│   └── processed/                      # pipeline outputs
├── notebooks/                          # exploratory Python scripts
├── reports/                            # generated quality/evaluation reports
├── models/                             # generated local artifacts
├── src/
│   ├── config.py
│   ├── data/
│   │   ├── load_data.py
│   │   └── data_cleaning.py
│   ├── features/
│   │   ├── feature_engineering.py
│   │   ├── preprocessing.py
│   │   └── inference_features.py
│   ├── models/
│   │   ├── model.py
│   │   ├── train_model.py
│   │   ├── evaluate_model.py
│   │   ├── track_experiment.py
│   │   ├── compare_experiments.py
│   │   ├── register_model.py
│   │   └── predict_model.py
│   └── api/
│       ├── schemas.py
│       └── main.py
├── tests/
├── dvc.yaml
├── dvc.lock
├── Dockerfile
├── .dockerignore
├── compose.yaml
├── requirements.txt
├── requirements-lock.txt
├── requirements-serving.txt
├── requirements-ci.txt
└── README.md
```

Generated data, reports and model files may not exist in a fresh checkout until their DVC artifacts are restored or the pipeline is run.

## Getting started

### Prerequisites

- Python 3.12 and Git
- Docker Desktop with Linux containers for the Compose path
- Access to the original prepared CSV sample and taxi zone lookup (or the corresponding DVC remote, if configured)
- PowerShell examples below assume Windows; adapt virtual environment activation to your shell as needed.

### 1. Clone and install

```powershell
git clone https://github.com/dali-mellah-1305/MLOps_Project.git
cd MLOps_Project
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements-lock.txt
python -m pip check
```

The development lock was generated on Windows. On another OS, resolve compatible development dependencies from `requirements.txt`; the Linux serving and CI configurations use separate dependency lists.

### 2. Restore data and reproduce the pipeline

The expected raw inputs are:

```text
Data/raw/nyc_yellow_taxi_2025_01_sample.csv
Data/raw/taxi_zone_lookup.csv
```

If a DVC remote containing the original data has been configured, run `dvc pull`. Otherwise, obtain the TLC records and prepare the required CSV sample and lookup manually. The exact original sampling procedure is not documented here; recreating a different sample will yield different metrics. `dvc pull` is not a substitute for configuring an accessible DVC remote.

```powershell
dvc repro
dvc dag
dvc status
```

The four stages are `data_cleaning`, `feature_engineering`, `train_model` and `evaluate_model`. DVC detects changed inputs, code and configuration through stage dependencies and the lockfile.

### 3. Start MLflow and register a candidate

Keep MLflow running in a separate PowerShell terminal, from the project root. The local development backend is SQLite.

```powershell
mlflow server --backend-store-uri sqlite:///mlflow.db --host 127.0.0.1 --port 5000 --allowed-hosts "localhost:*,127.0.0.1:*,host.docker.internal:5000"
```

Tracking UI: [http://127.0.0.1:5000](http://127.0.0.1:5000).

For a fresh tracking database, run the experiments and register the successfully completed winning run's logged model:

```powershell
python -m src.models.compare_experiments
python -m src.models.register_model --model-uri "models:/m-REPLACE_WITH_ACTUAL_MODEL_ID"
```

Replace the placeholder with the exact **Best Model URI** printed by `compare_experiments.py`. The registered model name is `NYC-Taxi-Duration-Model`, with alias `candidate`. The source run must also include `feature_artifacts/` with the zone lookup, route statistics CSV and global statistics JSON. If using an existing valid registry, registration is not required on every startup.

### 4. Run inference and the local API

```powershell
python -m src.models.predict_model
python -m src.features.inference_features
python -m uvicorn src.api.main:app --reload
```

The inference feature script checks the recalculated features against a reference validation observation. It requires the matching local validation data from the pipeline.

Open [Swagger UI](http://127.0.0.1:8000/docs). The app requires a reachable MLflow server and a valid `candidate` model with its associated artifacts during startup.

### 5. Run the API with Docker Compose

Keep the host MLflow server running using the allowed-host configuration above. Stop a manually named `nyc-taxi-api` Docker container first if it would conflict with Compose.

```powershell
docker compose up -d --build
docker compose ps
Invoke-RestMethod http://127.0.0.1:8001/health
```

Docker Swagger UI: [http://127.0.0.1:8001/docs](http://127.0.0.1:8001/docs).

The local Compose setup was verified with the API container reporting `healthy` and a health response of `model_loaded: true`, `model_version: "1"`. The model alias is resolved at application startup; restarting can pick up another candidate version.

```powershell
docker compose logs -f api
docker compose down
```

The Compose setup manages the API service; it does not start or migrate the host's MLflow database. MLflow's host allowlist and the loopback-only published API port are intentional local-development settings, not production authentication or TLS.

## API reference

| Method | Endpoint | Purpose |
|:--|:--|:--|
| GET | `/` | Project and service information |
| GET | `/health` | Model readiness and loaded version |
| POST | `/predict` | Predict duration in minutes |
| GET | `/docs` | Interactive OpenAPI documentation |

Example request to the containerized service:

```powershell
$body = @{
    pickup_location_id = 161
    dropoff_location_id = 236
    pickup_datetime = "2025-01-22T08:30:00"
} | ConvertTo-Json

Invoke-RestMethod -Method Post `
    -Uri http://127.0.0.1:8001/predict `
    -ContentType application/json `
    -Body $body
```

Illustrative response (not a measured prediction for this request):

```json
{
  "predicted_duration_minutes": 15.4,
  "model_version": "1",
  "prediction_corrected": false
}
```

Pydantic validates the request schema and the inference pipeline checks zone IDs. Invalid inputs receive HTTP 422; unexpected inference failures receive HTTP 500. Naive datetimes are interpreted as New York local time; timezone-aware datetimes are converted to New York time. The serving rule floors predicted durations at one minute and reports a correction flag. The raw model evaluation metrics above are not automatically improved by this rule.

## Testing and CI

```powershell
python -m pytest tests/ -v
```

The test suite covers configuration, data loading and cleaning, feature engineering, prediction safeguards, unknown routes, API validation, HTTP responses and the model-loading lifecycle. API tests use `TestClient`, synthetic fixtures and mocks, so they do not require the live local MLflow server.

The test suite had a confirmed checkpoint of 57 passing tests before inference feature and API tests were added. The designed final suite has 84 cases; run the full suite to verify the current count and status.

The GitHub workflow at `.github/workflows/ci.yml` is configured to run Python tests, then build the Docker image and perform an application-import smoke test. See [GitHub Actions](https://github.com/dali-mellah-1305/MLOps_Project/actions) for actual workflow results. A passing smoke test is not equivalent to a live end-to-end MLflow integration test.

## Limitations and roadmap

- **Business gate:** holdout R² is 0.6222, below the requested 0.70. The model remains a candidate. This gate must be addressed or explicitly revised before production promotion.
- **Data representativeness:** the model is based on a cleaned January sample; evaluate on additional months and operational conditions before claims of broad generalization.
- **Long trips:** the held-out error plots show that unusually long trips can be substantially underestimated. Outlier treatment changes the population to which metrics apply.
- **Non-physical outputs:** the initial modeling evaluation reported 19 negative predictions (0.0949%). The inference floor prevents outputs below one minute, but corrected predictions need an independent evaluation and monitoring.
- **No live traffic feed:** historical route medians do not capture real-time congestion, weather, incidents or street closures.
- **Operational readiness:** authentication, TLS, production infrastructure, artifact persistence and model promotion policy are not implemented. The host-based MLflow service and local Compose configuration are intended for development.

| Milestone | Status |
|:--|:--|
| Business understanding, EDA, data preparation, modeling and evaluation | Completed |
| Refactoring and unit/API test coverage | Implemented; full current suite to be verified |
| DVC data and pipeline tracking | Local pipeline validated |
| MLflow experiment tracking, candidate registry and artifact retrieval | Implemented locally |
| FastAPI model serving, Docker build and Compose | Local startup and health check validated |
| GitHub Actions continuous integration | Configured; remote result pending |
| Container registry / continuous delivery | Planned |
| Remote deployment and model promotion | Planned |
| Data drift, performance monitoring and retraining policy | Planned |

## References

- [NYC TLC Trip Record Data](https://www.nyc.gov/site/tlc/about/tlc-trip-record-data.page)
- [scikit-learn](https://scikit-learn.org/stable/)
- [DVC](https://dvc.org/doc)
- [MLflow](https://mlflow.org/docs/latest/)
- [FastAPI](https://fastapi.tiangolo.com/)
- [Docker Compose](https://docs.docker.com/compose/)
- [GitHub Actions](https://docs.github.com/en/actions)

---

Portfolio project demonstrating regression modeling, experiment tracking, data and pipeline versioning, testable inference engineering and containerized ML serving. The repository should keep credentials, local tracking databases, environment files, virtual environments and large model/data outputs out of Git. DVC-pointer and pipeline metadata are version-controlled; raw data and model artifacts are restored through their appropriate storage systems.


## Live Demo

- [Web Application](https://dali-mellah-1305.github.io/MLOps_Project/)
- [Backend API](https://nyc-taxi-api-g8rg.onrender.com/)
- [Swagger Documentation](https://nyc-taxi-api-g8rg.onrender.com/docs)
- [API Health Check](https://nyc-taxi-api-g8rg.onrender.com/health)
- [GitHub Actions](https://github.com/dali-mellah-1305/MLOps_Project/actions)

The application is deployed using GitHub Pages for the frontend
and Render for the containerized Machine Learning backend.


## Deployment Architecture

```mermaid
flowchart TD
    A[NYC Taxi Dataset] --> B[Data Cleaning]
    B --> C[Feature Engineering]
    C --> D[Model Training]
    D --> E[Model Evaluation]
    E --> F[MLflow Model Registry]
    F --> G[Deployment Bundle]
    G --> H[Docker Image]
    H --> I[GitHub Container Registry]
    I --> J[Render FastAPI Backend]

    K[GitHub Repository] --> L[GitHub Actions CI/CD]
    L --> M[Python Tests]
    M --> N[Publish Serving Image to GHCR]

    K --> O[Frontend Deployment Workflow]
    O --> P[GitHub Pages]
    P <-->|HTTPS / JSON| J
    Q[User] <--> P
```
## Deployment

### Backend

- Framework: FastAPI
- Containerization: Docker
- Registry: GitHub Container Registry (GHCR)
- Cloud platform: Render
- Docker image tag: `render-v2`
- Model version: `1`
- Model loading strategy: Deployment Bundle

The deployed backend loads the trained model and feature artifacts
directly from the Docker image, independently of the local MLflow server.

### Frontend

- HTML5
- CSS3
- Vanilla JavaScript
- GitHub Pages

The frontend communicates with the backend through HTTPS requests.
Cross-Origin Resource Sharing (CORS) is configured in FastAPI.

### CI/CD

| Workflow | Responsibility |
|---|---|
| `ci.yml` | Python tests and serving image publication |
| `pages.yml` | Automated frontend deployment |

The autonomous Render image is currently built and published
manually. Frontend deployment is automated through GitHub Actions.

## Limitations

- The model was trained on historical January 2025 taxi data.
- Real-time traffic information is not included.
- The R² business objective of 0.70 was not achieved.
- Render free instances may experience cold-start delays.
- Production monitoring and automated retraining are not implemented.
- This application is intended for educational and portfolio purposes.