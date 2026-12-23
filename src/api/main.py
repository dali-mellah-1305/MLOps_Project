import logging

from contextlib import asynccontextmanager

from fastapi import (
    FastAPI,
    HTTPException,
    Request
)

from src.config import REGISTERED_MODEL_NAME

from src.api.schemas import (
    TripRequest,
    PredictionResponse,
    HealthResponse
)

from src.models.predict_model import (
    load_model,
    predict_duration
)

from src.features.inference_features import (
    load_feature_artifacts,
    validate_trip_input,
    build_inference_features
)


# ============================================================
# 1. LOGGING
# ============================================================

logger = logging.getLogger(__name__)


# ============================================================
# 2. APPLICATION LIFESPAN
# ============================================================

@asynccontextmanager
async def lifespan(app: FastAPI):

    logger.info("Starting NYC Taxi API")

    # Load model from MLflow Registry

    model, version = load_model()

    # Load feature engineering artifacts

    zones, route_stats, global_stats = (
        load_feature_artifacts(version)
    )

    # Store resources in application state

    app.state.model = model

    app.state.model_version = str(version)

    app.state.zones = zones

    app.state.route_stats = route_stats

    app.state.global_stats = global_stats

    logger.info("API resources loaded successfully")

    yield

    # Release resources on shutdown

    app.state.model = None

    app.state.zones = None

    app.state.route_stats = None

    app.state.global_stats = None

    logger.info("API stopped")


# ============================================================
# 3. CREATE FASTAPI APPLICATION
# ============================================================

app = FastAPI(
    title="NYC Taxi Trip Duration Prediction API",
    description="Machine Learning inference API",
    version="1.0.0",
    lifespan=lifespan
)


# ============================================================
# 4. ROOT ENDPOINT
# ============================================================

@app.get("/")
def root():

    return {
        "message": "NYC Taxi Prediction API",
        "model": REGISTERED_MODEL_NAME,
        "documentation": "/docs"
    }


# ============================================================
# 5. HEALTH CHECK
# ============================================================

@app.get(
    "/health",
    response_model=HealthResponse
)
def health(request: Request):

    return HealthResponse(
        status="healthy",
        model_loaded=request.app.state.model is not None,
        model_version=request.app.state.model_version
    )


# ============================================================
# 6. PREDICTION ENDPOINT
# ============================================================

@app.post(
    "/predict",
    response_model=PredictionResponse
)
def predict(
    trip: TripRequest,
    request: Request
):

    state = request.app.state

    # Validate raw trip

    try:

        timestamp = validate_trip_input(
            pickup_location_id=trip.pickup_location_id,
            dropoff_location_id=trip.dropoff_location_id,
            pickup_datetime=trip.pickup_datetime,
            zones=state.zones
        )

    except ValueError as error:

        raise HTTPException(
            status_code=422,
            detail=str(error)
        ) from error

    # Build features and predict

    try:

        features = build_inference_features(
            pickup_location_id=trip.pickup_location_id,
            dropoff_location_id=trip.dropoff_location_id,
            pickup_datetime=timestamp,
            zones=state.zones,
            route_stats=state.route_stats,
            global_stats=state.global_stats
        )

        results = predict_duration(
            state.model,
            features
        )

        prediction = results.iloc[0]

        return PredictionResponse(
            predicted_duration_minutes=round(
                float(
                    prediction[
                        "predicted_duration_minutes"
                    ]
                ),
                2
            ),
            model_version=state.model_version,
            prediction_corrected=bool(
                prediction["prediction_corrected"]
            )
        )

    except Exception as error:

        logger.exception("Prediction failed")

        raise HTTPException(
            status_code=500,
            detail="Internal prediction error"
        ) from error