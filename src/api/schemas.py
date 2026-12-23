from datetime import datetime

from pydantic import (
    BaseModel,
    Field,
    ConfigDict
)


# ============================================================
# REQUEST SCHEMA
# ============================================================

class TripRequest(BaseModel):

    model_config = ConfigDict(extra="forbid")

    pickup_location_id: int = Field(
        gt=0,
        strict=True,
        description="Pickup taxi zone ID"
    )

    dropoff_location_id: int = Field(
        gt=0,
        strict=True,
        description="Dropoff taxi zone ID"
    )

    pickup_datetime: datetime


# ============================================================
# RESPONSE SCHEMA
# ============================================================

class PredictionResponse(BaseModel):

    predicted_duration_minutes: float = Field(
        ge=1.0
    )

    model_version: str

    prediction_corrected: bool


# ============================================================
# HEALTH CHECK SCHEMA
# ============================================================

class HealthResponse(BaseModel):

    status: str

    model_loaded: bool

    model_version: str