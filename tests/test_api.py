import pytest
import pandas as pd
import numpy as np

from unittest.mock import Mock

from fastapi.testclient import TestClient

import src.api.main as api_main


# ============================================================
# 1. VALID REQUEST FIXTURE
# ============================================================

@pytest.fixture
def valid_payload():

    return {
        "pickup_location_id": 101,
        "dropoff_location_id": 102,
        "pickup_datetime": "2025-01-22T08:30:00"
    }


# ============================================================
# 2. API CLIENT FIXTURE
# ============================================================

@pytest.fixture
def api_client(monkeypatch):

    # Mock ML model

    model = Mock()

    model.predict.return_value = np.array([
        15.4
    ])

    # Synthetic feature artifacts

    zones = pd.DataFrame({
        "LocationID": [101, 102, 103],
        "Borough": [
            "Manhattan",
            "Manhattan",
            "Queens"
        ]
    })

    route_stats = pd.DataFrame({
        "PULocationID": [101],
        "DOLocationID": [102],
        "estimated_distance": [3.5],
        "historical_duration": [18.0],
        "route_count": [20]
    })

    global_stats = {
        "estimated_distance": 1.75,
        "historical_duration": 11.72
    }

    # Mock MLflow model loading

    mock_load_model = Mock(
        return_value=(model, "1")
    )

    mock_load_artifacts = Mock(
        return_value=(
            zones,
            route_stats,
            global_stats
        )
    )

    monkeypatch.setattr(
        api_main,
        "load_model",
        mock_load_model
    )

    monkeypatch.setattr(
        api_main,
        "load_feature_artifacts",
        mock_load_artifacts
    )

    # Start application lifecycle

    with TestClient(api_main.app) as client:

        yield (
            client,
            model,
            mock_load_model,
            mock_load_artifacts
        )


# ============================================================
# 3. ROOT ENDPOINT
# ============================================================

def test_root_endpoint(api_client):

    client, _, _, _ = api_client

    response = client.get("/")

    assert response.status_code == 200

    assert response.json()["message"] == (
        "NYC Taxi Prediction API"
    )


# ============================================================
# 4. HEALTH ENDPOINT
# ============================================================

def test_health_endpoint(api_client):

    client, _, _, _ = api_client

    response = client.get("/health")

    assert response.status_code == 200

    data = response.json()

    assert data["status"] == "healthy"

    assert data["model_loaded"] is True

    assert data["model_version"] == "1"


# ============================================================
# 5. VALID PREDICTION
# ============================================================

def test_valid_prediction(
    api_client,
    valid_payload
):

    client, model, _, _ = api_client

    response = client.post(
        "/predict",
        json=valid_payload
    )

    assert response.status_code == 200

    data = response.json()

    assert data["predicted_duration_minutes"] == 15.4

    assert data["model_version"] == "1"

    assert data["prediction_corrected"] is False

    model.predict.assert_called_once()


# ============================================================
# 6. UNKNOWN ROUTE
# ============================================================

def test_unknown_route(
    api_client,
    valid_payload
):

    client, model, _, _ = api_client

    valid_payload["dropoff_location_id"] = 103

    response = client.post(
        "/predict",
        json=valid_payload
    )

    assert response.status_code == 200

    features = model.predict.call_args.args[0]

    assert features["route_count"].iloc[0] == 0

    assert features["estimated_distance"].iloc[0] == 1.75


# ============================================================
# 7. NEGATIVE PREDICTION
# ============================================================

def test_negative_prediction(
    api_client,
    valid_payload
):

    client, model, _, _ = api_client

    model.predict.return_value = np.array([
        -5.0
    ])

    response = client.post(
        "/predict",
        json=valid_payload
    )

    assert response.status_code == 200

    data = response.json()

    assert data["predicted_duration_minutes"] == 1.0

    assert data["prediction_corrected"] is True


# ============================================================
# 8. INVALID REQUEST DATA
# ============================================================

@pytest.mark.parametrize(
    "field, value",
    [
        ("pickup_location_id", -1),
        ("pickup_location_id", "101"),
        ("dropoff_location_id", 0),
        ("pickup_datetime", "invalid-date"),
        ("trip_distance", 10.0)
    ]
)
def test_invalid_payload(
    api_client,
    valid_payload,
    field,
    value
):

    client, model, _, _ = api_client

    valid_payload[field] = value

    response = client.post(
        "/predict",
        json=valid_payload
    )

    assert response.status_code == 422

    model.predict.assert_not_called()


# ============================================================
# 9. MISSING REQUIRED FIELD
# ============================================================

def test_missing_field(
    api_client,
    valid_payload
):

    client, model, _, _ = api_client

    del valid_payload["pickup_datetime"]

    response = client.post(
        "/predict",
        json=valid_payload
    )

    assert response.status_code == 422

    model.predict.assert_not_called()


# ============================================================
# 10. INVALID TAXI ZONES
# ============================================================

@pytest.mark.parametrize(
    "field",
    [
        "pickup_location_id",
        "dropoff_location_id"
    ]
)
def test_invalid_zone(
    api_client,
    valid_payload,
    field
):

    client, model, _, _ = api_client

    valid_payload[field] = 999

    response = client.post(
        "/predict",
        json=valid_payload
    )

    assert response.status_code == 422

    model.predict.assert_not_called()


# ============================================================
# 11. INTERNAL SERVER ERROR
# ============================================================

def test_prediction_error(
    api_client,
    valid_payload
):

    client, model, _, _ = api_client

    model.predict.side_effect = RuntimeError(
        "Simulated model failure"
    )

    response = client.post(
        "/predict",
        json=valid_payload
    )

    assert response.status_code == 500

    assert response.json()["detail"] == (
        "Internal prediction error"
    )


# ============================================================
# 12. MODEL LOADED ONLY ONCE
# ============================================================

def test_model_loaded_once(
    api_client,
    valid_payload
):

    (
        client,
        model,
        mock_load_model,
        mock_load_artifacts
    ) = api_client

    for _ in range(2):

        response = client.post(
            "/predict",
            json=valid_payload
        )

        assert response.status_code == 200

    mock_load_model.assert_called_once()

    mock_load_artifacts.assert_called_once_with("1")

    assert model.predict.call_count == 2