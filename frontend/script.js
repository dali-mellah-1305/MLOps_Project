"use strict";

/* =========================================
   1. API CONFIGURATION
========================================= */

const API_BASE_URL =
    "https://nyc-taxi-api-g8rg.onrender.com";

const PREDICT_URL = `${API_BASE_URL}/predict`;

const REQUEST_TIMEOUT = 120000;


/* =========================================
   2. HTML ELEMENTS
========================================= */

const form = document.getElementById("prediction-form");

const pickupSelect =
    document.getElementById("pickup-location");

const dropoffSelect =
    document.getElementById("dropoff-location");

const pickupDatetime =
    document.getElementById("pickup-datetime");

const predictButton =
    document.getElementById("predict-button");

const predictionValue =
    document.getElementById("prediction-value");

const modelVersion =
    document.getElementById("model-version");

const predictionCorrected =
    document.getElementById("prediction-corrected");

const resultMessage =
    document.getElementById("result-message");

const errorMessage =
    document.getElementById("error-message");


/* =========================================
   3. ERROR MANAGEMENT
========================================= */

function showError(message) {

    errorMessage.textContent = message;
    errorMessage.hidden = false;

}

function clearError() {

    errorMessage.textContent = "";
    errorMessage.hidden = true;

}


/* =========================================
   4. HTTP REQUEST MANAGEMENT
========================================= */

async function fetchWithTimeout(url, options = {}) {

    const controller = new AbortController();

    const timeout = setTimeout(
        () => controller.abort(),
        REQUEST_TIMEOUT
    );

    try {

        const response = await fetch(url, {
            ...options,
            signal: controller.signal
        });

        const data = await response.json()
            .catch(() => null);

        if (!response.ok) {

            let message = `HTTP Error ${response.status}`;

            if (typeof data?.detail === "string") {

                message = data.detail;

            } else if (Array.isArray(data?.detail)) {

                message = data.detail
                    .map(error => error.msg)
                    .join(" | ");

            }

            throw new Error(message);

        }

        if (data === null) {
            throw new Error("Invalid API response.");
        }

        return data;

    } catch (error) {

        if (error.name === "AbortError") {

            throw new Error(
                "Request timed out. The server may be waking up."
            );

        }

        throw error;

    } finally {

        clearTimeout(timeout);

    }

}


/* =========================================
   5. LOAD TAXI ZONES
========================================= */

async function loadZones() {

    try {

        const response = await fetch("zones.json");

        if (!response.ok) {

            throw new Error("Unable to load taxi zones.");

        }

        const zones = await response.json();

        if (!Array.isArray(zones) || zones.length === 0) {

            throw new Error("Invalid taxi zone dataset.");

        }

        const validZones = zones
            .filter(zone =>
                Number.isInteger(Number(zone.id)) &&
                Number(zone.id) > 0 &&
                typeof zone.zone === "string" &&
                zone.zone.trim() !== ""
            )
            .sort((a, b) => {

                const boroughComparison =
                    String(a.borough).localeCompare(
                        String(b.borough)
                    );

                if (boroughComparison !== 0) {
                    return boroughComparison;
                }

                return a.zone.localeCompare(b.zone);

            });

        if (validZones.length === 0) {

            throw new Error("No valid taxi zones found.");

        }

        validZones.forEach(zone => {

            const label =
                `${zone.zone} — ${zone.borough}`;

            const pickupOption =
                document.createElement("option");

            pickupOption.value = zone.id;
            pickupOption.textContent = label;

            pickupSelect.appendChild(pickupOption);

            const dropoffOption =
                document.createElement("option");

            dropoffOption.value = zone.id;
            dropoffOption.textContent = label;

            dropoffSelect.appendChild(dropoffOption);

        });

        predictButton.disabled = false;

        console.log(
            `${validZones.length} taxi zones loaded successfully.`
        );

    } catch (error) {

        predictButton.disabled = true;

        showError(error.message);

        console.error("Zone loading error:", error);

    }

}


/* =========================================
   6. PREDICTION REQUEST
========================================= */

async function predictDuration(event) {

    event.preventDefault();

    clearError();

    if (!form.reportValidity()) {
        return;
    }

    // Reset the previous prediction

    predictionValue.textContent = "--";
    modelVersion.textContent = "--";
    predictionCorrected.textContent = "--";

    // Prepare request body

    const requestData = {

        pickup_location_id:
            Number(pickupSelect.value),

        dropoff_location_id:
            Number(dropoffSelect.value),

        pickup_datetime:
            pickupDatetime.value.length === 16
                ? `${pickupDatetime.value}:00`
                : pickupDatetime.value

    };

    // Loading state

    predictButton.disabled = true;

    predictButton.textContent = "Predicting...";

    form.setAttribute("aria-busy", "true");

    resultMessage.textContent =
        "Calculating your trip duration. " +
        "The first request may take up to two minutes.";

    try {

        const data = await fetchWithTimeout(
            PREDICT_URL,
            {
                method: "POST",

                headers: {
                    "Content-Type": "application/json"
                },

                body: JSON.stringify(requestData)
            }
        );

        // Validate prediction response

        const duration =
            data.predicted_duration_minutes;

        if (
            typeof duration !== "number" ||
            !Number.isFinite(duration) ||
            duration < 0
        ) {

            throw new Error("Invalid prediction received.");

        }

        // Display results

        predictionValue.textContent =
            duration.toFixed(2);

        modelVersion.textContent =
            data.model_version ?? "Unknown";

        predictionCorrected.textContent =
            data.prediction_corrected === true
                ? "Yes"
                : data.prediction_corrected === false
                    ? "No"
                    : "Unknown";

        resultMessage.textContent =
            "Prediction completed successfully.";

        console.log("Prediction response:", data);

    } catch (error) {

        showError(
            "Prediction failed: " + error.message
        );

        resultMessage.textContent =
            "Unable to calculate trip duration.";

        console.error("Prediction error:", error);

    } finally {

        predictButton.disabled = false;

        predictButton.textContent = "Predict Duration";

        form.removeAttribute("aria-busy");

    }

}


/* =========================================
   7. EVENT LISTENERS
========================================= */

form.addEventListener("submit", predictDuration);


/* =========================================
   8. APPLICATION INITIALIZATION
========================================= */

loadZones();