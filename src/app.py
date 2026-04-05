
""" 
app.py
------

Purpose
-------
Serve promoted dealer-specific clustering models through a Flask API.


What this module does
---------------------
This module is the deployment and serving layer for the project.
It loads promoted model versions from the `models/` directory and exposes
HTTP endpoints so a user, teammate, or external system can send feature data
and receive a cluster prediction in return.

The API supports:
- a health check endpoint
- an information endpoint
- versioned prediction endpoints
- single-record prediction
- batch prediction
- Swagger documentation through Flasgger

Why this module exists
----------------------
Training a model is only one part of a machine learning workflow.
To make the project usable in practice, the trained models must be wrapped
inside a stable interface that:
- accepts structured input
- validates that input
- selects the correct deployed model
- returns a predictable JSON response

This module provides that interface.

How this module fits into the pipeline
--------------------------------------
The project workflow is organized into stages:

1. preprocess.py
   Clean raw source data

2. feature_engineering.py
   Build clustering features from cleaned records

3. train.py
   Train dealer-specific clustering pipelines

4. tune.py
   Compare candidate values of k

5. promote_models.py
   Package selected dealer models into deployment versions such as v1 and v2

6. app.py
   Load those promoted versions and serve predictions through a REST API

Design choices
--------------
This API is intentionally version-aware.

That means:
- `/v1/predict` uses models stored in `models/v1/`
- `/v2/predict` uses models stored in `models/v2/`

Within each version, the API also selects the correct dealer-specific model.
This matches the project architecture, where one deployment version contains
multiple dealer models rather than one global clustering model.

Important input contract
------------------------
This API expects:
1. `dealer_name`
2. the engineered clustering features defined in `config/default.yaml`

In other words, this API currently serves the clustering model using the
engineered feature schema, not the original raw service-event schema.
That keeps the serving layer aligned with the current training workflow.
"""

from __future__ import annotations

import os
import pickle
import re
from pathlib import Path
import logging

import pandas as pd
from flasgger import Swagger
from flask import Flask, jsonify, request
from prometheus_client import Counter, Histogram, generate_latest, CONTENT_TYPE_LATEST,Gauge
import time
from prometheus_flask_exporter import PrometheusMetrics


from src.utils.config import load_config #removed try/except to stardardize imports for Docker.
     
# ---- Logging configuration ----

log_dir = os.environ.get("LOG_DIR", "logs")
os.makedirs(log_dir, exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler(os.path.join(log_dir, "api.log")),
    ],
)

logger = logging.getLogger("goauto_api")
# -------------------------------------------------------------------
# Flask application setup
# -------------------------------------------------------------------
# This creates the Flask web application object that will expose our API.
app = Flask(__name__)

# Flasgger adds Swagger-based API docs, typically visible at /apidocs/
swagger = Swagger(app)

# -------------------------------------------------------------------
# Prometheus auto-instrumentation
# -------------------------------------------------------------------
# Auto-collect generic Flask HTTP metrics for all routes.
# path=None means we will register /metrics manually ourselves.
metrics = PrometheusMetrics(app, path=None)



# -------------------------------------------------------------------
# Prometheus custom application metrics
# -------------------------------------------------------------------
# These are domain-specific metrics for our prediction API.
# PrometheusMetrics(app, path=None) already gives us generic Flask HTTP metrics.
# The metrics below focus on model/prediction behavior.

PREDICTION_REQUESTS = Counter(
    "prediction_requests_total",
    "Total prediction requests by model version and outcome",
    ["model_version", "status"],
)

PREDICTION_LATENCY = Histogram(
    "prediction_duration_seconds",
    "Time spent processing a prediction request",
    ["model_version"],
    buckets=[0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5],
)

ACTIVE_MODELS = Gauge(
    "active_models_loaded",
    "Number of models currently loaded in memory",
)

# -------------------------------------------------------------------
# Project configuration and paths
# -------------------------------------------------------------------
# Resolve the project root so file loading works consistently whether
# the app is run locally, from Codespaces, or from the repo root.
PROJECT_ROOT = Path(__file__).resolve().parents[1]

# Load the main project configuration file.
CONFIG_PATH = PROJECT_ROOT / "config" / "default.yaml"
cfg = load_config(str(CONFIG_PATH))

# These are the exact model input features expected by the clustering pipelines.
REQUIRED_FEATURES = cfg["features"]["clustering"]

# Boolean-like fields are handled specially because they may arrive as:
# 1/0, True/False, "Yes"/"No", etc.
BOOLEAN_LIKE_COLUMNS = {
    "make_match",
    "anytime_loyal",
}

# Deployment version folders created by promote_models.py
VERSION_MODEL_DIRS = {
    "v1": PROJECT_ROOT / "models" / "v1",
    "v2": PROJECT_ROOT / "models" / "v2",
}


class ValidationError(Exception):
    """
    Custom exception used for request validation errors.

    Why this exists
    ---------------
    Using a dedicated validation exception makes it easier to separate:
    - bad client input (400-level problems)
    from
    - application/runtime failures (500-level problems)
    """
    pass


def safe_name(text: str) -> str:
    """
    Convert a dealer name into the same file-safe format used elsewhere in the project.

    Why this matters
    ----------------
    Dealer names in request payloads are written in human-readable form, but
    model files are stored using a normalized naming convention.

    Example
    -------
    "Toyota on the Trail" -> "toyota_on_the_trail"

    Parameters
    ----------
    text : str
        Raw dealer name.

    Returns
    -------
    str
        Lowercase underscore-separated dealer key.
    """
    return str(text).strip().replace(" ", "_").lower()


def parse_model_filename(file_name: str) -> tuple[str, int] | None:
    """
    Parse a saved model filename and extract dealer key plus cluster count.

    Expected pattern
    ----------------
    pipeline_<dealer_safe_name>_k<k>.pkl

    Example
    -------
    pipeline_toyota_on_the_trail_k4.pkl
        -> ("toyota_on_the_trail", 4)

    Why this helper exists
    ----------------------
    The app needs to understand:
    - which dealer a model file belongs to
    - which k value was used to train it

    Instead of hard-coding that information separately, this function reads it
    directly from the filename convention used by the project.

    Parameters
    ----------
    file_name : str
        Name of the pickle file.

    Returns
    -------
    tuple[str, int] | None
        Dealer-safe key and k value if the filename matches the expected pattern.
        Otherwise returns None.
    """
    match = re.match(r"^pipeline_(.+)_k(\d+)\.pkl$", file_name)
    if not match:
        return None

    dealer_safe = match.group(1)
    k_value = int(match.group(2))
    return dealer_safe, k_value


def load_models_for_version(model_dir: Path) -> dict:
    """
    Load all dealer-specific models for one deployment version.

    What this function does
    -----------------------
    This function scans a version folder such as `models/v1/`,
    loads each valid pickle file, and returns a dictionary keyed by dealer.

    It also tries to read `deployment_summary.csv` so the API can preserve
    human-readable dealer names when available.

    Why this matters
    ----------------
    The app should load models once at startup rather than reloading them
    on every request. That makes serving faster and keeps the app logic simpler.

    Parameters
    ----------
    model_dir : pathlib.Path
        Path to one deployment version directory.

    Returns
    -------
    dict
        Dictionary of loaded dealer-specific models and metadata.
    """
    loaded_models = {}

    # If the deployment summary exists, use it to map file-safe dealer keys
    # back to the original human-readable dealer names.
    summary_map = {}
    summary_path = model_dir / "deployment_summary.csv"
    if summary_path.exists():
        try:
            summary_df = pd.read_csv(summary_path)
            if {"dealer_safe", "dealer_name"}.issubset(summary_df.columns):
                summary_map = dict(zip(summary_df["dealer_safe"], summary_df["dealer_name"]))
        except Exception:
            # If the summary cannot be read, continue without it.
            summary_map = {}

    if not model_dir.exists():
      logger.warning("Model directory not found: %s", model_dir)
      return loaded_models

    for file_name in os.listdir(model_dir):
        if not file_name.endswith(".pkl"):
            continue

        parsed = parse_model_filename(file_name)
        if parsed is None:
          logger.warning("Skipping unrecognized model filename: %s", file_name)
          continue

        dealer_safe, k_value = parsed
        model_path = model_dir / file_name

        with open(model_path, "rb") as f:
            loaded_models[dealer_safe] = {
                "model": pickle.load(f),
                "file_name": file_name,
                "k": k_value,
                "dealer_name": summary_map.get(dealer_safe, dealer_safe),
            }

    return loaded_models


def load_all_versioned_models() -> dict:
    """
    Load all promoted deployment versions configured for the API.

    What this function does
    -----------------------
    Iterates through the configured version directories, loads their model files,
    and stores them in a nested structure such as:

    {
        "v1": {dealer_key: {...}},
        "v2": {dealer_key: {...}}
    }

    Why this matters
    ----------------
    The prediction endpoints only need to select:
    1. the requested API version
    2. the requested dealer model

    once the entire model catalog has already been loaded into memory.

    Returns
    -------
    dict
        Nested dictionary of all versioned models.
    """
    all_models = {}
    for version, model_dir in VERSION_MODEL_DIRS.items():
        all_models[version] = load_models_for_version(model_dir)
    return all_models


def first_available_dealer_name() -> str:
    """
    Return one available dealer name for example payload generation.

    Why this exists
    ---------------
    The API documentation includes an example payload. Rather than hard-code
    a dealer that may not be present in the current deployment, this helper
    tries to reuse a dealer that is actually loaded.

    Returns
    -------
    str
        Dealer name suitable for API examples.
    """
    for version in ("v1", "v2"):
        version_models = models_by_version.get(version, {})
        for _, info in version_models.items():
            return str(info.get("dealer_name", "Toyota on the Trail"))
    return "Toyota on the Trail"


def build_example_payload() -> dict:
    """
    Build an example prediction payload for API documentation and tests.

    What this function does
    -----------------------
    Creates a minimal valid example containing:
    - one dealer name
    - all required engineered features

    Why this matters
    ----------------
    Example payloads help:
    - teammates understand the expected schema
    - Swagger docs remain useful
    - automated tests reuse one consistent valid input

    Returns
    -------
    dict
        Example JSON payload.
    """
    example = {"dealer_name": first_available_dealer_name()}

    for feature in REQUIRED_FEATURES:
        if feature in BOOLEAN_LIKE_COLUMNS:
            example[feature] = 1
        elif "freq" in feature or "mean" in feature or "median" in feature:
            example[feature] = 0.5
        elif "count" in feature:
            example[feature] = 3
        elif "age" in feature:
            example[feature] = 5
        elif "sum" in feature or "cost" in feature or "distance" in feature:
            example[feature] = 250.0
        else:
            example[feature] = 1.0

    return example


def coerce_binary_value(value, field_name: str) -> float:
    """
    Convert a binary-like input value into numeric 0/1.

    Supported input examples
    ------------------------
    - True / False
    - "true" / "false"
    - "Yes" / "No"
    - 1 / 0

    Why this matters
    ----------------
    Some API consumers may send boolean-style fields in human-readable form,
    but the model expects numeric inputs.

    Parameters
    ----------
    value : any
        Raw payload value.
    field_name : str
        Name of the field being validated.

    Returns
    -------
    float
        Numeric 0.0 or 1.0

    Raises
    ------
    ValidationError
        If the value cannot be interpreted as a valid binary input.
    """
    boolean_map = {
        True: 1,
        False: 0,
        "true": 1,
        "false": 0,
        "True": 1,
        "False": 0,
        "yes": 1,
        "no": 0,
        "Yes": 1,
        "No": 0,
        "Y": 1,
        "N": 0,
        "1": 1,
        "0": 0,
        1: 1,
        0: 0,
        1.0: 1,
        0.0: 0,
    }

    if value in boolean_map:
        return float(boolean_map[value])

    raise ValidationError(f"Invalid type for {field_name}")


def coerce_numeric_value(value, field_name: str) -> float:
    """
    Convert a payload value into a numeric float.

    Why this exists
    ---------------
    Most clustering features are numeric, and the model requires numeric input.
    This helper standardizes type conversion and error messaging.

    Parameters
    ----------
    value : any
        Raw payload value.
    field_name : str
        Feature name being validated.

    Returns
    -------
    float
        Numeric value as float.

    Raises
    ------
    ValidationError
        If the value cannot be converted to float.
    """
    if value is None:
        raise ValidationError(f"Invalid type for {field_name}")

    try:
        return float(value)
    except (TypeError, ValueError):
        raise ValidationError(f"Invalid type for {field_name}")


def validate_and_normalize_record(record: dict) -> dict:
    """
    Validate one incoming prediction record and normalize it into model-ready values.

    What this function checks
    -------------------------
    - payload item is a JSON object
    - dealer_name is present
    - all required features are present
    - binary-style fields are valid
    - numeric fields can be converted to float

    Why this matters
    ----------------
    Good validation protects the API from:
    - malformed requests
    - cryptic downstream errors
    - inconsistent feature types

    Parameters
    ----------
    record : dict
        One input record from the request body.

    Returns
    -------
    dict
        Clean normalized record ready for prediction.

    Raises
    ------
    ValidationError
        If required fields are missing or types are invalid.
    """
    if not isinstance(record, dict):
        raise ValidationError("Each payload item must be a JSON object")

    dealer_name = record.get("dealer_name")
    if not dealer_name:
        raise ValidationError("dealer_name is required")

    missing_features = [col for col in REQUIRED_FEATURES if col not in record]
    if missing_features:
        raise ValidationError(f"Missing required features: {missing_features}")

    normalized = {"dealer_name": str(dealer_name)}

    for feature in REQUIRED_FEATURES:
        value = record[feature]

        if feature in BOOLEAN_LIKE_COLUMNS:
            normalized[feature] = coerce_binary_value(value, feature)
        else:
            normalized[feature] = coerce_numeric_value(value, feature)

    return normalized


def predict_one_record(version: str, record: dict) -> dict:
    """
    Generate one prediction for one validated request record.

    What this function does
    -----------------------
    1. validates and normalizes the input record
    2. resolves the correct dealer-specific model for the requested version
    3. builds a one-row DataFrame with the expected feature schema
    4. runs the clustering model
    5. returns a structured JSON-ready response

    Why this helper exists
    ----------------------
    Keeping single-record prediction logic separate makes it easier to:
    - reuse for batch requests
    - test independently
    - keep the endpoint handlers small

    Parameters
    ----------
    version : str
        API version to use, such as "v1" or "v2".
    record : dict
        One incoming JSON record.

    Returns
    -------
    dict
        Prediction response payload.

    Raises
    ------
    ValidationError
        If the record is invalid.
    FileNotFoundError
        If the requested version or dealer model is unavailable.
    """
    normalized = validate_and_normalize_record(record)

    dealer_name = normalized["dealer_name"]
    dealer_safe = safe_name(dealer_name)

    if version not in models_by_version:
        raise FileNotFoundError(f"Unknown API version '{version}'")

    version_models = models_by_version[version]
    if dealer_safe not in version_models:
        raise FileNotFoundError(f"No model found for dealer '{dealer_name}' in {version}")

    model_info = version_models[dealer_safe]
    model = model_info["model"]

    # Build a one-row DataFrame in the exact feature order expected by training.
    X = pd.DataFrame([{feature: normalized[feature] for feature in REQUIRED_FEATURES}])

    yhat = model.predict(X)
    cluster = yhat[0].item() if hasattr(yhat[0], "item") else yhat[0]

    logger.info(
    "Prediction successful | version=%s dealer=%s cluster=%s model=%s",
    version,
    dealer_name,
    cluster,
    model_info["file_name"],
)

    return {
        "prediction": cluster,
        "probability": None,
        "model_version": version,
        "api_version": version,
        "dealer_name": dealer_name,
        "cluster": cluster,
        "model_file": model_info["file_name"],
        "k": model_info["k"],
    }


def predict_for_version(version: str):
    """
    Shared endpoint logic for versioned prediction routes.

    What this function supports
    ---------------------------
    - single-record JSON objects
    - batch prediction using a list of JSON objects

    Why this helper exists
    ----------------------
    Both `/v1/predict` and `/v2/predict` follow the same logic except for the
    deployment version they use. This helper avoids duplicated code and keeps
    behavior consistent across versions.

    Parameters
    ----------
    version : str
        Requested API version.

    Returns
    -------
    flask.Response
        JSON response with either prediction results or an error message.
    """
    start_time = time.time()
    json_data = request.get_json(silent=True)

    if json_data is None or json_data == "":
        logger.warning("No input data provided")
        PREDICTION_REQUESTS.labels(model_version=version, status="validation_error").inc()
        return jsonify({"error": "No input data provided"}), 400

    is_batch = isinstance(json_data, list)
    records = json_data if is_batch else [json_data]

    if not records:
        logger.warning("No input data provided")
        PREDICTION_REQUESTS.labels(model_version=version, status="validation_error").inc()
        return jsonify({"error": "No input data provided"}), 400

    try:
        responses = [predict_one_record(version, record) for record in records]

        duration = time.time() - start_time
        PREDICTION_REQUESTS.labels(model_version=version, status="success").inc()
        PREDICTION_LATENCY.labels(model_version=version).observe(duration)

        return jsonify(responses if is_batch else responses[0]), 200

    except ValidationError as e:
        logger.warning("Validation failed: %s", str(e))
        PREDICTION_REQUESTS.labels(model_version=version, status="validation_error").inc()
        return jsonify({"error": str(e)}), 400

    except FileNotFoundError as e:
        logger.warning("Model lookup failed: %s", str(e))
        PREDICTION_REQUESTS.labels(model_version=version, status="error").inc()
        return jsonify({"error": str(e)}), 404

    except Exception as e:
        logger.error("Prediction failed: %s", str(e))
        PREDICTION_REQUESTS.labels(model_version=version, status="error").inc()
        return jsonify({"error": str(e)}), 500
    



# -------------------------------------------------------------------
# Load models once at startup
# -------------------------------------------------------------------
# This is important because we do not want to re-open pickle files on every request.
models_by_version = load_all_versioned_models()
# Set the number of active models currently loaded in memory.
ACTIVE_MODELS.set(sum(len(version_models) for version_models in models_by_version.values()))



logger.info("Loaded versioned models:")
for version, version_models in models_by_version.items():
    logger.info("  %s: %d dealer models", version, len(version_models))
    
@app.route("/", methods=["GET"])
def home():
    """
    Simple homepage route for the API.

    Why this route is useful:
    - gives a friendly landing response
    - shows that the API is running
    - tells users where to go next
    """
    return jsonify({
        "message": "Dealer-Specific Customer Clustering API",
        "status": "running",
        "description": "This API serves versioned dealer-specific clustering predictions.",
        "available_endpoints": {
            "health": "/health",
            "info": "/info",
            "predict_v1": "/v1/predict",
            "predict_v2": "/v2/predict",
            "swagger_docs": "/apidocs/"
        },
        "versions_available": list(models_by_version.keys())
    }), 200

@app.route("/metrics", methods=["GET"])
def prometheus_metrics():
    """
    Expose Prometheus metrics in text format.
    This includes:
    - auto-generated Flask HTTP metrics
    - custom prediction metrics
    """
    return generate_latest(), 200, {"Content-Type": CONTENT_TYPE_LATEST}
    
@app.route("/health", methods=["GET"])
def health():
    """
    Health check endpoint.

    Returns a simple status response confirming that the API is running
    and indicating how many dealer models were loaded for each version.

    This endpoint is useful for:
    - verifying that the service started successfully
    - checking model availability
    - supporting automated monitoring or deployment checks

    ---
    tags:
      - System
    responses:
      200:
        description: Service health and loaded model counts
        schema:
          type: object
          properties:
            status:
              type: string
              example: ok
            versions_loaded:
              type: object
              example:
                v1: 7
                v2: 7

    """
    logger.info("Health endpoint called")
    version_counts = {
        version: len(version_models)
        for version, version_models in models_by_version.items()
    }

    return jsonify(
        {
            "status": "ok",
            "versions_loaded": version_counts,
        }
    )


@app.route("/info", methods=["GET"])
def info():
    """
    API information endpoint.

    Returns high-level metadata about the API, including available endpoints,
    available versions, the expected input schema, and an example payload.

    This endpoint acts as a self-documenting entry point for teammates,
    instructors, and testers who want to understand how to interact with the API.

    ---
    tags:
      - System
    responses:
      200:
        description: API description, endpoints, input format, and example payload
        schema:
          type: object
          properties:
            message:
              type: string
              example: Dealer-Specific Customer Clustering API
            endpoints:
              type: object
              example:
                health: GET /health
                info: GET /info
                predict_v1: POST /v1/predict
                predict_v2: POST /v2/predict
                swagger: GET /apidocs/
            versions_available:
              type: array
              items:
                type: string
              example:
                - v1
                - v2
            required_input_format:
              type: object
              properties:
                numerical_features:
                  type: array
                  items:
                    type: string
                categorical_features:
                  type: array
                  items:
                    type: string
                binary_features:
                  type: array
                  items:
                    type: string
                example:
                  type: object
        examples:
          application/json:
            message: Dealer-Specific Customer Clustering API
            endpoints:
              health: GET /health
              info: GET /info
              predict_v1: POST /v1/predict
              predict_v2: POST /v2/predict
              swagger: GET /apidocs/
            versions_available:
              - v1
              - v2
            required_input_format:
              numerical_features:
                - appointment_count
                - car_age
                - cust_pay_freq
                - warr_pay_freq
                - cust_pay_sum
                - warr_pay_sum
                - both_pay_sum
                - cost_sum
                - cust_pay_mean
                - warr_pay_mean
                - both_pay_mean
                - cost_mean
                - median_distance
                - mean_distance
                - app_freq
              categorical_features:
                - dealer_name
              binary_features:
                - anytime_loyal
                - make_match
              example:
                dealer_name: Go Honda
                appointment_count: 3
                car_age: 5
                cust_pay_freq: 2
                warr_pay_freq: 1
                make_match: 1
                cust_pay_sum: 500
                warr_pay_sum: 200
                both_pay_sum: 700
                cost_sum: 900
                cust_pay_mean: 250
                warr_pay_mean: 200
                both_pay_mean: 350
                cost_mean: 450
                median_distance: 10
                mean_distance: 12
                app_freq: 0.5
                anytime_loyal: 1
    """
    numerical_features = [f for f in REQUIRED_FEATURES if f not in BOOLEAN_LIKE_COLUMNS]
    categorical_features = ["dealer_name"]
    logger.info("Info endpoint called")
    return jsonify(
        {
            "message": "Dealer-Specific Customer Clustering API",
            "endpoints": {
                "health": "GET /health",
                "info": "GET /info",
                "predict_v1": "POST /v1/predict",
                "predict_v2": "POST /v2/predict",
                "swagger": "GET /apidocs/",
            },
            "versions_available": list(models_by_version.keys()),
            "required_input_format": {
                "numerical_features": numerical_features,
                "categorical_features": categorical_features,
                "binary_features": sorted(list(BOOLEAN_LIKE_COLUMNS)),
                "example": build_example_payload(),
            },
        }
    )


@app.route("/v1/predict", methods=["POST"])
def predict_v1():
    """
    Prediction endpoint for deployment version v1.

    Sends the incoming payload to the shared version-aware prediction logic,
    using the models stored under models/v1/.

    ---
    tags:
      - Predictions
    consumes:
      - application/json
    parameters:
      - in: body
        name: payload
        required: true
        description: Input features for a single dealer-specific customer prediction
        schema:
          type: object
          properties:
            dealer_name:
              type: string
              example: "Go Honda"
            appointment_count:
              type: integer
              example: 3
            car_age:
              type: integer
              example: 5
            cust_pay_freq:
              type: integer
              example: 2
            warr_pay_freq:
              type: integer
              example: 1
            make_match:
              type: integer
              example: 1
            cust_pay_sum:
              type: number
              example: 500
            warr_pay_sum:
              type: number
              example: 200
            both_pay_sum:
              type: number
              example: 700
            cost_sum:
              type: number
              example: 900
            cust_pay_mean:
              type: number
              example: 250
            warr_pay_mean:
              type: number
              example: 200
            both_pay_mean:
              type: number
              example: 350
            cost_mean:
              type: number
              example: 450
            median_distance:
              type: number
              example: 10
            mean_distance:
              type: number
              example: 12
            app_freq:
              type: number
              example: 0.5
            anytime_loyal:
              type: integer
              example: 1
          example:
            dealer_name: "Go Honda"
            appointment_count: 3
            car_age: 5
            cust_pay_freq: 2
            warr_pay_freq: 1
            make_match: 1
            cust_pay_sum: 500
            warr_pay_sum: 200
            both_pay_sum: 700
            cost_sum: 900
            cust_pay_mean: 250
            warr_pay_mean: 200
            both_pay_mean: 350
            cost_mean: 450
            median_distance: 10
            mean_distance: 12
            app_freq: 0.5
            anytime_loyal: 1
    responses:
      200:
        description: Cluster prediction for version v1
        examples:
          application/json:
            api_version: "v1"
            cluster: 3
            dealer_name: "Go Honda"
            k: 4
            model_file: "pipeline_go_honda_k4.pkl"
            model_version: "v1"
            prediction: 3
            probability: null
      400:
        description: Validation error
        examples:
          application/json:
            error: "Missing required features: anytime_loyal"
      404:
        description: Model not found for the given dealer/version
        examples:
          application/json:
            error: "No model found for dealer 'Go Honda' in v1"
    """
    return predict_for_version("v1")


@app.route("/v2/predict", methods=["POST"])
def predict_v2():
    """
    Prediction endpoint for deployment version v2.

    Sends the incoming payload to the shared version-aware prediction logic,
    using the models stored under models/v2/.

    ---
    tags:
      - Predictions
    consumes:
      - application/json
    parameters:
      - in: body
        name: payload
        required: true
        description: Input features for a single dealer-specific customer prediction
        schema:
          type: object
          properties:
            dealer_name:
              type: string
              example: "Go Honda"
            appointment_count:
              type: integer
              example: 3
            car_age:
              type: integer
              example: 5
            cust_pay_freq:
              type: integer
              example: 2
            warr_pay_freq:
              type: integer
              example: 1
            make_match:
              type: integer
              example: 1
            cust_pay_sum:
              type: number
              example: 500
            warr_pay_sum:
              type: number
              example: 200
            both_pay_sum:
              type: number
              example: 700
            cost_sum:
              type: number
              example: 900
            cust_pay_mean:
              type: number
              example: 250
            warr_pay_mean:
              type: number
              example: 200
            both_pay_mean:
              type: number
              example: 350
            cost_mean:
              type: number
              example: 450
            median_distance:
              type: number
              example: 10
            mean_distance:
              type: number
              example: 12
            app_freq:
              type: number
              example: 0.5
            anytime_loyal:
              type: integer
              example: 1
          example:
            dealer_name: "Go Honda"
            appointment_count: 3
            car_age: 5
            cust_pay_freq: 2
            warr_pay_freq: 1
            make_match: 1
            cust_pay_sum: 500
            warr_pay_sum: 200
            both_pay_sum: 700
            cost_sum: 900
            cust_pay_mean: 250
            warr_pay_mean: 200
            both_pay_mean: 350
            cost_mean: 450
            median_distance: 10
            mean_distance: 12
            app_freq: 0.5
            anytime_loyal: 1
    responses:
      200:
        description: Cluster prediction for version v2
        examples:
          application/json:
            api_version: "v2"
            cluster: 3
            dealer_name: "Go Honda"
            k: 4
            model_file: "pipeline_go_honda_k4.pkl"
            model_version: "v2"
            prediction: 3
            probability: null
      400:
        description: Validation error
        examples:
          application/json:
            error: "Missing required features: anytime_loyal"
      404:
        description: Model not found for the given dealer/version
        examples:
          application/json:
            error: "No model found for dealer 'Go Honda' in v2"
    """


    return predict_for_version("v2")


# -------------------------------------------------------------------
# Development server entry point
# -------------------------------------------------------------------
# This block only runs when the file is executed directly.
# It does not run when the app is imported by tests.

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    logger.info("Starting dealer-specific clustering API in development mode")
    app.run(debug=True, host="0.0.0.0", port=port)
