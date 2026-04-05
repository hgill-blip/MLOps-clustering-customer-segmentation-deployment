"""
test_api.py
-----------

Purpose
-------
Verify that the Flask API behaves correctly for the most important serving
scenarios in the project.

What this module does
---------------------
This module contains automated tests for the REST API exposed by `app.py`.

The tests check that:
- the service starts and responds to `/health`
- the versioned prediction endpoints work
- both single and batch prediction requests are supported
- missing fields are rejected clearly
- wrong input types are rejected clearly
- empty request bodies return a 400 error
- the `/info` endpoint exposes the API contract

Important note
--------------
These tests expect deployment-ready models to already exist in:
- models/v1/
- models/v2/

That means the pipeline should be run before testing:
1. preprocess.py
2. feature_engineering.py
3. tune.py
4. promote_models.py


Valid Payload:
curl -X POST http://127.0.0.1:5000/v2/predict \
-H "Content-Type: application/json" \
-d '{
"dealer_name":"Go Honda",
"appointment_count":3,
"car_age":5,
"cust_pay_freq":2,
"warr_pay_freq":1,
"make_match":1,
"cust_pay_sum":500,
"warr_pay_sum":200,
"both_pay_sum":700,
"cost_sum":900,
"cust_pay_mean":250,
"warr_pay_mean":200,
"both_pay_mean":350,
"cost_mean":450,
"median_distance":10,
"mean_distance":12,
"app_freq":0.5,
"anytime_loyal":1
}'

"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

# -------------------------------------------------------------------
# Project import setup
# -------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.app import (  # noqa: E402
    REQUIRED_FEATURES,
    app as flask_app,
    build_example_payload,
    models_by_version,
)


@pytest.fixture
def client():
    """
    Create a Flask test client for API testing.
    """
    flask_app.config["TESTING"] = True
    with flask_app.test_client() as client:
        yield client


@pytest.fixture
def valid_payload():
    """
    Build a valid example payload using the app's current loaded models.
    """
    return build_example_payload()


def version_has_models(version: str) -> bool:
    """
    Check whether a given API version has at least one loaded dealer model.
    """
    return version in models_by_version and len(models_by_version[version]) > 0


def test_health(client):
    """
    Test that the health endpoint responds successfully.
    """
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json["status"] == "ok"
    assert "versions_loaded" in response.json


def test_info(client):
    """
    Test that the API information endpoint returns the expected contract details.
    """
    response = client.get("/info")

    assert response.status_code == 200
    assert "endpoints" in response.json
    assert "required_input_format" in response.json
    assert "numerical_features" in response.json["required_input_format"]
    assert "categorical_features" in response.json["required_input_format"]
    assert "example" in response.json["required_input_format"]


@pytest.mark.skipif(not version_has_models("v1"), reason="No promoted models loaded for v1")
def test_v1_single_prediction(client, valid_payload):
    """
    Test a valid single-record prediction request against version v1.
    """
    response = client.post("/v1/predict", json=valid_payload)

    assert response.status_code == 200
    assert "prediction" in response.json
    assert "probability" in response.json
    assert response.json["model_version"] == "v1"
    assert "dealer_name" in response.json
    assert "cluster" in response.json


@pytest.mark.skipif(not version_has_models("v1"), reason="No promoted models loaded for v1")
def test_v1_batch_prediction(client, valid_payload):
    """
    Test batch prediction behavior for version v1.
    """
    response = client.post("/v1/predict", json=[valid_payload, valid_payload])

    assert response.status_code == 200
    assert isinstance(response.json, list)
    assert len(response.json) == 2
    assert response.json[0]["model_version"] == "v1"


def test_v1_missing_features(client):
    """
    Test that missing required features produce a validation error.
    """
    example = build_example_payload()
    response = client.post(
        "/v1/predict",
        json={"dealer_name": example["dealer_name"]},
    )

    assert response.status_code == 400
    assert "Missing required features" in response.json["error"]


def test_v1_wrong_type(client, valid_payload):
    """
    Test that an invalid feature type is rejected cleanly.
    """
    bad = valid_payload.copy()
    bad_feature = REQUIRED_FEATURES[0]
    bad[bad_feature] = "not_a_number"

    response = client.post("/v1/predict", json=bad)

    assert response.status_code == 400
    assert f"Invalid type for {bad_feature}" in response.json["error"]


def test_v1_empty_body(client):
    """
    Test that an empty request body is rejected.
    """
    response = client.post(
        "/v1/predict",
        data="",
        content_type="application/json",
    )

    assert response.status_code == 400
    assert "error" in response.json


@pytest.mark.skipif(not version_has_models("v2"), reason="No promoted models loaded for v2")
def test_v2_single_prediction(client, valid_payload):
    """
    Test a valid single-record prediction request against version v2.
    """
    response = client.post("/v2/predict", json=valid_payload)

    assert response.status_code == 200
    assert response.json["model_version"] == "v2"


    assert "prediction" in response.json
    assert "dealer_name" in response.json
    assert "cluster" in response.json


# ---- Step 17: Prometheus metrics ----

def test_metrics(client):
    """
    Test that the /metrics endpoint returns Prometheus-format output.
    """
    response = client.get("/metrics")

    assert response.status_code == 200
    assert b"flask_http_request" in response.data


@pytest.mark.skipif(not version_has_models("v1"), reason="No promoted models loaded for v1")
def test_custom_prediction_counter(client, valid_payload):
    """
    Test that prediction-related Prometheus metrics are exposed after a request.
    """
    prediction_response = client.post("/v1/predict", json=valid_payload)
    assert prediction_response.status_code == 200

    metrics_response = client.get("/metrics")
    assert metrics_response.status_code == 200
    assert b"prediction_requests_total" in metrics_response.data