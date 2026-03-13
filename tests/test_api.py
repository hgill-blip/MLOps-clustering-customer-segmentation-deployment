"""
test_api.py
-----------

Automated tests for the Flask API.

Purpose
-------
These tests verify that the versioned customer clustering API behaves as expected.

What is being tested
--------------------
1. the health endpoint returns a successful response
2. `/v1/predict` returns a valid cluster prediction
3. `/v2/predict` returns a valid cluster prediction
4. invalid or incomplete payloads return appropriate errors

What changed from the earlier test version
------------------------------------------
Compared with the earlier API tests, this version now:

1. tests both `/v1/predict` and `/v2/predict`
2. checks for cluster-style responses instead of churn-style responses
3. expects version-aware fields such as:
   - `api_version`
   - `cluster`
   - `model_file`
   - `k`
4. includes `dealer_name` in the payload so the correct dealer-specific
   model can be selected
5. adds negative tests for missing dealer name, missing required features,
   and invalid dealer names
"""

import pytest
from src.app import app as flask_app


# -------------------------------------------------------------------
# Reusable test payload
# -------------------------------------------------------------------

VALID_PAYLOAD = {
    "dealer_name": "Toyota on the Trail",
    "appointment_count": 5,
    "car_age": 4,
    "cust_pay_freq": 0.6,
    "warr_pay_freq": 0.4,
    "make_match": True,
    "cust_pay_sum": 850.0,
    "warr_pay_sum": 300.0,
    "both_pay_sum": 150.0,
    "cost_sum": 1300.0,
    "cust_pay_mean": 170.0,
    "warr_pay_mean": 60.0,
    "both_pay_mean": 30.0,
    "cost_mean": 260.0,
    "median_distance": 12.5,
    "mean_distance": 14.2,
    "app_freq": 0.8,
    "anytime_loyal": True,
}


# -------------------------------------------------------------------
# Test client fixture
# -------------------------------------------------------------------

@pytest.fixture
def client():
    """
    Create a Flask test client.

    The test client lets us send requests to the Flask app
    without manually running the server in another terminal.
    """
    flask_app.config["TESTING"] = True

    with flask_app.test_client() as client:
        yield client


# -------------------------------------------------------------------
# Health endpoint tests
# -------------------------------------------------------------------

def test_health(client):
    """
    GET /health should return:

    - status code 200
    - status='ok'
    - counts of loaded versioned models
    """
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json["status"] == "ok"
    assert "versions_loaded" in response.json
    assert "v1" in response.json["versions_loaded"]
    assert "v2" in response.json["versions_loaded"]


# -------------------------------------------------------------------
# Prediction endpoint tests
# -------------------------------------------------------------------

def test_v1_single_prediction(client):
    """
    POST /v1/predict with a valid payload should return:

    - HTTP 200
    - api_version = v1
    - a cluster prediction
    - model metadata
    """
    response = client.post("/v1/predict", json=VALID_PAYLOAD)

    assert response.status_code == 200
    assert response.json["api_version"] == "v1"
    assert response.json["dealer_name"] == "Toyota on the Trail"
    assert "cluster" in response.json
    assert "model_file" in response.json
    assert "k" in response.json


def test_v2_single_prediction(client):
    """
    POST /v2/predict with a valid payload should return:

    - HTTP 200
    - api_version = v2
    - a cluster prediction
    - model metadata
    """
    response = client.post("/v2/predict", json=VALID_PAYLOAD)

    assert response.status_code == 200
    assert response.json["api_version"] == "v2"
    assert response.json["dealer_name"] == "Toyota on the Trail"
    assert "cluster" in response.json
    assert "model_file" in response.json
    assert "k" in response.json


# -------------------------------------------------------------------
# Error-handling tests
# -------------------------------------------------------------------

def test_v1_missing_payload(client):
    """
    POST /v1/predict with an empty payload should return HTTP 400.
    """
    response = client.post("/v1/predict", json={})

    assert response.status_code == 400
    assert "error" in response.json


def test_v1_missing_dealer_name(client):
    """
    dealer_name is required to select the correct dealer-specific model.
    Removing it should return HTTP 400.
    """
    invalid_payload = VALID_PAYLOAD.copy()
    invalid_payload.pop("dealer_name")

    response = client.post("/v1/predict", json=invalid_payload)

    assert response.status_code == 400
    assert "error" in response.json
    assert "dealer_name is required" in response.json["error"]


def test_v1_missing_required_feature(client):
    """
    If one required feature is missing, the API should return HTTP 400.
    """
    invalid_payload = VALID_PAYLOAD.copy()
    invalid_payload.pop("car_age")

    response = client.post("/v1/predict", json=invalid_payload)

    assert response.status_code == 400
    assert "error" in response.json
    assert "Missing required features" in response.json["error"]


def test_v1_invalid_dealer(client):
    """
    If the dealer name does not match a deployed model for v1,
    the API should return HTTP 404.
    """
    invalid_payload = VALID_PAYLOAD.copy()
    invalid_payload["dealer_name"] = "Fake Dealer"

    response = client.post("/v1/predict", json=invalid_payload)

    assert response.status_code == 404
    assert "error" in response.json


def test_v2_invalid_dealer(client):
    """
    If the dealer name does not match a deployed model for v2,
    the API should return HTTP 404.
    """
    invalid_payload = VALID_PAYLOAD.copy()
    invalid_payload["dealer_name"] = "Fake Dealer"

    response = client.post("/v2/predict", json=invalid_payload)

    assert response.status_code == 404
    assert "error" in response.json