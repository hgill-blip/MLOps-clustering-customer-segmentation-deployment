""" 
test_api.py — Automated tests for the Flask API endpoints. 
""" 
import pytest 
from src.app import app as flask_app 

# Valid payload based on the clustering features expected by the model

VALID_PAYLOAD = {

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
    "anytime_loyal": True
}

@pytest.fixture #creates a test client once and provides it to any test function that lists client as a parameter
def client(): 

    """Create a Flask test client.""" 

    flask_app.config["TESTING"] = True #propagate exceptions instead of returning generic 500 errors
    with flask_app.test_client() as client: 
        yield client 


def test_health(client): 

    """GET /health returns 200 with status ok.""" 

    response = client.get("/health") 
    assert response.status_code == 200 
    assert response.json["status"] == "ok"

#def test_predict_endpoint_not_available(client):

#    """POST /v1/predict returns 404 because the endpoint is not implemented yet."""

#    response = client.post("/v1/predict", json={})
#    assert response.status_code == 404