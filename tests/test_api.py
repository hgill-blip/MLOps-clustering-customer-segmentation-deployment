""" 
test_api.py — Automated tests for the Flask API endpoints. 
""" 
import pytest 
from src.app import app as flask_app 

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