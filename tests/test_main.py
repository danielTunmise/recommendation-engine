import pytest
from fastapi.testclient import TestClient
from api.main import app
from src.config import load_config


@pytest.fixture
def client():
    """Create a test client for the FastAPI app"""
    config = load_config()
    return TestClient(app)


def test_app_creation():
    """Test that the FastAPI app is created successfully"""
    assert app is not None
    assert app.title == "Recommendation API"


def test_root_endpoint(client):
    """Test that the root endpoint serves the dashboard HTML"""
    response = client.get("/")
    assert response.status_code == 200
    assert "text/html" in response.headers["content-type"]
    assert "Recommendation Dashboard" in response.text


def test_trending_endpoint(client):
    """Test the trending recommendations endpoint"""
    response = client.get("/recommendations/trending?k=5&days=7")
    assert response.status_code == 200
    data = response.json()
    assert "items" in data
    assert "window_days" in data
    assert data["window_days"] == 7


def test_user_recommendations_endpoint(client):
    """Test the user recommendations endpoint"""
    response = client.get("/recommendations/1?k=5&model=hybrid")
    assert response.status_code == 200
    data = response.json()
    assert "user_id" in data
    assert "items" in data
    assert "model" in data
    assert data["user_id"] == 1
    assert data["model"] == "hybrid"


def test_similar_items_endpoint(client):
    """Test the similar items endpoint"""
    response = client.get("/recommendations/similar/123?k=5")
    assert response.status_code == 200
    data = response.json()
    assert "item_id" in data
    assert "items" in data
    assert data["item_id"] == 123


def test_evaluation_endpoint(client):
    """Test the evaluation results endpoint"""
    response = client.get("/evaluation")
    assert response.status_code == 200
    data = response.json()
    assert "results" in data


def test_interaction_endpoint(client):
    """Test the interaction recording endpoint"""
    response = client.post(
        "/interactions",
        json={
            "visitorid": 12345,
            "itemid": 67890,
            "event": "view"
        }
    )
    assert response.status_code == 200
    data = response.json()
    assert "event_id" in data
    assert data["visitorid"] == 12345
    assert data["itemid"] == 67890
    assert data["event"] == "view"


def test_admin_retrain_endpoint_unauthorized(client):
    """Test that admin retrain endpoint requires authentication"""
    response = client.post(
        "/admin/retrain",
        json={"admin_key": "invalid_key"}
    )
    assert response.status_code == 401


def test_static_files_endpoint(client):
    """Test that static files are served correctly"""
    response = client.get("/static/dashboard.css")
    assert response.status_code == 200
    assert "text/css" in response.headers["content-type"]


def test_dashboard_js_endpoint(client):
    """Test that dashboard.js is served correctly"""
    response = client.get("/static/dashboard.js")
    assert response.status_code == 200
    assert "application/javascript" in response.headers["content-type"]


def test_route_ordering(client):
    """Test that /recommendations/trending is declared before /recommendations/{user_id}"""
    # This test verifies that the route ordering is correct
    # by checking that both endpoints work independently
    response_trending = client.get("/recommendations/trending")
    response_user = client.get("/recommendations/1")
    
    assert response_trending.status_code == 200
    assert response_user.status_code == 200
