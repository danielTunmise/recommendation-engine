import pytest
from fastapi.testclient import TestClient
import os
import sys
import sqlite3
import tempfile
import shutil
from datetime import datetime

# Add src to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from api.main import app
from src.config import load_config


@pytest.fixture
def test_client():
    """Create a test client for the FastAPI app."""
    return TestClient(app)


@pytest.fixture
def temp_db():
    """Create a temporary database for testing."""
    db_fd, db_path = tempfile.mkstemp(suffix='.db')
    os.close(db_fd)
    yield db_path
    if os.path.exists(db_path):
        os.unlink(db_path)


class TestTrendingEndpoint:
    """Tests for GET /recommendations/trending endpoint."""
    
    def test_trending_default_params(self, test_client):
        """Test trending endpoint with default parameters."""
        response = test_client.get("/recommendations/trending")
        assert response.status_code == 200
        data = response.json()
        assert "items" in data
        assert "window_days" in data
        assert isinstance(data["items"], list)
        assert data["window_days"] == 7
    
    def test_trending_with_custom_k(self, test_client):
        """Test trending endpoint with custom k parameter."""
        response = test_client.get("/recommendations/trending?k=5")
        assert response.status_code == 200
        data = response.json()
        assert len(data["items"]) <= 5
    
    def test_trending_with_custom_days(self, test_client):
        """Test trending endpoint with custom days parameter."""
        response = test_client.get("/recommendations/trending?days=3")
        assert response.status_code == 200
        data = response.json()
        assert data["window_days"] == 3
    
    def test_trending_returns_item_scores(self, test_client):
        """Test that trending returns items with correct structure."""
        response = test_client.get("/recommendations/trending?k=3")
        assert response.status_code == 200
        data = response.json()
        if len(data["items"]) > 0:
            item = data["items"][0]
            assert "item_id" in item
            assert "score" in item
            assert isinstance(item["item_id"], int)
            assert isinstance(item["score"], float)


class TestUserRecommendationsEndpoint:
    """Tests for GET /recommendations/{user_id} endpoint."""
    
    def test_user_recommendations_default_params(self, test_client):
        """Test user recommendations with default parameters."""
        response = test_client.get("/recommendations/1")
        assert response.status_code == 200
        data = response.json()
        assert "user_id" in data
        assert "items" in data
        assert "model" in data
        assert data["user_id"] == 1
        assert data["model"] == "hybrid"
    
    def test_user_recommendations_with_custom_k(self, test_client):
        """Test user recommendations with custom k parameter."""
        response = test_client.get("/recommendations/1?k=5")
        assert response.status_code == 200
        data = response.json()
        assert len(data["items"]) <= 5
    
    def test_user_recommendations_with_custom_model(self, test_client):
        """Test user recommendations with custom model parameter."""
        response = test_client.get("/recommendations/1?model=popularity")
        assert response.status_code == 200
        data = response.json()
        assert data["model"] == "popularity"
    
    def test_user_recommendations_returns_item_scores(self, test_client):
        """Test that user recommendations return items with correct structure."""
        response = test_client.get("/recommendations/1?k=3")
        assert response.status_code == 200
        data = response.json()
        if len(data["items"]) > 0:
            item = data["items"][0]
            assert "item_id" in item
            assert "score" in item
            assert isinstance(item["item_id"], int)
            assert isinstance(item["score"], float)


class TestSimilarItemsEndpoint:
    """Tests for GET /recommendations/similar/{item_id} endpoint."""
    
    def test_similar_items_default_params(self, test_client):
        """Test similar items with default parameters."""
        response = test_client.get("/recommendations/similar/1")
        assert response.status_code == 200
        data = response.json()
        assert "item_id" in data
        assert "items" in data
        assert data["item_id"] == 1
    
    def test_similar_items_with_custom_k(self, test_client):
        """Test similar items with custom k parameter."""
        response = test_client.get("/recommendations/similar/1?k=5")
        assert response.status_code == 200
        data = response.json()
        assert len(data["items"]) <= 5
    
    def test_similar_items_returns_item_scores(self, test_client):
        """Test that similar items return items with correct structure."""
        response = test_client.get("/recommendations/similar/1?k=3")
        assert response.status_code == 200
        data = response.json()
        if len(data["items"]) > 0:
            item = data["items"][0]
            assert "item_id" in item
            assert "score" in item
            assert isinstance(item["item_id"], int)
            assert isinstance(item["score"], float)


class TestEvaluationEndpoint:
    """Tests for GET /evaluation endpoint."""
    
    def test_evaluation_returns_results(self, test_client):
        """Test that evaluation endpoint returns results."""
        response = test_client.get("/evaluation")
        assert response.status_code == 200
        data = response.json()
        assert "results" in data
        assert isinstance(data["results"], list)
    
    def test_evaluation_result_structure(self, test_client):
        """Test that evaluation results have correct structure."""
        response = test_client.get("/evaluation")
        assert response.status_code == 200
        data = response.json()
        if len(data["results"]) > 0:
            result = data["results"][0]
            assert "model" in result
            assert "metric" in result
            assert "k" in result
            assert "value" in result
            assert "split" in result


class TestInteractionsEndpoint:
    """Tests for POST /interactions endpoint."""
    
    def test_interactions_valid_view(self, test_client):
        """Test posting a valid view interaction."""
        payload = {
            "visitorid": 1,
            "itemid": 1,
            "event": "view",
            "timestamp_ms": int(datetime.now().timestamp() * 1000)
        }
        response = test_client.post("/interactions", json=payload)
        assert response.status_code == 200
        data = response.json()
        assert "visitorid" in data
        assert "itemid" in data
        assert "event" in data
        assert data["event"] == "view"
    
    def test_interactions_valid_addtocart(self, test_client):
        """Test posting a valid add-to-cart interaction."""
        payload = {
            "visitorid": 1,
            "itemid": 1,
            "event": "addtocart",
            "timestamp_ms": int(datetime.now().timestamp() * 1000)
        }
        response = test_client.post("/interactions", json=payload)
        assert response.status_code == 200
        data = response.json()
        assert data["event"] == "addtocart"
    
    def test_interactions_valid_transaction(self, test_client):
        """Test posting a valid transaction interaction."""
        payload = {
            "visitorid": 1,
            "itemid": 1,
            "event": "transaction",
            "timestamp_ms": int(datetime.now().timestamp() * 1000)
        }
        response = test_client.post("/interactions", json=payload)
        assert response.status_code == 200
        data = response.json()
        assert data["event"] == "transaction"
    
    def test_interactions_without_timestamp(self, test_client):
        """Test posting interaction without timestamp (should use current time)."""
        payload = {
            "visitorid": 1,
            "itemid": 1,
            "event": "view"
        }
        response = test_client.post("/interactions", json=payload)
        assert response.status_code == 200
    
    def test_interactions_invalid_event_type(self, test_client):
        """Test posting interaction with invalid event type."""
        payload = {
            "visitorid": 1,
            "itemid": 1,
            "event": "invalid_event",
            "timestamp_ms": int(datetime.now().timestamp() * 1000)
        }
        response = test_client.post("/interactions", json=payload)
        assert response.status_code == 422  # Validation error
    
    def test_interactions_missing_required_fields(self, test_client):
        """Test posting interaction with missing required fields."""
        payload = {
            "visitorid": 1
        }
        response = test_client.post("/interactions", json=payload)
        assert response.status_code == 422  # Validation error


class TestRetrainEndpoint:
    """Tests for POST /admin/retrain endpoint."""
    
    def test_retrain_without_admin_key(self, test_client):
        """Test retraining without admin key should fail."""
        payload = {}
        response = test_client.post("/admin/retrain", json=payload)
        assert response.status_code == 401
    
    def test_retrain_with_invalid_admin_key(self, test_client):
        """Test retraining with invalid admin key should fail."""
        payload = {"admin_key": "invalid_key"}
        response = test_client.post("/admin/retrain", json=payload)
        assert response.status_code == 401
    
    def test_retrain_with_valid_admin_key(self, test_client):
        """Test retraining with valid admin key should succeed."""
        config = load_config()
        payload = {"admin_key": config.admin_key}
        response = test_client.post("/admin/retrain", json=payload)
        assert response.status_code == 200
        data = response.json()
        assert "message" in data
        assert "trained_at" in data
    
    def test_retrain_with_admin_key_in_header(self, test_client):
        """Test retraining with admin key in Authorization header."""
        config = load_config()
        headers = {"Authorization": f"Bearer {config.admin_key}"}
        response = test_client.post("/admin/retrain", json={}, headers=headers)
        assert response.status_code == 200


class TestRouteOrdering:
    """Tests to verify route ordering is correct."""
    
    def test_trending_declared_before_user_recommendations(self, test_client):
        """Verify that /recommendations/trending is declared before /recommendations/{user_id}."""
        # This test verifies the route ordering by checking that both endpoints exist
        # and that the more specific route (trending) doesn't conflict with the parameterized route
        
        # Test that trending endpoint works
        response_trending = test_client.get("/recommendations/trending")
        assert response_trending.status_code == 200
        
        # Test that user recommendations endpoint works
        response_user = test_client.get("/recommendations/123")
        assert response_user.status_code == 200
        
        # Both should return 200, confirming correct route ordering
        # FastAPI would return 404 for the user endpoint if route ordering was wrong
    
    def test_route_specificity(self, test_client):
        """Test that specific routes take precedence over parameterized routes."""
        # Trending should match /recommendations/trending
        response_trending = test_client.get("/recommendations/trending")
        assert response_trending.status_code == 200
        
        # User recommendations should match /recommendations/{user_id}
        response_user = test_client.get("/recommendations/999")
        assert response_user.status_code == 200
        
        # Similar items should match /recommendations/similar/{item_id}
        response_similar = test_client.get("/recommendations/similar/999")
        assert response_similar.status_code == 200


class TestErrorHandling:
    """Tests for error handling across endpoints."""
    
    def test_nonexistent_user_returns_error_or_empty(self, test_client):
        """Test that requesting recommendations for nonexistent user handles gracefully."""
        response = test_client.get("/recommendations/999999999")
        # Should either return empty results or handle gracefully
        assert response.status_code in [200, 404]
    
    def test_nonexistent_item_returns_error_or_empty(self, test_client):
        """Test that requesting similar items for nonexistent item handles gracefully."""
        response = test_client.get("/recommendations/similar/999999999")
        # Should either return empty results or handle gracefully
        assert response.status_code in [200, 404]


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
