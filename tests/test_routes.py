import unittest
from unittest.mock import patch, MagicMock
from fastapi.testclient import TestClient
from fastapi import FastAPI

from api.routes import router
from api.schemas import ItemScore

app = FastAPI()
app.include_router(router)


class TestRoutes(unittest.TestCase):
    def setUp(self):
        self.client = TestClient(app)

    @patch("api.services.recommendation_service.RecommendationService.recommend_trending")
    def test_trending(self, mock_recommend_trending):
        mock_recommend_trending.return_value = [
            ItemScore(item_id=1, score=5.0, category_id=10)
        ]
        response = self.client.get("/recommendations/trending?k=1")
        self.assertEqual(response.status_code, 200)
        data = response.json()
        self.assertIn("items", data)
        self.assertEqual(len(data["items"]), 1)
        self.assertEqual(data["window_days"], 7)

    @patch("api.services.recommendation_service.RecommendationService.recommend_for_user")
    def test_user_recommendations(self, mock_recommend_for_user):
        mock_recommend_for_user.return_value = [
            ItemScore(item_id=2, score=4.5, category_id=12)
        ]
        response = self.client.get("/recommendations/123?k=1")
        self.assertEqual(response.status_code, 200)
        data = response.json()
        self.assertEqual(data["user_id"], 123)
        self.assertEqual(len(data["items"]), 1)

    @patch("api.services.recommendation_service.RecommendationService.recommend_similar")
    def test_similar_items(self, mock_recommend_similar):
        mock_recommend_similar.return_value = [
            ItemScore(item_id=3, score=0.9, category_id=10)
        ]
        response = self.client.get("/recommendations/similar/1?k=1")
        self.assertEqual(response.status_code, 200)
        data = response.json()
        self.assertEqual(data["item_id"], 1)
        self.assertEqual(len(data["items"]), 1)

    @patch("api.services.recommendation_service.RecommendationService.get_model_comparison")
    def test_evaluation(self, mock_get_comparison):
        mock_get_comparison.return_value = [
            {"model": "pop", "metric": "precision", "k": 10, "value": 0.1, "split": "test"}
        ]
        response = self.client.get("/evaluation")
        self.assertEqual(response.status_code, 200)
        data = response.json()
        self.assertIn("results", data)
        self.assertEqual(len(data["results"]), 1)

    @patch("api.database.DatabaseLayer.save_interaction")
    def test_post_interaction(self, mock_save):
        mock_save.return_value = None
        payload = {
            "visitorid": 1,
            "itemid": 2,
            "event": "view"
        }
        response = self.client.post("/interactions", json=payload)
        self.assertEqual(response.status_code, 201)
        data = response.json()
        self.assertEqual(data["status"], "success")

    @patch("api.auth.verify_admin_key")
    def test_admin_retrain_unauthorized(self, mock_verify):
        mock_verify.return_value = False
        payload = {"admin_key": "wrong"}
        response = self.client.post("/admin/retrain", json=payload)
        self.assertEqual(response.status_code, 401)

    @patch("api.auth.verify_admin_key")
    def test_admin_retrain_authorized(self, mock_verify):
        mock_verify.return_value = True
        payload = {"admin_key": "correct"}
        response = self.client.post("/admin/retrain", json=payload)
        self.assertEqual(response.status_code, 200)
        data = response.json()
        self.assertEqual(data["status"], "success")


if __name__ == "__main__":
    unittest.main()
