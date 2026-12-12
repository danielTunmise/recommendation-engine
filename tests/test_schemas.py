import pytest
from pydantic import ValidationError
from api.schemas import (
    ItemScore,
    TrendingResponse,
    UserRecommendationsResponse,
    SimilarItemsResponse,
    ModelMetric,
    EvaluationResultsResponse,
    InteractionRequest,
    InteractionResponse,
    RetrainRequest,
    RetrainResponse,
    ErrorResponse
)


class TestItemScore:
    """Tests for ItemScore schema."""

    def test_valid_item_score(self):
        """Test creating a valid ItemScore."""
        item = ItemScore(item_id=12345, score=0.8567, category_id=101)
        assert item.item_id == 12345
        assert item.score == 0.8567
        assert item.category_id == 101

    def test_item_score_without_category(self):
        """Test ItemScore without optional category_id."""
        item = ItemScore(item_id=12345, score=0.8567)
        assert item.item_id == 12345
        assert item.score == 0.8567
        assert item.category_id is None

    def test_item_score_missing_required_field(self):
        """Test ItemScore validation with missing required field."""
        with pytest.raises(ValidationError) as exc_info:
            ItemScore(item_id=12345, score=0.8567)
        # This should pass as category_id is optional


class TestTrendingResponse:
    """Tests for TrendingResponse schema."""

    def test_valid_trending_response(self):
        """Test creating a valid TrendingResponse."""
        items = [
            ItemScore(item_id=12345, score=0.95, category_id=101),
            ItemScore(item_id=67890, score=0.87, category_id=102)
        ]
        response = TrendingResponse(items=items, window_days=7)
        assert len(response.items) == 2
        assert response.window_days == 7

    def test_trending_response_example(self):
        """Test that the example in json_schema_extra is valid."""
        example = {
            "items": [
                {"item_id": 12345, "score": 0.95, "category_id": 101},
                {"item_id": 67890, "score": 0.87, "category_id": 102}
            ],
            "window_days": 7
        }
        response = TrendingResponse(**example)
        assert response.items[0].item_id == 12345


class TestUserRecommendationsResponse:
    """Tests for UserRecommendationsResponse schema."""

    def test_valid_user_recommendations(self):
        """Test creating a valid UserRecommendationsResponse."""
        items = [
            ItemScore(item_id=12345, score=0.92, category_id=101),
            ItemScore(item_id=67890, score=0.88, category_id=102)
        ]
        response = UserRecommendationsResponse(
            user_id=98765,
            items=items,
            model="hybrid"
        )
        assert response.user_id == 98765
        assert len(response.items) == 2
        assert response.model == "hybrid"

    def test_user_recommendations_example(self):
        """Test that the example in json_schema_extra is valid."""
        example = {
            "user_id": 98765,
            "items": [
                {"item_id": 12345, "score": 0.92, "category_id": 101},
                {"item_id": 67890, "score": 0.88, "category_id": 102}
            ],
            "model": "hybrid"
        }
        response = UserRecommendationsResponse(**example)
        assert response.user_id == 98765


class TestSimilarItemsResponse:
    """Tests for SimilarItemsResponse schema."""

    def test_valid_similar_items(self):
        """Test creating a valid SimilarItemsResponse."""
        items = [
            ItemScore(item_id=54321, score=0.91, category_id=101),
            ItemScore(item_id=98765, score=0.87, category_id=101)
        ]
        response = SimilarItemsResponse(item_id=12345, items=items)
        assert response.item_id == 12345
        assert len(response.items) == 2

    def test_similar_items_example(self):
        """Test that the example in json_schema_extra is valid."""
        example = {
            "item_id": 12345,
            "items": [
                {"item_id": 54321, "score": 0.91, "category_id": 101},
                {"item_id": 98765, "score": 0.87, "category_id": 101}
            ]
        }
        response = SimilarItemsResponse(**example)
        assert response.item_id == 12345


class TestModelMetric:
    """Tests for ModelMetric schema."""

    def test_valid_model_metric(self):
        """Test creating a valid ModelMetric."""
        metric = ModelMetric(
            model="hybrid",
            metric="ndcg",
            k=10,
            value=0.756,
            split="test"
        )
        assert metric.model == "hybrid"
        assert metric.metric == "ndcg"
        assert metric.k == 10
        assert metric.value == 0.756
        assert metric.split == "test"

    def test_model_metric_example(self):
        """Test that the example in json_schema_extra is valid."""
        example = {
            "model": "hybrid",
            "metric": "ndcg",
            "k": 10,
            "value": 0.756,
            "split": "test"
        }
        metric = ModelMetric(**example)
        assert metric.model == "hybrid"


class TestEvaluationResultsResponse:
    """Tests for EvaluationResultsResponse schema."""

    def test_valid_evaluation_results(self):
        """Test creating a valid EvaluationResultsResponse."""
        results = [
            ModelMetric(model="popularity", metric="precision", k=10, value=0.234, split="test"),
            ModelMetric(model="hybrid", metric="ndcg", k=10, value=0.756, split="test")
        ]
        response = EvaluationResultsResponse(results=results)
        assert len(response.results) == 2

    def test_evaluation_results_example(self):
        """Test that the example in json_schema_extra is valid."""
        example = {
            "results": [
                {
                    "model": "popularity",
                    "metric": "precision",
                    "k": 10,
                    "value": 0.234,
                    "split": "test"
                },
                {
                    "model": "hybrid",
                    "metric": "ndcg",
                    "k": 10,
                    "value": 0.756,
                    "split": "test"
                }
            ]
        }
        response = EvaluationResultsResponse(**example)
        assert len(response.results) == 2


class TestInteractionRequest:
    """Tests for InteractionRequest schema."""

    def test_valid_interaction_request(self):
        """Test creating a valid InteractionRequest."""
        request = InteractionRequest(
            visitorid=98765,
            itemid=12345,
            event="view",
            timestamp_ms=1699900000000
        )
        assert request.visitorid == 98765
        assert request.itemid == 12345
        assert request.event == "view"
        assert request.timestamp_ms == 1699900000000

    def test_interaction_request_without_timestamp(self):
        """Test InteractionRequest without optional timestamp_ms."""
        request = InteractionRequest(
            visitorid=98765,
            itemid=12345,
            event="transaction"
        )
        assert request.visitorid == 98765
        assert request.itemid == 12345
        assert request.event == "transaction"
        assert request.timestamp_ms is None

    def test_interaction_request_invalid_event(self):
        """Test InteractionRequest with invalid event type."""
        with pytest.raises(ValidationError):
            InteractionRequest(
                visitorid=98765,
                itemid=12345,
                event="invalid_event"
            )

    def test_interaction_request_example(self):
        """Test that the example in json_schema_extra is valid."""
        example = {
            "visitorid": 98765,
            "itemid": 12345,
            "event": "view",
            "timestamp_ms": 1699900000000
        }
        request = InteractionRequest(**example)
        assert request.event == "view"


class TestInteractionResponse:
    """Tests for InteractionResponse schema."""

    def test_valid_interaction_response(self):
        """Test creating a valid InteractionResponse."""
        response = InteractionResponse(
            success=True,
            message="Interaction logged successfully"
        )
        assert response.success is True
        assert response.message == "Interaction logged successfully"

    def test_interaction_response_example(self):
        """Test that the example in json_schema_extra is valid."""
        example = {
            "success": True,
            "message": "Interaction logged successfully"
        }
        response = InteractionResponse(**example)
        assert response.success is True


class TestRetrainRequest:
    """Tests for RetrainRequest schema."""

    def test_valid_retrain_request(self):
        """Test creating a valid RetrainRequest."""
        request = RetrainRequest(admin_key="your-admin-key-here")
        assert request.admin_key == "your-admin-key-here"

    def test_retrain_request_example(self):
        """Test that the example in json_schema_extra is valid."""
        example = {"admin_key": "your-admin-key-here"}
        request = RetrainRequest(**example)
        assert request.admin_key == "your-admin-key-here"


class TestRetrainResponse:
    """Tests for RetrainResponse schema."""

    def test_valid_retrain_response(self):
        """Test creating a valid RetrainResponse."""
        response = RetrainResponse(
            success=True,
            message="Retraining initiated successfully"
        )
        assert response.success is True
        assert response.message == "Retraining initiated successfully"

    def test_retrain_response_example(self):
        """Test that the example in json_schema_extra is valid."""
        example = {
            "success": True,
            "message": "Retraining initiated successfully"
        }
        response = RetrainResponse(**example)
        assert response.success is True


class TestErrorResponse:
    """Tests for ErrorResponse schema."""

    def test_valid_error_response(self):
        """Test creating a valid ErrorResponse."""
        response = ErrorResponse(detail="User not found")
        assert response.detail == "User not found"

    def test_error_response_example(self):
        """Test that the example in json_schema_extra is valid."""
        example = {"detail": "User not found"}
        response = ErrorResponse(**example)
        assert response.detail == "User not found"


class TestSchemaSerialization:
    """Tests for schema serialization/deserialization."""

    def test_item_score_model_dump(self):
        """Test ItemScore serialization."""
        item = ItemScore(item_id=12345, score=0.8567, category_id=101)
        data = item.model_dump()
        assert data == {
            "item_id": 12345,
            "score": 0.8567,
            "category_id": 101
        }

    def test_item_score_model_dump_json(self):
        """Test ItemScore JSON serialization."""
        item = ItemScore(item_id=12345, score=0.8567, category_id=101)
        json_str = item.model_dump_json()
        assert '"item_id": 12345' in json_str
        assert '"score": 0.8567' in json_str

    def test_item_score_model_validate_json(self):
        """Test ItemScore JSON deserialization."""
        json_str = '{"item_id": 12345, "score": 0.8567, "category_id": 101}'
        item = ItemScore.model_validate_json(json_str)
        assert item.item_id == 12345
        assert item.score == 0.8567

    def test_trending_response_model_dump(self):
        """Test TrendingResponse serialization."""
        items = [ItemScore(item_id=12345, score=0.95, category_id=101)]
        response = TrendingResponse(items=items, window_days=7)
        data = response.model_dump()
        assert data["window_days"] == 7
        assert len(data["items"]) == 1
        assert data["items"][0]["item_id"] == 12345
