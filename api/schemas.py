from typing import List, Optional, Literal
from pydantic import BaseModel, Field


class ItemScore(BaseModel):
    """Represents a scored item in recommendations."""
    item_id: int = Field(..., description="The unique identifier of the item")
    score: float = Field(..., description="The recommendation score for this item")
    category_id: Optional[int] = Field(None, description="The category ID of the item")

    model_config = {
        "json_schema_extra": {
            "example": {
                "item_id": 12345,
                "score": 0.8567,
                "category_id": 101
            }
        }
    }


class TrendingResponse(BaseModel):
    """Response model for trending products endpoint."""
    items: List[ItemScore] = Field(..., description="List of trending items with scores")
    window_days: int = Field(..., description="Number of days for the trending window")

    model_config = {
        "json_schema_extra": {
            "example": {
                "items": [
                    {"item_id": 12345, "score": 0.95, "category_id": 101},
                    {"item_id": 67890, "score": 0.87, "category_id": 102}
                ],
                "window_days": 7
            }
        }
    }


class UserRecommendationsResponse(BaseModel):
    """Response model for user recommendations endpoint."""
    user_id: int = Field(..., description="The user ID for recommendations")
    items: List[ItemScore] = Field(..., description="List of recommended items with scores")
    model: str = Field(..., description="Name of the model used for recommendations")

    model_config = {
        "json_schema_extra": {
            "example": {
                "user_id": 98765,
                "items": [
                    {"item_id": 12345, "score": 0.92, "category_id": 101},
                    {"item_id": 67890, "score": 0.88, "category_id": 102}
                ],
                "model": "hybrid"
            }
        }
    }


class SimilarItemsResponse(BaseModel):
    """Response model for similar items endpoint."""
    item_id: int = Field(..., description="The item ID to find similar items for")
    items: List[ItemScore] = Field(..., description="List of similar items with scores")

    model_config = {
        "json_schema_extra": {
            "example": {
                "item_id": 12345,
                "items": [
                    {"item_id": 54321, "score": 0.91, "category_id": 101},
                    {"item_id": 98765, "score": 0.87, "category_id": 101}
                ]
            }
        }
    }


class ModelMetric(BaseModel):
    """Model evaluation metric result."""
    model: str = Field(..., description="Name of the model")
    metric: str = Field(..., description="Name of the metric (e.g., precision@10)")
    k: int = Field(..., description="K value for the metric (e.g., 10)")
    value: float = Field(..., description="The metric value")
    split: str = Field(..., description="Dataset split (train, validation, or test)")

    model_config = {
        "json_schema_extra": {
            "example": {
                "model": "hybrid",
                "metric": "ndcg",
                "k": 10,
                "value": 0.756,
                "split": "test"
            }
        }
    }


class EvaluationResultsResponse(BaseModel):
    """Response model for evaluation results endpoint."""
    results: List[ModelMetric] = Field(..., description="List of model evaluation metrics")

    model_config = {
        "json_schema_extra": {
            "example": {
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
        }
    }


class InteractionRequest(BaseModel):
    """Request model for logging user interactions."""
    visitorid: int = Field(..., ge=1, description="The visitor/user ID")
    itemid: int = Field(..., ge=1, description="The item ID interacted with")
    event: Literal['view', 'addtocart', 'transaction'] = Field(..., description="Type of interaction event")
    timestamp_ms: Optional[int] = Field(None, description="Unix timestamp in milliseconds")

    model_config = {
        "json_schema_extra": {
            "example": {
                "visitorid": 98765,
                "itemid": 12345,
                "event": "view",
                "timestamp_ms": 1699900000000
            }
        }
    }


class InteractionResponse(BaseModel):
    """Response model for interaction logging."""
    success: bool = Field(..., description="Whether the interaction was logged successfully")
    message: str = Field(..., description="Status message")

    model_config = {
        "json_schema_extra": {
            "example": {
                "success": True,
                "message": "Interaction logged successfully"
            }
        }
    }


class RetrainRequest(BaseModel):
    """Request model for admin retraining endpoint."""
    admin_key: str = Field(..., min_length=1, description="Admin authentication key")

    model_config = {
        "json_schema_extra": {
            "example": {
                "admin_key": "admin-retrain-key"
            }
        }
    }


class RetrainResponse(BaseModel):
    """Response model for retraining endpoint."""
    success: bool = Field(..., description="Whether retraining was initiated successfully")
    message: str = Field(..., description="Status message")

    model_config = {
        "json_schema_extra": {
            "example": {
                "success": True,
                "message": "Retraining initiated successfully"
            }
        }
    }


class ErrorResponse(BaseModel):
    """Error response model."""
    detail: str = Field(..., description="Error message")

    model_config = {
        "json_schema_extra": {
            "example": {
                "detail": "User not found"
            }
        }
    }
