"""
Recommendation service layer that delegates to InferenceEngine and DatabaseLayer.
"""
from typing import List, Optional
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from src.inference.engine import InferenceEngine
from api.database import DatabaseLayer
from api.schemas import (
    ItemScore,
    TrendingResponse,
    UserRecommendationsResponse,
    SimilarItemsResponse,
    EvaluationResultsResponse
)


class RecommendationService:
    """
    Business logic layer for recommendations.
    
    Initializes InferenceEngine and DatabaseLayer, and provides methods
    that delegate to them while handling availability filtering and cold-start.
    """
    
    def __init__(self, models_dir: str = "saved_models", 
                 mappings_dir: str = "saved_models",
                 db_path: str = "data/recommender.db"):
        """
        Initialize the recommendation service.
        
        Args:
            models_dir: Directory containing model artifacts
            mappings_dir: Directory containing ID mappings
            db_path: Path to SQLite database
        """
        self.inference_engine = InferenceEngine.load_artifacts(
            models_dir=models_dir,
            mappings_dir=mappings_dir,
            db_path=db_path
        )
        self.db_layer = DatabaseLayer(db_path=db_path)
    
    def recommend_trending(self, k: int = 10, days: int = 7) -> TrendingResponse:
        """
        Get trending recommendations.
        
        Args:
            k: Number of items to return
            days: Number of days to look back
        
        Returns:
            TrendingResponse with items and window_days
        """
        items = self.db_layer.get_trending(limit=k, days=days)
        return TrendingResponse(items=items, window_days=days)
    
    def recommend_for_user(self, user_id: int, k: int = 10, 
                          model: str = 'hybrid') -> UserRecommendationsResponse:
        """
        Get recommendations for a specific user.
        
        Args:
            user_id: Raw user ID
            k: Number of items to return
            model: Model to use for recommendations
        
        Returns:
            UserRecommendationsResponse with user_id, items, and model
        """
        items = self.inference_engine.recommend_for_user(
            user_id=user_id,
            k=k,
            model_name=model
        )
        return UserRecommendationsResponse(
            user_id=user_id,
            items=items,
            model=model
        )
    
    def recommend_similar(self, item_id: int, k: int = 10) -> SimilarItemsResponse:
        """
        Get items similar to a given item.
        
        Args:
            item_id: Raw item ID
            k: Number of similar items to return
        
        Returns:
            SimilarItemsResponse with item_id and similar items
        """
        items = self.inference_engine.recommend_similar(
            item_id=item_id,
            k=k
        )
        return SimilarItemsResponse(item_id=item_id, items=items)
    
    def get_model_comparison(self) -> EvaluationResultsResponse:
        """
        Get evaluation results for all models.
        
        Returns:
            EvaluationResultsResponse with all model metrics
        """
        results = self.db_layer.get_evaluation_results()
        return EvaluationResultsResponse(results=results)
