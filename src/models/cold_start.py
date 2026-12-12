"""
Cold-start fallback handler for recommendation system.
Provides recommendations for new users and new items when primary models cannot.
"""

from typing import List, Optional, Set, Any


class ColdStartHandler:
    """
    Handles cold-start scenarios by providing fallback recommendations.
    
    For new users (not in training data): recommends popular items.
    For new items (not in training data): recommends similar items based on content.
    
    Attributes:
        popularity_model: Trained PopularityModel instance for new user recommendations.
        content_model: Trained ContentBasedModel instance for new item recommendations.
    """
    
    def __init__(self, popularity_model: Any, content_model: Any):
        """
        Initialize the cold-start handler with popularity and content models.
        
        Args:
            popularity_model: A trained PopularityModel with recommend(user_idx, k, available_items) method.
            content_model: A trained ContentBasedModel with recommend(item_idx, k, available_items) method.
        """
        self.popularity_model = popularity_model
        self.content_model = content_model
    
    def recommend_for_new_user(self, k: int, available_items: Optional[Set[int]] = None) -> List[int]:
        """
        Recommend items for a new user who has no interaction history.
        
        Uses the popularity model to recommend the most popular items
        among those that are currently available.
        
        Args:
            k: Number of items to recommend.
            available_items: Set of item indices that are currently available.
                           If None, uses all items known to the popularity model.
        
        Returns:
            List of item indices representing the top-k recommended items.
        """
        if available_items is None:
            return self.popularity_model.recommend(user_idx=0, k=k, available_items=None)
        
        return self.popularity_model.recommend(user_idx=0, k=k, available_items=available_items)
    
    def recommend_for_new_item(self, item_idx: int, k: int, 
                                available_items: Optional[Set[int]] = None) -> List[int]:
        """
        Recommend items similar to a new item that has no interaction history.
        
        Uses the content-based model to find items with similar features
        (category, parent categories, availability).
        
        Args:
            item_idx: Index of the new item to find similar items for.
            k: Number of similar items to recommend.
            available_items: Set of item indices that are currently available.
                           If None, uses all items known to the content model.
        
        Returns:
            List of item indices representing the top-k similar items.
        """
        return self.content_model.recommend(item_idx=item_idx, k=k, available_items=available_items)


def create_cold_start_handler(popularity_model: Any, content_model: Any) -> ColdStartHandler:
    """
    Factory function to create a ColdStartHandler instance.
    
    Args:
        popularity_model: A trained PopularityModel instance.
        content_model: A trained ContentBasedModel instance.
    
    Returns:
        Configured ColdStartHandler instance.
    """
    return ColdStartHandler(popularity_model=popularity_model, content_model=content_model)

