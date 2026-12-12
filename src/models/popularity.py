import os
import pickle
from datetime import datetime, timedelta
from typing import List, Set, Optional

import numpy as np
import pandas as pd


class PopularityModel:
    """
    Popularity baseline model that computes item scores based on:
    - View counts
    - Purchase counts
    - Category popularity
    - Trending scores (weighted blend over last N days)
    """
    
    def __init__(self, config=None):
        """
        Initialize the PopularityModel.
        
        Args:
            config: Configuration object with event_weights and trending_weights
        """
        self.config = config
        self.item_scores = {}
        self.item_categories = {}
        self.trending_scores = {}
        self.popularity_scores = {}
        self.category_popularity = {}
        self.max_timestamp = None
        
    def train(self, events_df: pd.DataFrame, item_props_df: pd.DataFrame, 
              cat_tree_df: pd.DataFrame = None) -> None:
        """
        Train the popularity model by computing item scores.
        
        Args:
            events_df: DataFrame with columns [timestamp, visitorid, event, itemid, transactionid]
            item_props_df: DataFrame with columns [timestamp, itemid, property, value]
            cat_tree_df: DataFrame with columns [categoryid, parentid]
        """
        # Get event weights from config or use defaults
        if self.config and hasattr(self.config, 'event_weights'):
            weights = self.config.event_weights
        else:
            weights = {'view': 1, 'addtocart': 3, 'transaction': 5}
        
        # Get trending weights from config or use defaults
        if self.config and hasattr(self.config, 'trending_weights'):
            trending_weights = self.config.trending_weights
        else:
            trending_weights = {'view': 1, 'addtocart': 3, 'transaction': 5}
        
        # Get trending window days from config or use default
        if self.config and hasattr(self.config, 'trending_window_days'):
            window_days = self.config.trending_window_days
        else:
            window_days = 7
        
        # Find the maximum timestamp in events
        self.max_timestamp = events_df['timestamp'].max()
        
        # Store item categories first so scores can use them
        self._store_item_categories(item_props_df)
        
        # Compute basic popularity scores (views, purchases, etc.)
        self._compute_popularity_scores(events_df, weights)
        
        # Compute trending scores
        self._compute_trending_scores(events_df, trending_weights, window_days)
        
        # Compute category popularity
        self._compute_category_popularity(events_df, weights)
        
        # Compute final item scores
        self._compute_final_scores()
        
    def _compute_popularity_scores(self, events_df: pd.DataFrame, weights: dict) -> None:
        """Compute basic popularity scores for each item."""
        # Create a weight column
        events_df = events_df.copy()
        events_df['weight'] = events_df['event'].map(weights)
        
        # Group by itemid and sum weights
        popularity = events_df.groupby('itemid')['weight'].sum().to_dict()
        self.popularity_scores = popularity
        
    def _compute_trending_scores(self, events_df: pd.DataFrame, 
                                  trending_weights: dict, window_days: int) -> None:
        """Compute trending scores based on recent activity."""
        # Create a weight column for trending
        events_df = events_df.copy()
        events_df['trend_weight'] = events_df['event'].map(trending_weights)
        
        # Calculate the cutoff timestamp (window_days before max timestamp)
        if pd.api.types.is_datetime64_any_dtype(events_df['timestamp']):
            cutoff = self.max_timestamp - timedelta(days=window_days)
        else:
            # Assume timestamp is in milliseconds
            cutoff = self.max_timestamp - (window_days * 24 * 60 * 60 * 1000)
        
        # Filter events within the window
        recent_events = events_df[events_df['timestamp'] >= cutoff]
        
        # Group by itemid and sum trending weights
        trending = recent_events.groupby('itemid')['trend_weight'].sum().to_dict()
        self.trending_scores = trending
        
    def _compute_category_popularity(self, events_df: pd.DataFrame, weights: dict) -> None:
        """Compute category-level popularity scores."""
        # Create a weight column
        events_df = events_df.copy()
        events_df['weight'] = events_df['event'].map(weights)
        
        # Group by itemid to get item-level weights
        item_weights = events_df.groupby('itemid')['weight'].sum().to_dict()
        
        # Store item weights for later use
        self.item_weights = item_weights
        
        cat_pop = {}
        for itemid, w in item_weights.items():
            cat = self.item_categories.get(itemid)
            if cat is not None and pd.notna(w):
                cat_pop[cat] = cat_pop.get(cat, 0) + w
        self.category_popularity = cat_pop
        
    def _compute_final_scores(self) -> None:
        """Compute final item scores combining all factors."""
        all_items = set(self.popularity_scores.keys()) | set(self.trending_scores.keys())
        
        for itemid in all_items:
            pop_score = self.popularity_scores.get(itemid, 0)
            trend_score = self.trending_scores.get(itemid, 0)
            
            cat_score = self.category_popularity.get(self.item_categories.get(itemid), 0)
            self.item_scores[itemid] = pop_score + trend_score * 0.5 + cat_score * 0.1
            
    def _store_item_categories(self, item_props_df: pd.DataFrame) -> None:
        """Store item category information."""
        # Filter for category property
        if 'property' in item_props_df.columns:
            category_rows = item_props_df[item_props_df['property'].isin(['categoryid', 'category'])].sort_values('timestamp').drop_duplicates('itemid', keep='last')
            self.item_categories = dict(zip(category_rows['itemid'], category_rows['value']))
        else:
            self.item_categories = {}
            
    def recommend(self, user_idx: int, k: int, 
                  available_items: Optional[Set[int]] = None) -> List[int]:
        """
        Recommend top-k items based on popularity.
        
        Args:
            user_idx: User index (not used in popularity model)
            k: Number of items to recommend
            available_items: Set of available item indices
            
        Returns:
            List of top-k item indices
        """
        # Get items to consider
        if available_items is not None:
            candidates = {item: score for item, score in self.item_scores.items() 
                         if item in available_items}
        else:
            candidates = self.item_scores.copy()
        
        # Sort by score descending
        sorted_items = sorted(candidates.items(), key=lambda x: x[1], reverse=True)
        
        # Return top-k item IDs
        return [item for item, score in sorted_items[:k]]
    
    def save_artifact(self, path: str) -> None:
        """
        Save the model artifact to disk.
        
        Args:
            path: Path to save the artifact
        """
        artifact = {
            'item_scores': self.item_scores,
            'item_categories': self.item_categories,
            'category_popularity': self.category_popularity,
            'max_timestamp': self.max_timestamp,
            'config': self.config
        }
        
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, 'wb') as f:
            pickle.dump(artifact, f)
    
    @classmethod
    def load_artifact(cls, path: str) -> 'PopularityModel':
        """
        Load a model artifact from disk.
        
        Args:
            path: Path to load the artifact from
            
        Returns:
            Loaded PopularityModel instance
        """
        with open(path, 'rb') as f:
            artifact = pickle.load(f)
        
        model = cls(config=artifact.get('config'))
        model.item_scores = artifact['item_scores']
        model.item_categories = artifact['item_categories']
        model.max_timestamp = artifact['max_timestamp']
        
        return model


def train_popularity(events_df: pd.DataFrame, item_props_df: pd.DataFrame,
                     cat_tree_df: pd.DataFrame = None, config=None) -> PopularityModel:
    """
    Convenience function to train a popularity model.
    
    Args:
        events_df: DataFrame with event data
        item_props_df: DataFrame with item properties
        cat_tree_df: DataFrame with category tree
        config: Configuration object
        
    Returns:
        Trained PopularityModel instance
    """
    model = PopularityModel(config=config)
    model.train(events_df, item_props_df, cat_tree_df)
    return model
