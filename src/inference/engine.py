import os
import json
import sqlite3
from typing import Dict, List, Optional, Any
import pandas as pd
import numpy as np

from src.config import load_config
from src.models.popularity import PopularityModel
from src.models.mf import MatrixFactorization
from src.models.ncf import NCF
from src.models.content import ContentBasedModel
from src.models.hybrid import HybridModel
from src.models.cold_start import ColdStartHandler
from src.evaluation.metrics import precision_at_k, recall_at_k, ndcg_at_k, map_at_k, hit_rate_at_k


class InferenceEngine:
    """Engine for making recommendations using trained models."""
    
    def __init__(self):
        self.config = load_config()
        self.models_dir = self.config.paths.model_dir
        self.mappings_dir = self.config.paths.output_dir
        self.db_path = self.config.paths.database
        
        self.popularity_model: Optional[PopularityModel] = None
        self.mf_model: Optional[MatrixFactorization] = None
        self.ncf_model: Optional[NCF] = None
        self.content_model: Optional[ContentBasedModel] = None
        self.hybrid_model: Optional[HybridModel] = None
        self.cold_start_handler: Optional[ColdStartHandler] = None
        
        self.user_mapping: Optional[pd.DataFrame] = None
        self.item_mapping: Optional[pd.DataFrame] = None
        
        self.latest_availability: Dict[int, int] = {}
        self.item_categories: Dict[int, int] = {}
        
        self.hybrid_weights: Dict[str, float] = {}
    
    def load_artifacts(self, models_dir: str, mappings_dir: str, db_path: str) -> None:
        """Load all model artifacts, ID mappings, and latest availability from database."""
        self.models_dir = models_dir
        self.mappings_dir = mappings_dir
        self.db_path = db_path
        
        # Load ID mappings
        user_mapping_path = os.path.join(mappings_dir, 'user_mapping.parquet')
        item_mapping_path = os.path.join(mappings_dir, 'item_mapping.parquet')
        
        if os.path.exists(user_mapping_path):
            self.user_mapping = pd.read_parquet(user_mapping_path)
        if os.path.exists(item_mapping_path):
            self.item_mapping = pd.read_parquet(item_mapping_path)
        
        # Load model artifacts
        self._load_models()
        
        # Load latest availability from database
        self._load_latest_availability()
        
        # Load hybrid weights
        self._load_hybrid_weights()
    
    def _load_models(self) -> None:
        """Load all saved model artifacts."""
        # Load popularity model
        pop_path = os.path.join(self.models_dir, 'popularity.pt')
        if os.path.exists(pop_path):
            self.popularity_model = PopularityModel()
            self.popularity_model.load(pop_path)
        
        # Load MF model
        mf_path = os.path.join(self.models_dir, 'mf.pt')
        if os.path.exists(mf_path):
            self.mf_model = MatrixFactorization.load(mf_path)
        
        # Load NCF model
        ncf_path = os.path.join(self.models_dir, 'ncf.pt')
        if os.path.exists(ncf_path):
            self.ncf_model = NCF.load(ncf_path)
        
        # Load content model
        content_path = os.path.join(self.models_dir, 'content.pt')
        if os.path.exists(content_path):
            self.content_model = ContentBasedModel()
            self.content_model.load(content_path)
        
        # Load hybrid model
        hybrid_path = os.path.join(self.models_dir, 'hybrid.pt')
        if os.path.exists(hybrid_path):
            self.hybrid_model = HybridModel()
            self.hybrid_model.load(hybrid_path)
        
        # Create cold start handler
        if self.popularity_model and self.content_model:
            self.cold_start_handler = ColdStartHandler(self.popularity_model, self.content_model)
    
    def _load_latest_availability(self) -> None:
        """Load latest availability status for each item from database."""
        if not os.path.exists(self.db_path):
            return
        
        conn = sqlite3.connect(self.db_path)
        try:
            # Get the most recent availability for each item
            query = """
            SELECT DISTINCT itemid, value as available
            FROM (
                SELECT itemid, value,
                       ROW_NUMBER() OVER (PARTITION BY itemid ORDER BY timestamp_ms DESC) as rn
                FROM item_property_history
                WHERE property = 'available'
            )
            WHERE rn = 1
            """
            df = pd.read_sql_query(query, conn)
            self.latest_availability = dict(zip(df['itemid'], df['available']))
            
            # Get item categories
            cat_query = """
            SELECT DISTINCT itemid, value as categoryid
            FROM (
                SELECT itemid, value,
                       ROW_NUMBER() OVER (PARTITION BY itemid ORDER BY timestamp_ms DESC) as rn
                FROM item_property_history
                WHERE property = 'categoryid'
            )
            WHERE rn = 1
            """
            cat_df = pd.read_sql_query(cat_query, conn)
            self.item_categories = dict(zip(cat_df['itemid'], cat_df['categoryid']))
        finally:
            conn.close()
    
    def _load_hybrid_weights(self) -> None:
        """Load hybrid model weights from database."""
        if not os.path.exists(self.db_path):
            return
        
        conn = sqlite3.connect(self.db_path)
        try:
            query = "SELECT name, path FROM model_artifacts WHERE name = 'hybrid_weights'"
            df = pd.read_sql_query(query, conn)
            if not df.empty:
                weights_path = df.iloc[0]['path']
                if os.path.exists(weights_path):
                    with open(weights_path, 'r') as f:
                        self.hybrid_weights = json.load(f)
        finally:
            conn.close()
    
    def _get_encoded_user_idx(self, user_id: int) -> Optional[int]:
        """Map raw user_id to encoded index."""
        if self.user_mapping is None:
            return None
        match = self.user_mapping[self.user_mapping['original_id'] == user_id]
        if not match.empty:
            return int(match.iloc[0]['encoded_id'])
        return None
    
    def _get_encoded_item_idx(self, item_id: int) -> Optional[int]:
        """Map raw item_id to encoded index."""
        if self.item_mapping is None:
            return None
        match = self.item_mapping[self.item_mapping['original_id'] == item_id]
        if not match.empty:
            return int(match.iloc[0]['encoded_id'])
        return None
    
    def _get_available_items(self) -> List[int]:
        """Get list of item_ids that are currently available (available=1)."""
        return [item_id for item_id, available in self.latest_availability.items() if available == 1]
    
    def recommend_for_user(self, user_id: int, k: int = 10, model_name: str = 'hybrid') -> List[Dict[str, Any]]:
        """Generate recommendations for a user using the specified model."""
        # Handle cold start for unknown users
        user_idx = self._get_encoded_user_idx(user_id)
        if user_idx is None:
            if self.cold_start_handler:
                return self.cold_start_handler.recommend_for_new_user(k)
            return []
        
        available_items = self._get_available_items()
        if not available_items:
            return []
        
        # Get recommendations based on model
        if model_name == 'hybrid' and self.hybrid_model:
            item_indices = self.hybrid_model.recommend(
                user_idx, None, k, available_items
            )
        elif model_name == 'popularity' and self.popularity_model:
            item_indices = self.popularity_model.recommend(
                user_idx, k, available_items
            )
        elif model_name == 'mf' and self.mf_model:
            item_indices = self._recommend_with_mf(user_idx, k, available_items)
        elif model_name == 'ncf' and self.ncf_model:
            item_indices = self._recommend_with_ncf(user_idx, k, available_items)
        else:
            # Fallback to hybrid if available
            if self.hybrid_model:
                item_indices = self.hybrid_model.recommend(
                    user_idx, None, k, available_items
                )
            elif self.popularity_model:
                item_indices = self.popularity_model.recommend(
                    user_idx, k, available_items
                )
            else:
                return []
        
        # Convert encoded indices back to original item_ids
        if self.item_mapping is not None:
            results = []
            for item_idx in item_indices:
                match = self.item_mapping[self.item_mapping['encoded_id'] == item_idx]
                if not match.empty:
                    item_id = int(match.iloc[0]['original_id'])
                    category_id = self.item_categories.get(item_id)
                    results.append({
                        'item_id': item_id,
                        'score': float(item_idx),  # Placeholder score
                        'category_id': category_id
                    })
            return results[:k]
        
        return []
    
    def _recommend_with_mf(self, user_idx: int, k: int, available_items: List[int]) -> List[int]:
        """Get recommendations using MF model."""
        if not self.mf_model:
            return []
        
        scores = []
        for item_idx in available_items:
            score = self.mf_model.forward(user_idx, item_idx)
            scores.append((item_idx, score))
        
        scores.sort(key=lambda x: x[1], reverse=True)
        return [item_idx for item_idx, _ in scores[:k]]
    
    def _recommend_with_ncf(self, user_idx: int, k: int, available_items: List[int]) -> List[int]:
        """Get recommendations using NCF model."""
        if not self.ncf_model:
            return []
        
        scores = []
        for item_idx in available_items:
            score = self.ncf_model.forward(user_idx, item_idx)
            scores.append((item_idx, score))
        
        scores.sort(key=lambda x: x[1], reverse=True)
        return [item_idx for item_idx, _ in scores[:k]]
    
    def recommend_trending(self, k: int = 10, days: int = 7) -> List[Dict[str, Any]]:
        """Get trending items by delegating to database layer."""
        if not os.path.exists(self.db_path):
            return []
        
        conn = sqlite3.connect(self.db_path)
        try:
            # Get max timestamp from events for trending calculation
            max_ts_query = "SELECT MAX(timestamp_ms) as max_ts FROM events"
            max_ts_df = pd.read_sql_query(max_ts_query, conn)
            max_ts = max_ts_df.iloc[0]['max_ts'] if not max_ts_df.empty else 0
            
            # Calculate trending score based on event weights
            # Views=1, AddToCart=3, Transaction=5
            trending_query = """
            SELECT 
                e.itemid,
                SUM(CASE 
                    WHEN e.event_type = 'view' THEN 1
                    WHEN e.event_type = 'addtocart' THEN 3
                    WHEN e.event_type = 'transaction' THEN 5
                    ELSE 0
                END) as score
            FROM events e
            WHERE e.timestamp_ms >= ?
            GROUP BY e.itemid
            ORDER BY score DESC
            LIMIT ?
            """
            
            cutoff_ts = max_ts - (days * 24 * 60 * 60 * 1000)
            df = pd.read_sql_query(trending_query, conn, params=(cutoff_ts, k * 10))
            
            # Filter by availability
            results = []
            for _, row in df.iterrows():
                item_id = int(row['itemid'])
                if self.latest_availability.get(item_id, 0) == 1:
                    category_id = self.item_categories.get(item_id)
                    results.append({
                        'item_id': item_id,
                        'score': float(row['score']),
                        'category_id': category_id
                    })
                    if len(results) >= k:
                        break
            
            return results
        finally:
            conn.close()
    
    def recommend_similar(self, item_id: int, k: int = 10) -> List[Dict[str, Any]]:
        """Get items similar to the given item using content-based model."""
        item_idx = self._get_encoded_item_idx(item_id)
        if item_idx is None:
            return []
        
        if not self.content_model:
            return []
        
        available_items = self._get_available_items()
        similar_indices = self.content_model.recommend(
            item_idx, k, available_items
        )
        
        # Convert encoded indices back to original item_ids
        if self.item_mapping is not None:
            results = []
            for idx in similar_indices:
                match = self.item_mapping[self.item_mapping['encoded_id'] == idx]
                if not match.empty:
                    sim_item_id = int(match.iloc[0]['original_id'])
                    if sim_item_id != item_id:  # Don't return the item itself
                        category_id = self.item_categories.get(sim_item_id)
                        results.append({
                            'item_id': sim_item_id,
                            'score': float(idx),  # Placeholder score
                            'category_id': category_id
                        })
            return results[:k]
        
        return []
    
    def get_model_comparison(self) -> List[Dict[str, Any]]:
        """Get evaluation results for all models from database."""
        if not os.path.exists(self.db_path):
            return []
        
        conn = sqlite3.connect(self.db_path)
        try:
            query = """
            SELECT model_name, metric, k, value, dataset_split
            FROM evaluation_results
            ORDER BY model_name, metric
            """
            df = pd.read_sql_query(query, conn)
            
            results = []
            for _, row in df.iterrows():
                results.append({
                    'model': row['model_name'],
                    'metric': row['metric'],
                    'k': int(row['k']),
                    'value': float(row['value']),
                    'split': row['dataset_split']
                })
            
            return results
        finally:
            conn.close()
