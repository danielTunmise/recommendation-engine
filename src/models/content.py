"""
Content-based recommendation model using item properties and category tree.
"""

import pickle
import numpy as np
import pandas as pd
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple


class ContentBasedModel:
    """
    Content-based recommendation model using categories, parent categories,
    and availability flags.
    """

    def __init__(self, n_items: int, embedding_dim: int = 32):
        self.n_items = n_items
        self.embedding_dim = embedding_dim
        self.item_features: Optional[np.ndarray] = None
        self.similarity_matrix: Optional[np.ndarray] = None
        self.item_categories: Dict[int, int] = {}
        self.available_items: Set[int] = set()
        
        # Internal lookup structures
        self._all_categories: Set[int] = set()
        self._cat_to_idx: Dict[int, int] = {}
        self._n_categories: int = 0
        self._category_map: Dict[int, int] = {}  # itemid -> categoryid
        self._availability_map: Dict[int, int] = {}  # itemid -> availability (0 or 1)
        self._cat_parent_map: Dict[int, int] = {}  # categoryid -> parentid

    def _build_item_features(
        self,
        item_props_df: pd.DataFrame,
        cat_tree_df: pd.DataFrame,
        train_cutoff_ts: int
    ) -> None:
        """
        Extract item features from properties and category tree, strictly filtering
        by train_cutoff_ts for evaluation correctness.
        """
        # 1. Build category tree maps
        if not cat_tree_df.empty:
            for _, row in cat_tree_df.iterrows():
                cat_id = row['categoryid']
                parent_id = row['parentid']
                if pd.notna(cat_id):
                    cat_id_int = int(cat_id)
                    self._all_categories.add(cat_id_int)
                    if pd.notna(parent_id):
                        parent_id_int = int(parent_id)
                        self._cat_parent_map[cat_id_int] = parent_id_int
                        self._all_categories.add(parent_id_int)

        # Create category index mapping
        sorted_cats = sorted(list(self._all_categories))
        self._cat_to_idx = {cat_id: idx for idx, cat_id in enumerate(sorted_cats)}
        self._n_categories = len(self._cat_to_idx)

        # 2. Filter item properties before training cutoff
        if not item_props_df.empty and 'timestamp' in item_props_df.columns:
            filtered_props = item_props_df[item_props_df['timestamp'] < train_cutoff_ts]
        else:
            filtered_props = item_props_df

        # Sort by timestamp ascending so latest values override earlier ones
        if not filtered_props.empty and 'timestamp' in filtered_props.columns:
            filtered_props = filtered_props.sort_values('timestamp')

        # Extract latest categoryid and availability per item
        if not filtered_props.empty:
            for _, row in filtered_props.iterrows():
                itemid = int(row['itemid'])
                prop = str(row['property'])
                val = row['value']

                if pd.isna(val):
                    continue

                if prop == 'categoryid':
                    try:
                        cat_id = int(float(val))
                        self._category_map[itemid] = cat_id
                    except (ValueError, TypeError):
                        pass
                elif prop == 'available':
                    try:
                        avail = int(float(val))
                        self._availability_map[itemid] = avail
                    except (ValueError, TypeError):
                        pass

    def _get_parent_categories(self, category_id: int) -> List[int]:
        """Recursively retrieve all parent categories."""
        parents = []
        curr = category_id
        visited = set()
        while curr in self._cat_parent_map and curr not in visited:
            visited.add(curr)
            parent = self._cat_parent_map[curr]
            parents.append(parent)
            curr = parent
        return parents

    def _build_feature_vector(
        self,
        itemid: int,
        cat_to_idx: Dict[int, int],
        n_categories: int
    ) -> np.ndarray:
        """
        Build a feature vector for an item.
        
        Args:
            itemid: Original item ID
            cat_to_idx: Mapping from category ID to index
            n_categories: Total number of categories
            
        Returns:
            Feature vector as numpy array
        """
        features = np.zeros(n_categories + 1, dtype=np.float32)  # +1 for available flag
        
        # Get category
        if itemid in self._category_map:
            cat_id = self._category_map[itemid]
            if cat_id in cat_to_idx:
                features[cat_to_idx[cat_id]] = 1.0
                
                # Add parent categories
                parents = self._get_parent_categories(cat_id)
                for parent in parents:
                    if parent in cat_to_idx:
                        features[cat_to_idx[parent]] = 1.0
        
        # Get availability
        if itemid in self._availability_map:
            features[-1] = float(self._availability_map[itemid])
        
        return features
    
    def train(
        self,
        item_props_df: pd.DataFrame,
        cat_tree_df: pd.DataFrame,
        train_cutoff_ts: Optional[int] = None,
        item_mapping: Optional[pd.DataFrame] = None
    ) -> None:
        """
        Train the content-based model.
        
        Args:
            item_props_df: DataFrame with item property history
            cat_tree_df: DataFrame with category tree
            train_cutoff_ts: Timestamp cutoff for evaluation (use only data before this)
            item_mapping: DataFrame mapping original itemid to encoded item_idx
        """
        if train_cutoff_ts is None:
            train_cutoff_ts = float('inf')
        if item_mapping is None:
            item_mapping = pd.DataFrame({
                'original_id': item_props_df['itemid'].unique(),
                'encoded_id': range(item_props_df['itemid'].nunique())
            })
        # Build item features
        self._build_item_features(item_props_df, cat_tree_df, train_cutoff_ts)
        
        # Build feature matrix for all items
        n_items = len(item_mapping)
        self.n_items = n_items
        features_matrix = np.zeros((n_items, max(1, self._n_categories) + 1), dtype=np.float32)
        
        # Build features for each item
        for _, row in item_mapping.iterrows():
            itemid = int(row['original_id'])
            item_idx = int(row['encoded_id'])
            if 0 <= item_idx < n_items:
                features_matrix[item_idx] = self._build_feature_vector(
                    itemid,
                    self._cat_to_idx,
                    self._n_categories
                )
        
        self.item_features = features_matrix
        
        # Compute cosine similarity matrix
        self._compute_similarity()
        
        # Track available items
        self.available_items = set()
        for item_idx in range(n_items):
            if features_matrix[item_idx, -1] == 1.0:  # available flag
                self.available_items.add(item_idx)

        # Persist artifact per contract
        self.save("saved_models/content.pt")

    def _compute_similarity(self) -> None:
        """Compute cosine similarity matrix."""
        if self.item_features is None:
            return
        
        # Normalize features
        norms = np.linalg.norm(self.item_features, axis=1, keepdims=True)
        norms[norms == 0] = 1  # Avoid division by zero
        normalized = self.item_features / norms
        
        # Compute cosine similarity
        self.similarity_matrix = np.dot(normalized, normalized.T)
        
        # Handle NaN values
        self.similarity_matrix = np.nan_to_num(self.similarity_matrix, nan=0.0)
    
    def recommend(
        self,
        item_idx: int,
        k: int,
        available_items: Optional[Set[int]] = None
    ) -> List[int]:
        """
        Get top-k similar items for a given item.
        
        Args:
            item_idx: Encoded item index
            k: Number of recommendations
            available_items: Set of available item indices (optional)
            
        Returns:
            List of top-k similar item indices
        """
        if self.similarity_matrix is None:
            return []
        
        if item_idx < 0 or item_idx >= self.n_items:
            return []
        
        # Get similarity scores for this item
        scores = self.similarity_matrix[item_idx].copy()
        scores[item_idx] = -np.inf  # never recommend the item itself
        
        # Filter by available items if provided
        if available_items is not None:
            for i in range(self.n_items):
                if i not in available_items:
                    scores[i] = -np.inf
        
        # Get top-k indices
        valid_indices = [i for i in range(self.n_items) if scores[i] > -np.inf]
        if not valid_indices:
            return []
            
        # Sort valid indices by score descending
        valid_indices.sort(key=lambda idx: scores[idx], reverse=True)
        
        return valid_indices[:k]
    
    def save(self, path: str) -> None:
        """Save model artifact."""
        artifact = {
            'n_items': self.n_items,
            'embedding_dim': self.embedding_dim,
            'item_features': self.item_features,
            'similarity_matrix': self.similarity_matrix,
            'item_categories': self.item_categories,
            'available_items': self.available_items,
            '_all_categories': self._all_categories,
            '_cat_to_idx': self._cat_to_idx,
            '_n_categories': self._n_categories,
            '_category_map': self._category_map,
            '_availability_map': self._availability_map,
            '_cat_parent_map': self._cat_parent_map,
        }
        
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        
        with open(path, 'wb') as f:
            pickle.dump(artifact, f)
    
    @classmethod
    def load(cls, path: str) -> 'ContentBasedModel':
        """Load model artifact."""
        with open(path, 'rb') as f:
            artifact = pickle.load(f)
        
        model = cls(
            n_items=artifact['n_items'],
            embedding_dim=artifact['embedding_dim']
        )
        
        model.item_features = artifact['item_features']
        model.similarity_matrix = artifact['similarity_matrix']
        model.item_categories = artifact['item_categories']
        model.available_items = artifact['available_items']
        model._all_categories = artifact['_all_categories']
        model._cat_to_idx = artifact['_cat_to_idx']
        model._n_categories = artifact['_n_categories']
        model._category_map = artifact['_category_map']
        model._availability_map = artifact['_availability_map']
        model._cat_parent_map = artifact['_cat_parent_map']
        
        return model


def train_content_model(
    item_props_df: pd.DataFrame,
    cat_tree_df: pd.DataFrame,
    train_cutoff_ts: int,
    item_mapping: pd.DataFrame,
    save_path: str = "saved_models/content.pt"
) -> ContentBasedModel:
    """
    Train and save a content-based model.
    
    Args:
        item_props_df: DataFrame with item property history
        cat_tree_df: DataFrame with category tree
        train_cutoff_ts: Timestamp cutoff for evaluation
        item_mapping: DataFrame mapping original itemid to encoded item_idx
        save_path: Path to save the model artifact
        
    Returns:
        Trained ContentBasedModel instance
    """
    n_items = len(item_mapping)
    model = ContentBasedModel(n_items=n_items)
    model.train(item_props_df, cat_tree_df, train_cutoff_ts, item_mapping)
    model.save(save_path)
    return model
