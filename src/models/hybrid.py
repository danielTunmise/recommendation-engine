import os
import pickle
from typing import Dict, List, Optional, Set

import numpy as np

from src.evaluation.metrics import ndcg_at_k


class HybridModel:
    """
    Hybrid model that fuses scores from multiple base models.

    Args:
        models_dict: Dictionary of base models with keys 'pop', 'mf', 'ncf', 'content'
        weights: Optional dictionary of weights for each model.
                 If None, equal weights are used.
    """

    def __init__(self, models_dict: Dict[str, object],
                 weights: Optional[Dict[str, float]] = None):
        self.models = models_dict
        self.model_names = list(models_dict.keys())

        if weights is None:
            self.weights = {name: 1.0 / len(self.model_names)
                            for name in self.model_names}
        else:
            self.weights = weights

    def _get_model_scores(self, model, user_idx, item_indices):
        """Get scores from a single model for given user and items."""
        scores = np.zeros(len(item_indices))
        item_set = set(int(i) for i in item_indices)
        for i, item_idx in enumerate(item_indices):
            try:
                if hasattr(model, '__call__'):
                    scores[i] = float(model(user_idx, item_idx))
                elif hasattr(model, 'predict'):
                    scores[i] = float(model.predict(user_idx, item_idx))
                elif hasattr(model, 'recommend'):
                    recs = model.recommend(
                        user_idx, len(item_indices), item_set
                    )
                    score_map = {
                        int(r['item_idx']): float(r['score']) for r in recs
                    }
                    scores[i] = score_map.get(int(item_idx), 0.0)
                else:
                    scores[i] = 0.0
            except Exception:
                scores[i] = 0.0
        return scores

    def _normalize_scores(self, scores: np.ndarray) -> np.ndarray:
        """
        Normalize scores to [0, 1] range.

        Args:
            scores: Array of raw scores

        Returns:
            Normalized scores
        """
        if len(scores) == 0:
            return scores
        min_score = np.min(scores)
        max_score = np.max(scores)
        if max_score == min_score:
            return np.ones_like(scores)
        return (scores - min_score) / (max_score - min_score)

    def recommend(self, user_idx: int, item_indices: np.ndarray,
                  k: int, available_items: Set[int]) -> List[dict]:
        """
        Generate recommendations for a user.

        Args:
            user_idx: User index
            item_indices: Array of candidate item indices to consider
            k: Number of recommendations to return
            available_items: Set of available item indices

        Returns:
            List of dictionaries with 'item_idx' and 'score' keys
        """
        if k <= 0:
            return []

        available_item_indices = np.array(
            [i for i in item_indices if i in available_items]
        )
        if len(available_item_indices) == 0:
            return []

        model_scores = {}

        for name in self.model_names:
            if name not in self.models:
                continue
            model = self.models[name]

            if name == 'content':
                # Content model is item-item similarity. Use the first
                # available item as reference to derive item scores.
                ref_item = int(available_item_indices[0])
                if hasattr(model, 'recommend'):
                    recs = model.recommend(
                        ref_item,
                        len(available_item_indices),
                        set(available_item_indices)
                    )
                    score_map = {
                        int(r['item_idx']): float(r['score']) for r in recs
                    }
                    scores = np.array([
                        score_map.get(int(i), 0.0)
                        for i in available_item_indices
                    ])
                else:
                    scores = np.ones(len(available_item_indices)) * 0.5
            else:
                scores = self._get_model_scores(
                    model, user_idx, available_item_indices
                )

            model_scores[name] = scores

        fused_scores = np.zeros(len(available_item_indices))
        for name in self.model_names:
            if name in model_scores:
                normalized = self._normalize_scores(model_scores[name])
                fused_scores += self.weights.get(name, 0.0) * normalized

        if len(fused_scores) == 0:
            return []

        top_k_indices = np.argsort(fused_scores)[::-1][:k]

        recommendations = []
        for idx in top_k_indices:
            item_idx = available_item_indices[idx]
            recommendations.append({
                'item_idx': int(item_idx),
                'score': float(fused_scores[idx])
            })

        return recommendations

    def save(self, path: str) -> None:
        """
        Save the hybrid model weights to disk.

        Args:
            path: Path to save the model
        """
        dir_name = os.path.dirname(path)
        if dir_name:
            os.makedirs(dir_name, exist_ok=True)
        with open(path, 'wb') as f:
            pickle.dump({
                'weights': self.weights,
                'model_names': self.model_names
            }, f)

    @classmethod
    def load(cls, path: str, models_dict: Dict[str, object]) -> 'HybridModel':
        """
        Load a hybrid model from disk.

        Args:
            path: Path to load the model from
            models_dict: Dictionary of base models

        Returns:
            Loaded HybridModel instance
        """
        with open(path, 'rb') as f:
            data = pickle.load(f)
        return cls(models_dict, data['weights'])


def tune_hybrid_weights(models_dict: Dict[str, object], val_loader,
                        available_items: Set[int],
                        weight_grid: Optional[List[Dict[str, float]]] = None,
                        k: int = 10,
                        save_path: str = 'saved_models/hybrid.pt') -> Dict[str, float]:
    """
    Tune hybrid model weights using grid search on validation set.

    Args:
        models_dict: Dictionary of base models
        val_loader: Validation data loader yielding (user_idx, item_idx, label) tuples
        available_items: Set of available item indices
        weight_grid: Optional grid of weight combinations to try
        k: Value of k for NDCG@10 evaluation
        save_path: Path to save the best hybrid model artifact

    Returns:
        Best weight dictionary
    """
    if weight_grid is None:
        weight_grid = [
            {'pop': 0.25, 'mf': 0.25, 'ncf': 0.25, 'content': 0.25},
            {'pop': 0.1, 'mf': 0.4, 'ncf': 0.3, 'content': 0.2},
            {'pop': 0.1, 'mf': 0.3, 'ncf': 0.4, 'content': 0.2},
            {'pop': 0.4, 'mf': 0.2, 'ncf': 0.2, 'content': 0.2},
            {'pop': 0.2, 'mf': 0.2, 'ncf': 0.2, 'content': 0.4},
            {'pop': 0.05, 'mf': 0.45, 'ncf': 0.45, 'content': 0.05},
            {'pop': 0.15, 'mf': 0.35, 'ncf': 0.35, 'content': 0.15},
        ]

    best_weights = weight_grid[0]
    best_ndcg = -1.0

    # Collect validation data
    val_data = []
    for batch in val_loader:
        user_idx, item_idx, label = batch
        val_data.append((
            int(user_idx.item()),
            int(item_idx.item()),
            int(label.item())
        ))

    # Group by user for evaluation
    user_items = {}
    for user_idx, item_idx, label in val_data:
        if user_idx not in user_items:
            user_items[user_idx] = {'items': [], 'labels': []}
        user_items[user_idx]['items'].append(item_idx)
        user_items[user_idx]['labels'].append(label)

    all_item_indices = np.array(list(available_items))

    for weights in weight_grid:
        hybrid = HybridModel(models_dict, weights)

        total_ndcg = 0.0
        num_users = 0

        for user_idx, data in user_items.items():
            items = np.array(data['items'])
            labels = np.array(data['labels'])

            recommendations = hybrid.recommend(
                user_idx, all_item_indices, k, available_items
            )

            if len(recommendations) == 0:
                continue

            rec_items = [r['item_idx'] for r in recommendations]
            relevant = set(items[labels == 1])

            if len(relevant) == 0:
                continue

            ndcg = ndcg_at_k(rec_items, relevant, k)
            total_ndcg += ndcg
            num_users += 1

        if num_users > 0:
            avg_ndcg = total_ndcg / num_users
            if avg_ndcg > best_ndcg:
                best_ndcg = avg_ndcg
                best_weights = weights.copy()

    # Save the best hybrid model artifact
    best_model = HybridModel(models_dict, best_weights)
    dir_name = os.path.dirname(save_path)
    if dir_name:
        os.makedirs(dir_name, exist_ok=True)
    best_model.save(save_path)

    return best_weights


def save_hybrid_artifact(model: HybridModel, path: str) -> None:
    """
    Save hybrid model artifact to the specified path.

    Args:
        model: HybridModel instance to save
        path: Path to save the model
    """
    model.save(path)
