"""
Evaluation metrics for recommendation systems.

All metrics are implemented with pure NumPy, no external dependencies.
Default k=10 for all metrics.
"""

import numpy as np
from typing import List, Set


def precision_at_k(recommended: List[int], relevant: Set[int], k: int = 10) -> float:
    """
    Compute Precision@K.
    
    Precision@K = |relevant ∩ recommended[:K]| / K
    
    Args:
        recommended: List of recommended item IDs in rank order
        relevant: Set of relevant (ground truth) item IDs
        k: Number of top recommendations to consider
        
    Returns:
        Precision@K score between 0 and 1
        
    Examples:
        >>> # Hand-worked example 1: Perfect recommendation
        >>> recommended = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
        >>> relevant = {1, 2, 3, 4, 5}
        >>> precision_at_k(recommended, relevant, k=10)
        0.5
        
        >>> # Hand-worked example 2: No relevant items
        >>> recommended = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
        >>> relevant = set()
        >>> precision_at_k(recommended, relevant, k=10)
        0.0
        
        >>> # Hand-worked example 3: Partial overlap
        >>> recommended = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
        >>> relevant = {3, 6, 9}
        >>> precision_at_k(recommended, relevant, k=10)
        0.3
        
        >>> # Hand-worked example 4: k smaller than list length
        >>> recommended = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
        >>> relevant = {1, 3, 5, 7, 9}
        >>> precision_at_k(recommended, relevant, k=5)
        0.6
    """
    if k <= 0:
        return 0.0
    
    # Take top-k recommendations
    top_k = recommended[:k]
    
    # Count relevant items in top-k
    hits = len(set(top_k) & relevant)
    
    return hits / k


def recall_at_k(recommended: List[int], relevant: Set[int], k: int = 10) -> float:
    """
    Compute Recall@K.
    
    Recall@K = |relevant ∩ recommended[:K]| / |relevant|
    
    Args:
        recommended: List of recommended item IDs in rank order
        relevant: Set of relevant (ground truth) item IDs
        k: Number of top recommendations to consider
        
    Returns:
        Recall@K score between 0 and 1
        
    Examples:
        >>> # Hand-worked example 1: Perfect recall
        >>> recommended = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
        >>> relevant = {1, 2, 3}
        >>> recall_at_k(recommended, relevant, k=10)
        1.0
        
        >>> # Hand-worked example 2: No relevant items found
        >>> recommended = [11, 12, 13, 14, 15, 16, 17, 18, 19, 20]
        >>> relevant = {1, 2, 3}
        >>> recall_at_k(recommended, relevant, k=10)
        0.0
        
        >>> # Hand-worked example 3: Partial recall
        >>> recommended = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
        >>> relevant = {3, 6, 9, 12, 15}
        >>> recall_at_k(recommended, relevant, k=10)
        0.6
        
        >>> # Hand-worked example 4: Empty relevant set
        >>> recommended = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
        >>> relevant = set()
        >>> recall_at_k(recommended, relevant, k=10)
        0.0
    """
    if k <= 0:
        return 0.0
    
    # Handle empty relevant set
    if len(relevant) == 0:
        return 0.0
    
    # Take top-k recommendations
    top_k = recommended[:k]
    
    # Count relevant items in top-k
    hits = len(set(top_k) & relevant)
    
    return hits / len(relevant)


def ndcg_at_k(recommended: List[int], relevant: Set[int], k: int = 10) -> float:
    """
    Compute NDCG@K (Normalized Discounted Cumulative Gain).
    
    NDCG@K = DCG@K / IDCG@K
    
    Where DCG@K = sum_{i=1}^{K} (2^{rel_i} - 1) / log2(i + 1)
    For binary relevance: rel_i = 1 if item in relevant, else 0
    IDCG@K = DCG@K with perfect ranking
    
    Args:
        recommended: List of recommended item IDs in rank order
        relevant: Set of relevant (ground truth) item IDs
        k: Number of top recommendations to consider
        
    Returns:
        NDCG@K score between 0 and 1
        
    Examples:
        >>> # Hand-worked example 1: Perfect ranking
        >>> recommended = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
        >>> relevant = {1, 2, 3}
        >>> ndcg_at_k(recommended, relevant, k=10)
        1.0
        
        >>> # Hand-worked example 2: Worst ranking
        >>> recommended = [10, 9, 8, 7, 6, 5, 4, 3, 2, 1]
        >>> relevant = {1, 2, 3}
        >>> round(ndcg_at_k(recommended, relevant, k=10), 4)
        0.425
        
        >>> # Hand-worked example 3: Partial relevance
        >>> recommended = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
        >>> relevant = {3, 6, 9}
        >>> round(ndcg_at_k(recommended, relevant, k=10), 4)
        0.5431
        
        >>> # Hand-worked example 4: Empty relevant set
        >>> recommended = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
        >>> relevant = set()
        >>> ndcg_at_k(recommended, relevant, k=10)
        0.0
    """
    if k <= 0:
        return 0.0
    
    # Handle empty relevant set
    if len(relevant) == 0:
        return 0.0
    
    # Take top-k recommendations
    top_k = recommended[:k]
    
    # Compute DCG@K
    dcg = 0.0
    for i, item in enumerate(top_k):
        if item in relevant:
            # Binary relevance: rel = 1
            dcg += 1.0 / np.log2(i + 2)  # i+2 because log2(1) = 0
    
    # Compute IDCG@K (ideal DCG)
    # Best case: all relevant items are ranked first
    num_relevant = min(len(relevant), k)
    idcg = 0.0
    for i in range(num_relevant):
        idcg += 1.0 / np.log2(i + 2)
    
    # Avoid division by zero
    if idcg == 0:
        return 0.0

    return float(dcg / idcg)


def map_at_k(recommended: List[int], relevant: Set[int], k: int = 10) -> float:
    """
    Compute MAP@K (Mean Average Precision).
    
    MAP@K = (1/|relevant|) * sum_{i=1}^{K} P(i) * rel(i)
    
    Where P(i) = precision at position i, rel(i) = 1 if item i is relevant
    
    Args:
        recommended: List of recommended item IDs in rank order
        relevant: Set of relevant (ground truth) item IDs
        k: Number of top recommendations to consider
        
    Returns:
        MAP@K score between 0 and 1
        
    Examples:
        >>> # Hand-worked example 1: Perfect ranking
        >>> recommended = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
        >>> relevant = {1, 2, 3}
        >>> map_at_k(recommended, relevant, k=10)
        1.0
        
        >>> # Hand-worked example 2: Partial hits
        >>> recommended = [1, 3, 5, 7, 9, 2, 4, 6, 8, 10]
        >>> relevant = {1, 2, 3}
        >>> map_at_k(recommended, relevant, k=10)
        0.8333333333333334
        
        >>> # Hand-worked example 3: No hits
        >>> recommended = [11, 12, 13, 14, 15, 16, 17, 18, 19, 20]
        >>> relevant = {1, 2, 3}
        >>> map_at_k(recommended, relevant, k=10)
        0.0
        
        >>> # Hand-worked example 4: Empty relevant set
        >>> recommended = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
        >>> relevant = set()
        >>> map_at_k(recommended, relevant, k=10)
        0.0
    """
    if k <= 0:
        return 0.0
    
    # Handle empty relevant set
    if len(relevant) == 0:
        return 0.0
    
    # Take top-k recommendations
    top_k = recommended[:k]
    
    # Compute precision at each position where we get a hit
    precision_sum = 0.0
    num_hits = 0
    
    for i, item in enumerate(top_k):
        if item in relevant:
            num_hits += 1
            precision_sum += num_hits / (i + 1)
    
    # Average precision
    avg_precision = precision_sum / len(relevant)
    
    return avg_precision


def hit_rate_at_k(recommended: List[int], relevant: Set[int], k: int = 10) -> float:
    """
    Compute Hit Rate@K.
    
    Hit Rate@K = 1 if any relevant item is in recommended[:K], else 0
    
    This is equivalent to checking if the intersection is non-empty.
    
    Args:
        recommended: List of recommended item IDs in rank order
        relevant: Set of relevant (ground truth) item IDs
        k: Number of top recommendations to consider
        
    Returns:
        Hit Rate@K score (0.0 or 1.0)
        
    Examples:
        >>> # Hand-worked example 1: At least one hit
        >>> recommended = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
        >>> relevant = {5, 15, 25}
        >>> hit_rate_at_k(recommended, relevant, k=10)
        1.0
        
        >>> # Hand-worked example 2: No hits
        >>> recommended = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
        >>> relevant = {15, 25, 35}
        >>> hit_rate_at_k(recommended, relevant, k=10)
        0.0
        
        >>> # Hand-worked example 3: Empty relevant set
        >>> recommended = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
        >>> relevant = set()
        >>> hit_rate_at_k(recommended, relevant, k=10)
        0.0
        
        >>> # Hand-worked example 4: k smaller than list
        >>> recommended = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
        >>> relevant = {15}
        >>> hit_rate_at_k(recommended, relevant, k=5)
        0.0
    """
    if k <= 0:
        return 0.0
    
    # Take top-k recommendations
    top_k = recommended[:k]
    
    # Check if any relevant item is in top-k
    has_hit = len(set(top_k) & relevant) > 0
    
    return 1.0 if has_hit else 0.0
