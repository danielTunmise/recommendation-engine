"""
Unit tests for evaluation metrics.

Tests run without display - no GUI or window operations.
"""

import unittest
import numpy as np
from src.evaluation.metrics import (
    precision_at_k,
    recall_at_k,
    ndcg_at_k,
    map_at_k,
    hit_rate_at_k
)


class TestPrecisionAtK(unittest.TestCase):
    """Test cases for precision_at_k function."""
    
    def test_perfect_precision(self):
        """Test when all top-k recommendations are relevant."""
        recommended = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
        relevant = {1, 2, 3, 4, 5}
        result = precision_at_k(recommended, relevant, k=10)
        self.assertEqual(result, 0.5)
    
    def test_zero_precision(self):
        """Test when no recommendations are relevant."""
        recommended = [11, 12, 13, 14, 15, 16, 17, 18, 19, 20]
        relevant = {1, 2, 3}
        result = precision_at_k(recommended, relevant, k=10)
        self.assertEqual(result, 0.0)
    
    def test_partial_precision(self):
        """Test with partial overlap."""
        recommended = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
        relevant = {3, 6, 9}
        result = precision_at_k(recommended, relevant, k=10)
        self.assertEqual(result, 0.3)
    
    def test_k_smaller_than_list(self):
        """Test with k smaller than recommendation list length."""
        recommended = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
        relevant = {1, 3, 5, 7, 9}
        result = precision_at_k(recommended, relevant, k=5)
        self.assertEqual(result, 1.0)
    
    def test_empty_relevant_set(self):
        """Test with empty relevant set."""
        recommended = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
        relevant = set()
        result = precision_at_k(recommended, relevant, k=10)
        self.assertEqual(result, 0.0)
    
    def test_empty_recommended_list(self):
        """Test with empty recommended list."""
        recommended = []
        relevant = {1, 2, 3}
        result = precision_at_k(recommended, relevant, k=10)
        self.assertEqual(result, 0.0)
    
    def test_k_larger_than_list(self):
        """Test with k larger than recommendation list length."""
        recommended = [1, 2, 3]
        relevant = {1, 2}
        result = precision_at_k(recommended, relevant, k=10)
        self.assertEqual(result, 2/3)
    
    def test_k_zero(self):
        """Test with k=0."""
        recommended = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
        relevant = {1, 2, 3}
        result = precision_at_k(recommended, relevant, k=0)
        self.assertEqual(result, 0.0)
    
    def test_default_k(self):
        """Test with default k=10."""
        recommended = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
        relevant = {1, 2, 3, 4, 5}
        result = precision_at_k(recommended, relevant)
        self.assertEqual(result, 0.5)


class TestRecallAtK(unittest.TestCase):
    """Test cases for recall_at_k function."""
    
    def test_perfect_recall(self):
        """Test when all relevant items are in top-k."""
        recommended = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
        relevant = {1, 2, 3}
        result = recall_at_k(recommended, relevant, k=10)
        self.assertEqual(result, 1.0)
    
    def test_zero_recall(self):
        """Test when no relevant items are in top-k."""
        recommended = [11, 12, 13, 14, 15, 16, 17, 18, 19, 20]
        relevant = {1, 2, 3}
        result = recall_at_k(recommended, relevant, k=10)
        self.assertEqual(result, 0.0)
    
    def test_partial_recall(self):
        """Test with partial recall."""
        recommended = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
        relevant = {3, 6, 9, 12, 15}
        result = recall_at_k(recommended, relevant, k=10)
        self.assertEqual(result, 0.6)
    
    def test_empty_relevant_set(self):
        """Test with empty relevant set."""
        recommended = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
        relevant = set()
        result = recall_at_k(recommended, relevant, k=10)
        self.assertEqual(result, 0.0)
    
    def test_more_relevant_than_k(self):
        """Test when more relevant items than k."""
        recommended = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
        relevant = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12}
        result = recall_at_k(recommended, relevant, k=10)
        self.assertEqual(result, 10/12)
    
    def test_k_zero(self):
        """Test with k=0."""
        recommended = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
        relevant = {1, 2, 3}
        result = recall_at_k(recommended, relevant, k=0)
        self.assertEqual(result, 0.0)


class TestNDCGAtK(unittest.TestCase):
    """Test cases for ndcg_at_k function."""
    
    def test_perfect_ndcg(self):
        """Test when relevant items are ranked first."""
        recommended = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
        relevant = {1, 2, 3}
        result = ndcg_at_k(recommended, relevant, k=10)
        self.assertEqual(result, 1.0)
    
    def test_worst_ranking(self):
        """Test when relevant items are ranked last."""
        recommended = [10, 9, 8, 7, 6, 5, 4, 3, 2, 1]
        relevant = {1, 2, 3}
        result = ndcg_at_k(recommended, relevant, k=10)
        expected_dcg = 1/np.log2(8) + 1/np.log2(9) + 1/np.log2(10)
        expected_idcg = 1/np.log2(2) + 1/np.log2(3) + 1/np.log2(4)
        expected = expected_dcg / expected_idcg
        self.assertAlmostEqual(result, expected, places=6)
    
    def test_partial_ndcg(self):
        """Test with partial relevance."""
        recommended = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
        relevant = {3, 6, 9}
        result = ndcg_at_k(recommended, relevant, k=10)
        expected_dcg = 1/np.log2(4) + 1/np.log2(7) + 1/np.log2(10)
        expected_idcg = 1/np.log2(2) + 1/np.log2(3) + 1/np.log2(4)
        expected = expected_dcg / expected_idcg
        self.assertAlmostEqual(result, expected, places=6)
    
    def test_empty_relevant_set(self):
        """Test with empty relevant set."""
        recommended = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
        relevant = set()
        result = ndcg_at_k(recommended, relevant, k=10)
        self.assertEqual(result, 0.0)
    
    def test_k_zero(self):
        """Test with k=0."""
        recommended = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
        relevant = {1, 2, 3}
        result = ndcg_at_k(recommended, relevant, k=0)
        self.assertEqual(result, 0.0)
    
    def test_single_relevant_item(self):
        """Test with single relevant item."""
        recommended = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
        relevant = {5}
        result = ndcg_at_k(recommended, relevant, k=10)
        expected = (1/np.log2(6)) / (1/np.log2(2))
        self.assertAlmostEqual(result, expected, places=6)


class TestMAPAtK(unittest.TestCase):
    """Test cases for map_at_k function."""
    
    def test_perfect_map(self):
        """Test when all relevant items are ranked first."""
        recommended = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
        relevant = {1, 2, 3}
        result = map_at_k(recommended, relevant, k=10)
        self.assertEqual(result, 1.0)
    
    def test_partial_map(self):
        """Test with partial hits."""
        recommended = [1, 3, 5, 7, 9, 2, 4, 6, 8, 10]
        relevant = {1, 2, 3}
        result = map_at_k(recommended, relevant, k=10)
        expected = (1 + 1 + 0.5) / 3
        self.assertAlmostEqual(result, expected, places=6)
    
    def test_zero_map(self):
        """Test when no relevant items are in top-k."""
        recommended = [11, 12, 13, 14, 15, 16, 17, 18, 19, 20]
        relevant = {1, 2, 3}
        result = map_at_k(recommended, relevant, k=10)
        self.assertEqual(result, 0.0)
    
    def test_empty_relevant_set(self):
        """Test with empty relevant set."""
        recommended = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
        relevant = set()
        result = map_at_k(recommended, relevant, k=10)
        self.assertEqual(result, 0.0)
    
    def test_k_zero(self):
        """Test with k=0."""
        recommended = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
        relevant = {1, 2, 3}
        result = map_at_k(recommended, relevant, k=0)
        self.assertEqual(result, 0.0)
    
    def test_spaced_hits(self):
        """Test with hits at various positions."""
        recommended = [1, 5, 10, 2, 7, 3, 8, 11, 4, 6]
        relevant = {1, 2, 3}
        result = map_at_k(recommended, relevant, k=10)
        expected = (1 + 0.5 + 0.5) / 3
        self.assertAlmostEqual(result, expected, places=6)


class TestHitRateAtK(unittest.TestCase):
    """Test cases for hit_rate_at_k function."""
    
    def test_hit_rate_one(self):
        """Test when at least one relevant item is in top-k."""
        recommended = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
        relevant = {5, 15, 25}
        result = hit_rate_at_k(recommended, relevant, k=10)
        self.assertEqual(result, 1.0)
    
    def test_hit_rate_zero(self):
        """Test when no relevant items are in top-k."""
        recommended = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
        relevant = {15, 25, 35}
        result = hit_rate_at_k(recommended, relevant, k=10)
        self.assertEqual(result, 0.0)
    
    def test_empty_relevant_set(self):
        """Test with empty relevant set."""
        recommended = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
        relevant = set()
        result = hit_rate_at_k(recommended, relevant, k=10)
        self.assertEqual(result, 0.0)
    
    def Test_k_zero(self):
        """Test with k=0."""
        recommended = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
        relevant = {1, 2, 3}
        result = hit_rate_at_k(recommended, relevant, k=0)
        self.assertEqual(result, 0.0)
    
    def test_k_smaller_than_hit(self):
        """Test with k smaller than position of hit."""
        recommended = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
        relevant = {15}
        result = hit_rate_at_k(recommended, relevant, k=5)
        self.assertEqual(result, 0.0)
    
    def test_hit_at_boundary(self):
        """Test hit at exact k position."""
        recommended = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
        relevant = {10}
        result = hit_rate_at_k(recommended, relevant, k=10)
        self.assertEqual(result, 1.0)
    
    def test_hit_beyond_k(self):
        """Test hit beyond k position."""
        recommended = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
        relevant = {11}
        result = hit_rate_at_k(recommended, relevant, k=10)
        self.assertEqual(result, 0.0)


class TestMetricsConsistency(unittest.TestCase):
    """Test consistency between different metrics."""
    
    def test_perfect_ranking_all_metrics(self):
        """Test that ranking gives expected values for all metrics."""
        recommended = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
        relevant = {1, 2, 3}
        
        self.assertEqual(precision_at_k(recommended, relevant), 0.3)
        self.assertEqual(recall_at_k(recommended, relevant), 1.0)
        self.assertEqual(ndcg_at_k(recommended, relevant), 1.0)
        self.assertEqual(map_at_k(recommended, relevant), 1.0)
        self.assertEqual(hit_rate_at_k(recommended, relevant), 1.0)
    
    def test_no_overlap_all_metrics(self):
        """Test that no overlap gives 0.0 for all metrics."""
        recommended = [11, 12, 13, 14, 15, 16, 17, 18, 19, 20]
        relevant = {1, 2, 3}
        
        self.assertEqual(precision_at_k(recommended, relevant), 0.0)
        self.assertEqual(recall_at_k(recommended, relevant), 0.0)
        self.assertEqual(ndcg_idcg_zero = ndcg_at_k(recommended, relevant), 0.0)
        self.assertEqual(map_at_k(recommended, relevant), 0.0)
        self.assertEqual(hit_rate_at_k(recommended, relevant), 0.0)


if __name__ == '__main__':
    unittest.main()
