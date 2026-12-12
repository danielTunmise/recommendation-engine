"""Unit tests for src.evaluation.metrics."""

import unittest

import numpy as np

from src.evaluation.metrics import (
    hit_rate_at_k,
    map_at_k,
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
)


class TestMetricsModule(unittest.TestCase):
    """Hand-worked test cases for the ranking metrics."""

    def test_precision_at_k(self):
        recommended = [1, 2, 3, 4, 5]
        relevant = {2, 4, 6}
        self.assertAlmostEqual(precision_at_k(recommended, relevant, k=3), 1.0 / 3.0)
        self.assertAlmostEqual(precision_at_k(recommended, relevant, k=5), 2.0 / 5.0)
        self.assertEqual(precision_at_k([], relevant, k=10), 0.0)
        self.assertEqual(precision_at_k(recommended, set(), k=10), 0.0)
        self.assertEqual(precision_at_k(recommended, relevant, k=0), 0.0)
        # fewer recommendations than k
        self.assertAlmostEqual(precision_at_k([1, 2], {2}, k=10), 0.5)

    def test_recall_at_k(self):
        recommended = [1, 2, 3, 4, 5]
        relevant = {2, 4, 6}
        self.assertAlmostEqual(recall_at_k(recommended, relevant, k=4), 2.0 / 3.0)
        self.assertAlmostEqual(recall_at_k(recommended, relevant, k=10), 2.0 / 3.0)
        self.assertEqual(recall_at_k(recommended, set(), k=10), 0.0)
        self.assertEqual(recall_at_k([], relevant, k=10), 0.0)

    def test_ndcg_at_k(self):
        recommended = [1, 2, 3]
        relevant = {2}
        expected = 1.0 / np.log2(3)
        self.assertAlmostEqual(ndcg_at_k(recommended, relevant, k=3), expected)
        # perfect ranking gives NDCG 1.0
        self.assertAlmostEqual(ndcg_at_k([2, 1, 3], relevant, k=3), 1.0)
        self.assertEqual(ndcg_at_k(recommended, set(), k=10), 0.0)
        self.assertEqual(ndcg_at_k([], relevant, k=10), 0.0)

    def test_map_at_k(self):
        recommended = [1, 2, 3, 4]
        relevant = {2, 4}
        self.assertAlmostEqual(map_at_k(recommended, relevant, k=4), 0.5)
        # single relevant item at first position
        self.assertAlmostEqual(map_at_k([2, 1, 3], {2}, k=3), 1.0)
        self.assertEqual(map_at_k(recommended, set(), k=10), 0.0)
        self.assertEqual(map_at_k([], relevant, k=10), 0.0)

    def test_hit_rate_at_k(self):
        recommended = [1, 2, 3]
        relevant = {2}
        self.assertEqual(hit_rate_at_k(recommended, relevant, k=3), 1.0)
        self.assertEqual(hit_rate_at_k(recommended, {4, 5}, k=3), 0.0)
        self.assertEqual(hit_rate_at_k([], relevant, k=3), 0.0)
        self.assertEqual(hit_rate_at_k(recommended, set(), k=3), 0.0)


if __name__ == "__main__":
    unittest.main()

