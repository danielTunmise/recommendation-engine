"""
Unit tests for ColdStartHandler module.
"""

import unittest
from unittest.mock import MagicMock
from typing import List, Set, Optional

from src.models.cold_start import ColdStartHandler, create_cold_start_handler


class TestColdStartHandler(unittest.TestCase):
    """Test cases for ColdStartHandler class."""
    
    def setUp(self):
        """Set up mock models for testing."""
        self.mock_popularity = MagicMock()
        self.mock_content = MagicMock()
        self.handler = ColdStartHandler(
            popularity_model=self.mock_popularity,
            content_model=self.mock_content
        )
    
    def test_init(self):
        """Test ColdStartHandler initialization."""
        self.assertEqual(self.handler.popularity_model, self.mock_popularity)
        self.assertEqual(self.handler.content_model, self.mock_content)
    
    def test_recommend_for_new_user_basic(self):
        """Test basic recommendation for new user (falls back to popularity)."""
        expected_items = [10, 20, 30, 40, 50]
        self.mock_popularity.recommend.return_value = expected_items
        
        result = self.handler.recommend_for_new_user(k=5)
        
        self.mock_popularity.recommend.assert_called_once_with(
            user_idx=0, k=5, available_items=None
        )
        self.assertEqual(result, expected_items)
    
    def test_recommend_for_new_user_with_available_items(self):
        """Test recommendation for new user with availability filter."""
        available = {10, 20, 30, 40, 50, 60, 70}
        expected_items = [10, 20, 30]
        self.mock_popularity.recommend.return_value = expected_items
        
        result = self.handler.recommend_for_new_user(k=3, available_items=available)
        
        self.mock_popularity.recommend.assert_called_once_with(
            user_idx=0, k=3, available_items=available
        )
        self.assertEqual(result, expected_items)
    
    def test_recommend_for_new_user_empty_available(self):
        """Test recommendation when no items are available."""
        available = set()
        expected_items = []
        self.mock_popularity.recommend.return_value = expected_items
        
        result = self.handler.recommend_for_new_user(k=10, available_items=available)
        
        self.mock_popularity.recommend.assert_called_once_with(
            user_idx=0, k=10, available_items=available
        )
        self.assertEqual(result, expected_items)
    
    def test_recommend_for_new_user_k_larger_than_available(self):
        """Test recommendation when k is larger than available items."""
        available = {10, 20}
        expected_items = [10, 20]
        self.mock_popularity.recommend.return_value = expected_items
        
        result = self.handler.recommend_for_new_user(k=100, available_items=available)
        
        self.mock_popularity.recommend.assert_called_once_with(
            user_idx=0, k=100, available_items=available
        )
        self.assertEqual(len(result), 2)
    
    def test_recommend_for_new_item_basic(self):
        """Test basic recommendation for new item (falls back to content-based similarity)."""
        item_idx = 42
        k = 5
        expected_items = [1, 2, 3, 4, 5]
        self.mock_content.recommend.return_value = expected_items
        
        result = self.handler.recommend_for_new_item(item_idx=item_idx, k=k)
        
        self.mock_content.recommend.assert_called_once_with(
            item_idx=item_idx, k=k, available_items=None
        )
        self.assertEqual(result, expected_items)
    
    def test_recommend_for_new_item_with_available_items(self):
        """Test recommendation for new item with availability filter."""
        item_idx = 42
        k = 3
        available = {1, 2, 3, 4, 5, 6}
        expected_items = [1, 2, 3]
        self.mock_content.recommend.return_value = expected_items
        
        result = self.handler.recommend_for_new_item(
            item_idx=item_idx, k=k, available_items=available
        )
        
        self.mock_content.recommend.assert_called_once_with(
            item_idx=item_idx, k=k, available_items=available
        )
        self.assertEqual(result, expected_items)
    
    def test_recommend_for_new_item_k_larger_than_available(self):
        """Test recommendation when k is larger than available similar items."""
        item_idx = 42
        k = 100
        available = {1, 2, 3}
        expected_items = [1, 2, 3]
        self.mock_content.recommend.return_value = expected_items
        
        result = self.handler.recommend_for_new_item(
            item_idx=item_idx, k=k, available_items=available
        )
        
        self.mock_content.recommend.assert_called_once_with(
            item_idx=item_idx, k=k, available_items=available
        )
        self.assertEqual(len(result), 3)
    
    def test_recommend_for_new_item_zero_k(self):
        """Test recommendation with k=0."""
        item_idx = 42
        k = 0
        expected_items = []
        self.mock_content.recommend.return_value = expected_items
        
        result = self.handler.recommend_for_new_item(item_idx=item_idx, k=k)
        
        self.mock_content.recommend.assert_called_once_with(
            item_idx=item_idx, k=k, available_items=None
        )
        self.assertEqual(result, expected_items)
    
    def test_create_cold_start_handler(self):
        """Test factory function creates handler correctly."""
        mock_pop = MagicMock()
        mock_cont = MagicMock()
        
        handler = create_cold_start_handler(
            popularity_model=mock_pop,
            content_model=mock_cont
        )
        
        self.assertIsInstance(handler, ColdStartHandler)
        self.assertEqual(handler.popularity_model, mock_pop)
        self.assertEqual(handler.content_model, mock_cont)


class TestColdStartHandlerIntegration(unittest.TestCase):
    """Integration tests with more realistic mock behavior."""
    
    def test_recommend_for_new_user_returns_correct_type(self):
        """Test that recommend_for_new_user returns list of integers."""
        mock_pop = MagicMock()
        mock_cont = MagicMock()
        handler = ColdStartHandler(popularity_model=mock_pop, content_model=mock_cont)
        
        mock_pop.recommend.return_value = [1, 2, 3, 4, 5]
        
        result = handler.recommend_for_new_user(k=5)
        
        self.assertIsInstance(result, list)
        self.assertTrue(all(isinstance(x, int) for x in result))
    
    def test_recommend_for_new_item_returns_correct_type(self):
        """Test that recommend_for_new_item returns list of integers."""
        mock_pop = MagicMock()
        mock_cont = MagicMock()
        handler = ColdStartHandler(popularity_model=mock_pop, content_model=mock_cont)
        
        mock_cont.recommend.return_value = [10, 20, 30]
        
        result = handler.recommend_for_new_item(item_idx=5, k=3)
        
        self.assertIsInstance(result, list)
        self.assertTrue(all(isinstance(x, int) for x in result))
    
    def test_both_methods_work_together(self):
        """Test that both recommendation methods can be called in sequence."""
        mock_pop = MagicMock()
        mock_cont = MagicMock()
        handler = ColdStartHandler(popularity_model=mock_pop, content_model=mock_cont)
        
        mock_pop.recommend.return_value = [1, 2, 3]
        mock_cont.recommend.return_value = [4, 5, 6]
        
        user_recs = handler.recommend_for_new_user(k=3)
        item_recs = handler.recommend_for_new_item(item_idx=10, k=3)
        
        self.assertEqual(user_recs, [1, 2, 3])
        self.assertEqual(item_recs, [4, 5, 6])
        self.assertEqual(mock_pop.recommend.call_count, 1)
        self.assertEqual(mock_cont.recommend.call_count, 1)


if __name__ == '__main__':
    unittest.main()
