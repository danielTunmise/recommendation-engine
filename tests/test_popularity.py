import os
import pickle
import tempfile
import unittest
from datetime import datetime, timedelta

import numpy as np
import pandas as pd

from src.models.popularity import PopularityModel, train_popularity


class TestPopularityModel(unittest.TestCase):
    """Test cases for PopularityModel."""
    
    def setUp(self):
        """Set up test fixtures."""
        # Create sample events data
        self.events_df = pd.DataFrame({
            'timestamp': [
                datetime(2024, 1, 1),
                datetime(2024, 1, 2),
                datetime(2024, 1, 3),
                datetime(2024, 1, 4),
                datetime(2024, 1, 5),
                datetime(2024, 1, 6),
                datetime(2024, 1, 7),
                datetime(2024, 1, 8),
                datetime(2024, 1, 9),
                datetime(2024, 1, 10),
            ],
            'visitorid': [1, 2, 3, 1, 4, 2, 5, 3, 6, 7],
            'event': ['view', 'view', 'transaction', 'addtocart', 'view', 
                     'transaction', 'view', 'addtocart', 'view', 'transaction'],
            'itemid': [101, 102, 101, 103, 102, 101, 104, 103, 105, 101],
            'transactionid': [None, None, 't1', None, None, 't2', None, None, None, 't3']
        })
        
        # Create sample item properties data
        self.item_props_df = pd.DataFrame({
            'timestamp': [
                datetime(2024, 1, 1),
                datetime(2024, 1, 2),
                datetime(2024, 1, 3),
                datetime(2024, 1, 4),
                datetime(2024, 1, 5),
            ],
            'itemid': [101, 102, 103, 104, 105],
            'property': ['category', 'category', 'category', 'category', 'category'],
            'value': [500, 501, 502, 503, 504]
        })
        
        # Create sample category tree
        self.cat_tree_df = pd.DataFrame({
            'categoryid': [500, 501, 502, 503, 504],
            'parentid': [None, 500, 500, 501, 501]
        })
        
        # Create temp directory for artifacts
        self.temp_dir = tempfile.mkdtemp()
        
    def tearDown(self):
        """Clean up test fixtures."""
        import shutil
        if os.path.exists(self.temp_dir):
            shutil.rmtree(self.temp_dir)
    
    def test_popularity_model_initialization(self):
        """Test PopularityModel initialization."""
        model = PopularityModel()
        self.assertIsNone(model.item_scores)
        self.assertIsNone(model.max_timestamp)
    
    def test_popularity_model_train(self):
        """Test PopularityModel training."""
        model = PopularityModel()
        model.train(self.events_df, self.item_props_df, self.cat_tree_df)
        
        # Check that item scores were computed
        self.assertIsNotNone(model.item_scores)
        self.assertIsInstance(model.item_scores, dict)
        
        # Check that max_timestamp was set
        self.assertIsNotNone(model.max_timestamp)
        
        # Check that item categories were stored
        self.assertIsNotNone(model.item_categories)
    
    def test_popularity_model_recommend(self):
        """Test PopularityModel recommendation."""
        model = PopularityModel()
        model.train(self.events_df, self.item_props_df, self.cat_tree_df)
        
        # Get recommendations
        recommendations = model.recommend(user_idx=0, k=3)
        
        # Check that we got the right number of recommendations
        self.assertEqual(len(recommendations), 3)
        
        # Check that recommendations are item IDs
        self.assertTrue(all(isinstance(item, (int, np.integer)) for item in recommendations))
    
    def test_popularity_model_recommend_with_available_items(self):
        """Test PopularityModel recommendation with available items filter."""
        model = PopularityModel()
        model.train(self.events_df, self.item_props_df, self.cat_tree_df)
        
        # Get recommendations with available items filter
        available = {101, 102}
        recommendations = model.recommend(user_idx=0, k=3, available_items=available)
        
        # Check that recommendations are from available items
        self.assertTrue(all(item in available for item in recommendations))
    
    def test_popularity_model_save_and_load(self):
        """Test PopularityModel save and load."""
        model = PopularityModel()
        model.train(self.events_df, self.item_props_df, self.cat_tree_df)
        
        # Save the model
        artifact_path = os.path.join(self.temp_dir, 'popularity.pt')
        model.save_artifact(artifact_path)
        
        # Check that artifact was saved
        self.assertTrue(os.path.exists(artifact_path))
        
        # Load the model
        loaded_model = PopularityModel.load_artifact(artifact_path)
        
        # Check that loaded model has same scores
        self.assertEqual(loaded_model.item_scores, model.item_scores)
        self.assertEqual(loaded_model.item_categories, model.item_categories)
    
    def test_popularity_model_with_custom_weights(self):
        """Test PopularityModel with custom event weights."""
        # Create a mock config object
        class MockConfig:
            event_weights = {'view': 2, 'addtocart': 4, 'transaction': 6}
            trending_weights = {'view': 2, 'addtocart': 4, 'transaction': 6}
            trending_window_days = 5
        
        model = PopularityModel(config=MockConfig())
        model.train(self.events_df, self.item_props_df, self.cat_tree_df)
        
        # Check that model was trained successfully
        self.assertIsNotNone(model.item_scores)
    
    def test_popularity_model_trending_calculation(self):
        """Test that trending scores are calculated correctly."""
        model = PopularityModel()
        model.train(self.events_df, self.item_props_df, self.cat_tree_df)
        
        # Check that trending scores were computed
        self.assertIsNotNone(model.trending_scores)
        
        # Item 101 should have trending activity (transaction on day 10)
        # Item 104 should have recent activity (view on day 7)
        self.assertIn(101, model.trending_scores)
    
    def test_popularity_model_empty_events(self):
        """Test PopularityModel with empty events DataFrame."""
        empty_events = pd.DataFrame(columns=['timestamp', 'visitorid', 'event', 'itemid', 'transactionid'])
        
        model = PopularityModel()
        model.train(empty_events, self.item_props_df, self.cat_tree_df)
        
        # Should handle empty data gracefully
        self.assertIsNotNone(model.item_scores)
    
    def test_popularity_model_recommend_empty_scores(self):
        """Test recommendation when no scores are available."""
        model = PopularityModel()
        # Don't train the model
        
        # Should return empty list
        recommendations = model.recommend(user_idx=0, k=3)
        self.assertEqual(recommendations, [])
    
    def test_train_popularity_function(self):
        """Test the convenience train_popularity function."""
        model = train_popularity(self.events_df, self.item_props_df, self.cat_tree_df)
        
        # Check that model was trained
        self.assertIsNotNone(model.item_scores)
        self.assertIsInstance(model, PopularityModel)
    
    def test_popularity_model_recommend_fewer_than_k(self):
        """Test recommendation when fewer items than k are available."""
        model = PopularityModel()
        model.train(self.events_df, self.item_props_df, self.cat_tree_df)
        
        # Request more items than available
        recommendations = model.recommend(user_idx=0, k=100)
        
        # Should return all available items
        self.assertLessEqual(len(recommendations), len(model.item_scores))


if __name__ == '__main__':
    unittest.main()
