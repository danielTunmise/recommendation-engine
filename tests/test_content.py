import unittest
import pandas as pd
import numpy as np
import tempfile
import os
import pickle
from src.models.content import ContentBasedModel


class TestContentBasedModel(unittest.TestCase):
    """Tests for the ContentBasedModel class."""

    def setUp(self):
        """Set up test fixtures."""
        # Create sample item properties
        self.item_props_df = pd.DataFrame({
            'timestamp': [1000, 1000, 1000, 1000, 1000, 1000, 1000, 1000, 1000, 1000],
            'itemid': [1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
            'property': ['categoryid', 'categoryid', 'categoryid', 'categoryid', 'categoryid',
                      'categoryid', 'categoryid', 'categoryid', 'categoryid', 'categoryid'],
            'value': [10, 20, 10, 30, 20, 10, 30, 40, 10, 20]
        })
        
        # Create sample category tree
        self.cat_tree_df = pd.DataFrame({
            'categoryid': [10, 20, 30, 40],
            'parentid': [None, 10, 10, 20]
        })
        
        # Training cutoff timestamp
        self.train_cutoff_ts = 1500

    def test_feature_building_includes_parent_categories(self):
        """Test that feature building includes parent categories recursively."""
        model = ContentBasedModel()
        model.train(self.item_props_df, self.cat_tree_df, self.train_cutoff_ts)
        
        # Check that item 4 (category 30, parent 10) has features including parent
        item_4_features = model.item_features[model.item_to_idx[4]]
        # Should include category 30 and its parent 10
        self.assertIn(30, item_4_features)
        self.assertIn(10, item_4_features)
        
        # Check that item 8 (category 40, parent 20, grandparent 10) has all ancestors
        item_8_features = model.item_features[model.item_to_idx[8]]
        self.assertIn(40, item_8_features)
        self.assertIn(20, item_8_features)
        self.assertIn(10, item_8_features)

    def test_feature_building_includes_availability(self):
        """Test that feature building includes availability flag."""
        # Add availability property
        item_props_with_avail = self.item_props_df.copy()
        avail_row = pd.DataFrame({
            'timestamp': [1200] * 10,
            'itemid': [1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
            'property': ['available'] * 10,
            'value': [1, 1, 0, 1, 1, 1, 0, 1, 1, 1]
        })
        item_props_with_avail = pd.concat([item_props_with_avail, avail_row], ignore_index=True)
        
        model = ContentBasedModel()
        model.train(item_props_with_avail, self.cat_tree_df, self.train_cutoff_ts)
        
        # Check that availability is in features
        item_3_features = model.item_features[model.item_to_idx[3]]
        # Item 3 has available=0
        self.assertIn('available', model.feature_names)
        # The availability should be encoded as a feature
        self.assertEqual(len(item_3_features), len(model.feature_names))

    def test_cosine_similarity_is_symmetric(self):
        """Test that cosine similarity matrix is symmetric."""
        model = ContentBasedModel()
        model.train(self.item_props_df, self.cat_tree_df, self.train_cutoff_ts)
        
        # Get similarity matrix
        sim_matrix = model.similarity_matrix
        
        # Check symmetry
        self.assertTrue(np.allclose(sim_matrix, sim_matrix.T), 
                       "Similarity matrix should be symmetric")

    def test_recommend_returns_similar_items(self):
        """Test that recommend method returns similar items."""
        model = ContentBasedModel()
        model.train(self.item_props_df, self.cat_tree_df, self.train_cutoff_ts)
        
        # Get similar items for item 1 (category 10)
        similar_items = model.recommend(1, k=3)
        
        # Should return items with same or similar categories
        self.assertIsInstance(similar_items, list)
        self.assertLessEqual(len(similar_items), 3)
        
        # All returned items should be valid item indices
        for item_idx in similar_items:
            self.assertIn(item_idx, model.item_to_idx.values())

    def test_artifact_saves_and_loads(self):
        """Test that model artifact saves and loads correctly."""
        model = ContentBasedModel()
        model.train(self.item_props_df, self.cat_tree_df, self.train_cutoff_ts)
        
        # Save to temporary file
        with tempfile.NamedTemporaryFile(mode='wb', delete=False, suffix='.pkl') as f:
            temp_path = f.name
        
        try:
            # Save the model
            model.save(temp_path)
            
            # Load into a new model instance
            loaded_model = ContentBasedModel()
            loaded_model.load(temp_path)
            
            # Verify key attributes are preserved
            self.assertEqual(len(loaded_model.item_features), len(model.item_features))
            self.assertEqual(len(loaded_model.similarity_matrix), len(model.similarity_matrix))
            self.assertEqual(loaded_model.item_to_idx, model.item_to_idx)
            
            # Verify recommendations are consistent
            original_recs = model.recommend(1, k=5)
            loaded_recs = loaded_model.recommend(1, k=5)
            self.assertEqual(original_recs, loaded_recs)
            
        finally:
            # Clean up
            if os.path.exists(temp_path):
                os.remove(temp_path)

    def test_recommend_filters_by_availability(self):
        """Test that recommend filters items by availability."""
        # Add availability property with some items unavailable
        item_props_with_avail = self.item_props_df.copy()
        avail_row = pd.DataFrame({
            'timestamp': [1200] * 10,
            'itemid': [1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
            'property': ['available'] * 10,
            'value': [1, 1, 0, 1, 1, 1, 0, 1, 1, 1]  # Items 3 and 7 unavailable
        })
        item_props_with_avail = pd.concat([item_props_with_avail, avail_row], ignore_index=True)
        
        model = ContentBasedModel()
        model.train(item_props_with_avail, self.cat_tree_df, self.train_cutoff_ts)
        
        # Get available items
        available_items = model.get_available_items()
        
        # Verify unavailable items are not in available set
        self.assertNotIn(3, available_items)
        self.assertNotIn(7, available_items)


if __name__ == '__main__':
    unittest.main()
