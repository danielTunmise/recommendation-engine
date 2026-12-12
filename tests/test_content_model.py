import pytest
import numpy as np
import pandas as pd
import tempfile
import os
from pathlib import Path

from src.models.content import ContentBasedModel, train_content_model


class TestContentBasedModel:
    """Tests for ContentBasedModel."""
    
    @pytest.fixture
    def sample_item_props(self):
        """Create sample item properties DataFrame."""
        return pd.DataFrame({
            'timestamp': [1000, 2000, 3000, 4000, 5000],
            'itemid': [1, 1, 2, 2, 3],
            'property': ['available', 'categoryid', 'available', 'categoryid', 'available'],
            'value': [1, 10, 0, 20, 1]
        })
    
    @pytest.fixture
    def sample_cat_tree(self):
        """Create sample category tree DataFrame."""
        return pd.DataFrame({
            'categoryid': [10, 20, 30],
            'parentid': [30, 30, np.nan]
        })
    
    @pytest.fixture
    def sample_item_mapping(self):
        """Create sample item mapping DataFrame."""
        return pd.DataFrame({
            'entity_type': ['item', 'item', 'item'],
            'original_id': [1, 2, 3],
            'encoded_id': [0, 1, 2]
        })
    
    @pytest.fixture
    def temp_dir(self):
        """Create temporary directory for test artifacts."""
        with tempfile.TemporaryDirectory() as tmpdir:
            yield tmpdir
    
    def test_init(self):
        """Test model initialization."""
        model = ContentBasedModel(n_items=100, embedding_dim=32)
        assert model.n_items == 100
        assert model.embedding_dim == 32
        assert model.item_features is None
        assert model.similarity_matrix is None
    
    def test_train(self, sample_item_props, sample_cat_tree, sample_item_mapping):
        """Test model training."""
        model = ContentBasedModel(n_items=3)
        train_cutoff_ts = 6000  # After all timestamps
        
        model.train(
            sample_item_props,
            sample_cat_tree,
            train_cutoff_ts,
            sample_item_mapping
        )
        
        assert model.item_features is not None
        assert model.similarity_matrix is not None
        assert model.item_features.shape == (3, max(1, model._n_categories) + 1)
        assert model.similarity_matrix.shape == (3, 3)
    
    def test_similarity_matrix_properties(self, sample_item_props, sample_cat_tree, sample_item_mapping):
        """Test that similarity matrix has valid properties."""
        model = ContentBasedModel(n_items=3)
        train_cutoff_ts = 6000
        
        model.train(
            sample_item_props,
            sample_cat_tree,
            train_cutoff_ts,
            sample_item_mapping
        )
        
        # Diagonal should be 1 (item similar to itself)
        np.testing.assert_array_almost_equal(np.diag(model.similarity_matrix), np.ones(3))
        
        # Matrix should be symmetric
        np.testing.assert_array_almost_equal(
            model.similarity_matrix,
            model.similarity_matrix.T
        )
    
    def test_recommend(self, sample_item_props, sample_cat_tree, sample_item_mapping):
        """Test item recommendation."""
        model = ContentBasedModel(n_items=3)
        train_cutoff_ts = 6000
        
        model.train(
            sample_item_props,
            sample_cat_tree,
            train_cutoff_ts,
            sample_item_mapping
        )
        
        # Recommend similar items for item 0
        recommendations = model.recommend(0, k=2)
        assert len(recommendations) == 2
        assert all(0 <= r < 3 for r in recommendations)
    
    def test_recommend_with_available_filter(self, sample_item_props, sample_cat_tree, sample_item_mapping):
        """Test recommendation with availability filtering."""
        model = ContentBasedModel(n_items=3)
        train_cutoff_ts = 6000
        
        model.train(
            sample_item_props,
            sample_cat_tree,
            train_cutoff_ts,
            sample_item_mapping
        )
        
        # Only item 0 and 2 are available (available=1)
        available_items = {0, 2}
        
        # Recommend for item 0
        recommendations = model.recommend(0, k=2, available_items=available_items)
        assert len(recommendations) <= 2
        # Item 1 should not be in recommendations (not available)
        assert 1 not in recommendations
    
    def test_recommend_invalid_item(self, sample_item_props, sample_cat_tree, sample_item_mapping):
        """Test recommendation for invalid item index."""
        model = ContentBasedModel(n_items=3)
        train_cutoff_ts = 6000
        
        model.train(
            sample_item_props,
            sample_cat_tree,
            train_cutoff_ts,
            sample_item_mapping
        )
        
        # Invalid item index
        recommendations = model.recommend(100, k=2)
        assert recommendations == []
    
    def test_save_and_load(self, sample_item_props, sample_cat_tree, sample_item_mapping, temp_dir):
        """Test model save and load."""
        model = ContentBasedModel(n_items=3)
        train_cutoff_ts = 6000
        
        model.train(
            sample_item_props,
            sample_cat_tree,
            train_cutoff_ts,
            sample_item_mapping
        )
        
        save_path = os.path.join(temp_dir, 'content.pt')
        model.save(save_path)
        
        assert os.path.exists(save_path)
        
        # Load model
        loaded_model = ContentBasedModel.load(save_path)
        
        assert loaded_model.n_items == 3
        assert loaded_model.item_features is not None
        assert loaded_model.similarity_matrix is not None
        
        # Verify similarity matrix is preserved
        np.testing.assert_array_almost_equal(
            model.similarity_matrix,
            loaded_model.similarity_matrix
        )
    
    def test_train_content_model_function(self, sample_item_props, sample_cat_tree, sample_item_mapping, temp_dir):
        """Test the train_content_model convenience function."""
        save_path = os.path.join(temp_dir, 'content.pt')
        
        model = train_content_model(
            sample_item_props,
            sample_cat_tree,
            train_cutoff_ts=6000,
            item_mapping=sample_item_mapping,
            save_path=save_path
        )
        
        assert isinstance(model, ContentBasedModel)
        assert os.path.exists(save_path)
    
    def test_empty_item_properties(self, sample_cat_tree, sample_item_mapping):
        """Test training with empty item properties."""
        empty_props = pd.DataFrame(columns=['timestamp', 'itemid', 'property', 'value'])
        
        model = ContentBasedModel(n_items=3)
        train_cutoff_ts = 6000
        
        # Should not raise an error
        model.train(empty_props, sample_cat_tree, train_cutoff_ts, sample_item_mapping)
        
        assert model.item_features is not None
    
    def test_parent_category_inclusion(self):
        """Test that parent categories are included in features."""
        # Create data with hierarchical categories
        item_props = pd.DataFrame({
            'timestamp': [1000, 2000, 3000],
            'itemid': [1, 2, 3],
            'property': ['categoryid', 'categoryid', 'categoryid'],
            'value': [10, 20, 30]
        })
        
        cat_tree = pd.DataFrame({
            'categoryid': [10, 20, 30],
            'parentid': [30, 30, np.nan]
        })
        
        item_mapping = pd.DataFrame({
            'entity_type': ['item', 'item', 'item'],
            'original_id': [1, 2, 3],
            'encoded_id': [0, 1, 2]
        })
        
        model = ContentBasedModel(n_items=3)
        train_cutoff_ts = 4000
        
        model.train(item_props, cat_tree, train_cutoff_ts, item_mapping)
        
        # Check that parent category 30 is in the category mapping
        assert 30 in model._cat_to_idx
        # Check that category 10's parent (30) is also in features
        assert model._cat_to_idx.get(30, -1) >= 0
    
    def test_cosine_similarity_calculation(self):
        """Test that cosine similarity is calculated correctly."""
        # Create simple test case
        item_props = pd.DataFrame({
            'timestamp': [1000],
            'itemid': [1],
            'property': ['categoryid'],
            'value': [10]
        })
        
        cat_tree = pd.DataFrame({
            'categoryid': [10],
            'parentid': [np.nan]
        })
        
        item_mapping = pd.DataFrame({
            'entity_type': ['item'],
            'original_id': [1],
            'encoded_id': [0]
        })
        
        model = ContentBasedModel(n_items=1)
        train_cutoff_ts = 2000
        
        model.train(item_props, cat_tree, train_cutoff_ts, item_mapping)
        
        # Single item should have similarity 1.0 with itself
        assert model.similarity_matrix[0, 0] == pytest.approx(1.0, abs=1e-6)
    
    def test_recommend_k_larger_than_items(self, sample_item_props, sample_cat_tree, sample_item_mapping):
        """Test recommendation when k is larger than number of items."""
        model = ContentBasedModel(n_items=3)
        train_cutoff_ts = 6000
        
        model.train(
            sample_item_props,
            sample_cat_tree,
            train_cutoff_ts,
            sample_item_mapping
        )
        
        # Request more items than available
        recommendations = model.recommend(0, k=10)
        assert len(recommendations) == 3  # Should return all items


class TestContentModelEdgeCases:
    """Edge case tests for ContentBasedModel."""
    
    def test_nan_values_in_data(self):
        """Test handling of NaN values in data."""
        item_props = pd.DataFrame({
            'timestamp': [1000, 2000],
            'itemid': [1, 2],
            'property': ['categoryid', 'categoryid'],
            'value': [10.0, np.nan]
        })
        
        cat_tree = pd.DataFrame({
            'categoryid': [10],
            'parentid': [np.nan]
        })
        
        item_mapping = pd.DataFrame({
            'entity_type': ['item', 'item'],
            'original_id': [1, 2],
            'encoded_id': [0, 1]
        })
        
        model = ContentBasedModel(n_items=2)
        train_cutoff_ts = 3000
        
        # Should not raise an error
        model.train(item_props, cat_tree, train_cutoff_ts, item_mapping)
        
        assert model.item_features is not None
    
    def test_zero_norm_features(self):
        """Test handling of zero-norm feature vectors."""
        # Item with no features
        item_props = pd.DataFrame({
            'timestamp': [1000],
            'itemid': [1],
            'property': ['available'],
            'value': [1]
        })
        
        cat_tree = pd.DataFrame({
            'categoryid': [10],
            'parentid': [np.nan]
        })
        
        item_mapping = pd.DataFrame({
            'entity_type': ['item'],
            'original_id': [1],
            'encoded_id': [0]
        })
        
        model = ContentBasedModel(n_items=1)
        train_cutoff_ts = 2000
        
        model.train(item_props, cat_tree, train_cutoff_ts, item_mapping)
        
        # Should handle zero norm gracefully
        assert model.similarity_matrix is not None
    
    def test_negative_sampling_availability(self):
        """Test that unavailable items are properly excluded."""
        item_props = pd.DataFrame({
            'timestamp': [1000, 2000, 3000],
            'itemid': [1, 2, 3],
            'property': ['available', 'available', 'available'],
            'value': [1, 0, 1]  # Item 2 is unavailable
        })
        
        cat_tree = pd.DataFrame({
            'categoryid': [10],
            'parentid': [np.nan]
        })
        
        item_mapping = pd.DataFrame({
            'entity_type': ['item', 'item', 'item'],
            'original_id': [1, 2, 3],
            'encoded_id': [0, 1, 2]
        })
        
        model = ContentBasedModel(n_items=3)
        train_cutoff_ts = 4000
        
        model.train(item_props, cat_tree, train_cutoff_ts, item_mapping)
        
        # Check available items
        assert 0 in model.available_items
        assert 1 not in model.available_items
        assert 2 in model.available_items
        
        # Recommendations should exclude unavailable items when filtered
        recs = model.recommend(0, k=3, available_items=model.available_items)
        assert 1 not in recs


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
