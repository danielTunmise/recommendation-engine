"""
Unit tests for the cleaning and encoding module.
"""

import unittest
import pandas as pd
import numpy as np
import os
import tempfile
import shutil

from src.preprocessing.clean_encode import (
    clean_events,
    encode_ids,
    save_mappings,
    apply_event_weights,
    process_events
)
from src.config import Config


class TestCleanEvents(unittest.TestCase):
    """Tests for clean_events function."""
    
    def test_clean_events_removes_missing_ids(self):
        """Test that rows with missing visitorid or itemid are removed."""
        df = pd.DataFrame({
            'timestamp': ['2023-01-01 10:00:00', '2023-01-01 11:00:00', None],
            'visitorid': [1, None, 3],
            'event': ['view', 'view', 'transaction'],
            'itemid': [100, 200, 300],
            'transactionid': [None, None, 'tx1']
        })
        
        result = clean_events(df)
        
        self.assertEqual(len(result), 1)
        self.assertEqual(result.iloc[0]['visitorid'], 1)
    
    def test_clean_events_removes_duplicates(self):
        """Test that duplicate rows are removed."""
        df = pd.DataFrame({
            'timestamp': ['2023-01-01 10:00:00', '2023-01-01 10:00:00', '2023-01-01 11:00:00'],
            'visitorid': [1, 1, 2],
            'event': ['view', 'view', 'view'],
            'itemid': [100, 100, 200],
            'transactionid': [None, None, None]
        })
        
        result = clean_events(df)
        
        self.assertEqual(len(result), 2)
    
    def test_clean_events_converts_timestamp(self):
        """Test that timestamp is converted to datetime."""
        df = pd.DataFrame({
            'timestamp': ['2023-01-01 10:00:00'],
            'visitorid': [1],
            'event': ['view'],
            'itemid': [100],
            'transactionid': [None]
        })
        
        result = clean_events(df)
        
        self.assertTrue(pd.api.types.is_datetime64_any_dtype(result['timestamp']))
    
    def test_clean_events_empty_dataframe(self):
        """Test handling of empty DataFrame."""
        df = pd.DataFrame({
            'timestamp': [],
            'visitorid': [],
            'event': [],
            'itemid': [],
            'transactionid': []
        })
        
        result = clean_events(df)
        
        self.assertEqual(len(result), 0)


class TestEncodeIDs(unittest.TestCase):
    """Tests for encode_ids function."""
    
    def test_encode_ids_creates_dense_indices(self):
        """Test that IDs are mapped to dense integer indices."""
        df = pd.DataFrame({
            'timestamp': pd.to_datetime(['2023-01-01 10:00:00', '2023-01-01 11:00:00']),
            'visitorid': [100, 200],
            'event': ['view', 'view'],
            'itemid': [10, 20],
            'transactionid': [None, None]
        })
        
        result, user_mapping, item_mapping = encode_ids(df)
        
        self.assertIn('user_idx', result.columns)
        self.assertIn('item_idx', result.columns)
        self.assertEqual(result['user_idx'].iloc[0], 0)
        self.assertEqual(result['user_idx'].iloc[1], 1)
    
    def test_encode_ids_creates_mapping_dataframes(self):
        """Test that mapping DataFrames are created correctly."""
        df = pd.DataFrame({
            'timestamp': pd.to_datetime(['2023-01-01 10:00:00']),
            'visitorid': [100],
            'event': ['view'],
            'itemid': [10],
            'transactionid': [None]
        })
        
        result, user_mapping, item_mapping = encode_ids(df)
        
        self.assertEqual(len(user_mapping), 1)
        self.assertEqual(len(item_mapping), 1)
        self.assertIn('original_id', user_mapping.columns)
        self.assertIn('encoded_id', user_mapping.columns)
    
    def test_encode_ids_handles_duplicate_ids(self):
        """Test that same IDs get same encoded values."""
        df = pd.DataFrame({
            'timestamp': pd.to_datetime(['2023-01-01 10:00:00', '2023-01-01 11:00:00']),
            'visitorid': [100, 100],
            'event': ['view', 'view'],
            'itemid': [10, 10],
            'transactionid': [None, None]
        })
        
        result, user_mapping, item_mapping = encode_ids(df)
        
        self.assertEqual(result['user_idx'].iloc[0], result['user_idx'].iloc[1])
        self.assertEqual(result['item_idx'].iloc[0], result['item_idx'].iloc[1])


class TestSaveMappings(unittest.TestCase):
    """Tests for save_mappings function."""
    
    def setUp(self):
        """Set up temporary directory for tests."""
        self.temp_dir = tempfile.mkdtemp()
    
    def tearDown(self):
        """Clean up temporary directory."""
        shutil.rmtree(self.temp_dir)
    
    def test_save_mappings_creates_files(self):
        """Test that mapping files are created."""
        user_mapping = pd.DataFrame({
            'original_id': [100, 200],
            'encoded_id': [0, 1]
        })
        item_mapping = pd.DataFrame({
            'original_id': [10, 20],
            'encoded_id': [0, 1]
        })
        
        mappings = {
            'user_mapping': user_mapping,
            'item_mapping': item_mapping
        }
        
        save_mappings(mappings, self.temp_dir)
        
        self.assertTrue(os.path.exists(os.path.join(self.temp_dir, 'user_mapping.parquet')))
        self.assertTrue(os.path.exists(os.path.join(self.temp_dir, 'item_mapping.parquet')))
    
    def test_save_mappings_creates_directory(self):
        """Test that directory is created if it doesn't exist."""
        new_path = os.path.join(self.temp_dir, 'new_dir')
        
        user_mapping = pd.DataFrame({
            'original_id': [100],
            'encoded_id': [0]
        })
        
        mappings = {'user_mapping': user_mapping}
        
        save_mappings(mappings, new_path)
        
        self.assertTrue(os.path.exists(new_path))


class TestApplyEventWeights(unittest.TestCase):
    """Tests for apply_event_weights function."""
    
    def test_apply_event_weights_adds_weight_column(self):
        """Test that weight column is added."""
        df = pd.DataFrame({
            'timestamp': pd.to_datetime(['2023-01-01 10:00:00']),
            'visitorid': [1],
            'event': ['view'],
            'itemid': [10],
            'transactionid': [None]
        })
        
        result = apply_event_weights(df)
        
        self.assertIn('weight', result.columns)
    
    def test_apply_event_weights_correct_values(self):
        """Test that weights are applied correctly based on event type."""
        df = pd.DataFrame({
            'timestamp': pd.to_datetime(['2023-01-01 10:00:00', '2023-01-01 11:00:00', '2023-01-01 12:00:00']),
            'visitorid': [1, 2, 3],
            'event': ['view', 'addtocart', 'transaction'],
            'itemid': [10, 20, 30],
            'transactionid': [None, None, None]
        })
        
        result = apply_event_weights(df)
        
        self.assertEqual(result['weight'].iloc[0], 1)  # view
        self.assertEqual(result['weight'].iloc[1], 3)  # addtocart
        self.assertEqual(result['weight'].iloc[2], 5)  # transaction


class TestProcessEvents(unittest.TestCase):
    """Tests for the full processing pipeline."""
    
    def setUp(self):
        """Set up temporary directory for tests."""
        self.temp_dir = tempfile.mkdtemp()
    
    def tearDown(self):
        """Clean up temporary directory."""
        shutil.rmtree(self.temp_dir)
    
    def test_process_events_full_pipeline(self):
        """Test the full processing pipeline."""
        df = pd.DataFrame({
            'timestamp': ['2023-01-01 10:00:00', '2023-01-01 11:00:00', '2023-01-01 10:00:00'],
            'visitorid': [1, 2, 1],
            'event': ['view', 'view', 'view'],
            'itemid': [10, 20, 10],
            'transactionid': [None, None, None]
        })
        
        result = process_events(df, self.temp_dir)
        
        # Check that result has all required columns
        self.assertIn('user_idx', result.columns)
        self.assertIn('item_idx', result.columns)
        self.assertIn('weight', result.columns)
        
        # Check that mappings were saved
        self.assertTrue(os.path.exists(os.path.join(self.temp_dir, 'user_mapping.parquet')))
        self.assertTrue(os.path.exists(os.path.join(self.temp_dir, 'item_mapping.parquet')))


if __name__ == '__main__':
    unittest.main()
