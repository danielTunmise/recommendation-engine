"""
Unit tests for time-based split and negative sampling module.
"""

import unittest
import pandas as pd
import numpy as np
import tempfile
import os
import sys

# Add parent directory to path for imports
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.datasets.split import time_based_split, negative_sampling, overlap_report


class TestTimeBasedSplit(unittest.TestCase):
    """Tests for time_based_split function."""
    
    def setUp(self):
        """Create sample data for testing."""
        np.random.seed(42)
        n_samples = 1000
        
        timestamps = pd.date_range('2023-01-01', periods=n_samples, freq='h')
        visitorids = np.random.randint(1, 100, n_samples)
        itemids = np.random.randint(1, 50, n_samples)
        events = np.random.choice(['view', 'addtocart', 'transaction'], n_samples)
        transactionids = [None] * n_samples
        transactionids[::10] = [f'txn_{i}' for i in range(n_samples // 10)]
        
        self.df = pd.DataFrame({
            'timestamp': timestamps,
            'visitorid': visitorids,
            'event': events,
            'itemid': itemids,
            'transactionid': transactionids
        })
    
    def test_split_ratios(self):
        """Test that split ratios are approximately correct."""
        train, val, test = time_based_split(self.df, train_frac=0.7, val_frac=0.15)
        
        total = len(self.df)
        expected_train = int(total * 0.7)
        expected_val = int(total * 0.15)
        expected_test = total - expected_train - expected_val
        
        self.assertEqual(len(train), expected_train)
        self.assertEqual(len(val), expected_val)
        self.assertEqual(len(test), expected_test)
    
    def test_no_shuffling(self):
        """Test that data is not shuffled (time-based split)."""
        train, val, test = time_based_split(self.df)
        
        # Check that timestamps are in order
        train_max_ts = train['timestamp'].max()
        val_min_ts = val['timestamp'].min()
        val_max_ts = val['timestamp'].max()
        test_min_ts = test['timestamp'].min()
        
        self.assertLessEqual(train_max_ts, val_min_ts)
        self.assertLessEqual(val_max_ts, test_min_ts)
    
    def test_all_data_included(self):
        """Test that all data is included in the split."""
        train, val, test = time_based_split(self.df)
        
        total_split = len(train) + len(val) + len(test)
        self.assertEqual(total_split, len(self.df))
    
    def test_default_ratios(self):
        """Test with default ratios from config."""
        train, val, test = time_based_split(self.df)
        
        # Default: 70/15/15
        total = len(self.df)
        self.assertAlmostEqual(len(train) / total, 0.7, places=1)
        self.assertAlmostEqual(len(val) / total, 0.15, places=1)
        self.assertAlmostEqual(len(test) / total, 0.15, places=1)


class TestNegativeSampling(unittest.TestCase):
    """Tests for negative_sampling function."""
    
    def setUp(self):
        """Create sample data for testing."""
        np.random.seed(42)
        
        # Create small training set
        self.train_df = pd.DataFrame({
            'timestamp': pd.date_range('2023-01-01', periods=100, freq='h'),
            'visitorid': [1] * 50 + [2] * 50,
            'event': ['view'] * 100,
            'itemid': list(range(1, 51)) + list(range(51, 101)),
            'transactionid': [None] * 100,
            'weight': [1] * 100
        })
        
        # Create item pool
        self.item_pool = pd.DataFrame({'itemid': range(1, 201)})
    
    def test_negative_samples_added(self):
        """Test that negative samples are added."""
        result = negative_sampling(self.train_df, num_negatives=3, item_pool=self.item_pool)
        
        # Should have 3x negative samples per positive
        expected_negative = len(self.train_df) * 3
        self.assertEqual(len(result), len(self.train_df) + expected_negative)
    
    def test_negative_samples_have_zero_weight(self):
        """Test that negative samples have weight=0."""
        result = negative_sampling(self.train_df, num_negatives=2, item_pool=self.item_pool)
        
        # Get negative samples (weight=0)
        negative_samples = result[result['weight'] == 0]
        self.assertEqual(len(negative_samples), len(self.train_df) * 2)
    
    def test_positive_samples_preserved(self):
        """Test that positive samples are preserved."""
        result = negative_sampling(self.train_df, num_negatives=2, item_pool=self.item_pool)
        
        # Count positive samples (weight=1)
        positive_samples = result[result['weight'] == 1]
        self.assertEqual(len(positive_samples), len(self.train_df))
    
    def test_no_duplicate_positive_pairs(self):
        """Test that negative samples don't duplicate positive pairs."""
        result = negative_sampling(self.train_df, num_negatives=2, item_pool=self.item_pool)
        
        # Get positive pairs from original
        positive_pairs = set(zip(self.train_df['visitorid'], self.train_df['itemid']))
        
        # Check negative samples
        negative_samples = result[result['weight'] == 0]
        for _, row in negative_samples.iterrows():
            pair = (row['visitorid'], row['itemid'])
            self.assertNotIn(pair, positive_pairs)
    
    def test_weight_column_created(self):
        """Test that weight column is created if not present."""
        df_no_weight = self.train_df.drop('weight', axis=1)
        result = negative_sampling(df_no_weight, num_negatives=1, item_pool=self.item_pool)
        
        self.assertIn('weight', result.columns)


class TestOverlapReport(unittest.TestCase):
    """Tests for overlap_report function."""
    
    def setUp(self):
        """Create sample data for testing."""
        np.random.seed(42)
        
        # Create three splits with some overlap
        self.train = pd.DataFrame({
            'visitorid': [1, 2, 3, 4, 5],
            'itemid': [10, 20, 30, 40, 50]
        })
        
        self.val = pd.DataFrame({
            'visitorid': [3, 4, 5, 6, 7],
            'itemid': [30, 40, 50, 60, 70]
        })
        
        self.test = pd.DataFrame({
            'visitorid': [5, 6, 7, 8, 9],
            'itemid': [50, 60, 70, 80, 90]
        })
    
    def test_overlap_report_runs(self):
        """Test that overlap_report runs without error."""
        # Should not raise any exceptions
        try:
            overlap_report(self.train, self.val, self.test)
        except Exception as e:
            self.fail(f"overlap_report raised exception: {e}")
    
    def test_overlap_report_prints_correct_values(self):
        """Test that overlap_report prints correct overlap counts."""
        import io
        import sys
        
        # Capture stdout
        captured_output = io.StringIO()
        sys.stdout = captured_output
        
        overlap_report(self.train, self.val, self.test)
        
        # Restore stdout
        sys.stdout = sys.__stdout__
        
        output = captured_output.getvalue()
        
        # Check that key values are in output
        self.assertIn('Overlap (Train ∩ Val): 2', output)  # users 3,4,5 overlap
        self.assertIn('Overlap (Train ∩ Test): 1', output)  # user 5 overlaps
        self.assertIn('Overlap (Val ∩ Test): 2', output)  # users 5,6,7 overlap


if __name__ == '__main__':
    unittest.main()
